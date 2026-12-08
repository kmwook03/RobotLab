"""Fine-tune the 01 SAC checkpoint on one million online robot transitions."""
import argparse
import csv
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv

from .benchmark import CombinedDetector, CombinedPhysics, Sensor
from .env import PickPlaceEnv
from .evaluate import evaluate, sac_policy
from .scripted import ScriptedPickPlace


class TrainingEnv(PickPlaceEnv):
    def __init__(self, seed):
        super().__init__()
        self.seeds = np.random.default_rng(seed)
        self.low_friction_fraction = 0.
        self.physics = CombinedPhysics(self.scene.model, self.scene.data, self.scene.cube_body)
        self.detector = CombinedDetector(self.scene, self.perception_config)

    def reset(self, *, seed=None, options=None):
        # Disjoint from published evaluation seeds and from checkpoint-selection seeds.
        seed = int(self.seeds.integers(10_000_000, 900_000_000))
        if self.low_friction_fraction and self.seeds.random()<self.low_friction_fraction:
            while True:
                if self.physics.factors(seed)[1]<.73:
                    break
                seed=int(self.seeds.integers(10_000_000,900_000_000))
        self.physics.apply(seed)
        self.detector.sensor = Sensor(seed)
        return super().reset(seed=seed, options=options)


class ProgressTrainingEnv(TrainingEnv):
    """Training-only potential shaping with the 30-second limit treated as terminal in TD."""
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.previous_potential = self.potential(info)
        return obs, info

    def potential(self, info):
        hand = self.controller.grasp_point()
        cube = self.scene.cube_position()
        metric = info['judge']
        reach = np.exp(-np.linalg.norm(hand-cube)/.035)
        lift = np.clip(metric['bottom_height']/.035, 0., 1.)
        goal = np.exp(-np.linalg.norm(cube[:2]-self._goal_xyz[:2])/.028)
        return float(3*reach + 3*metric['grasped'] + 3*lift +
                     6*goal*metric['lifted'] + 3*metric['carried'] +
                     3*metric['hold_time']/2)

    def step(self, action):
        obs, _, done, timeout, info = super().step(action)
        terminal = done or timeout
        following = 0. if terminal else self.potential(info)
        reward = -.02 + .99*following - self.previous_potential
        self.previous_potential = following
        if terminal:
            reward += 100. if info['is_success'] else -12.
        return obs, reward, terminal, False, info


def demo_batch(job):
    seed, initial, expert_params, mix, episodes = job
    rng = np.random.default_rng(seed)
    student = SAC.load(initial, device='cpu') if mix else None
    env = TrainingEnv(seed)
    if expert_params is None:
        teacher = ScriptedPickPlace(env)
    else:
        from .placement_teacher import PlacementTeacher
        teacher = PlacementTeacher(env, *expert_params)
    trajectories = []
    for _ in range(episodes):
        obs, _ = env.reset()
        teacher.reset()
        trajectory = []
        while True:
            action = teacher(obs).astype(np.float32)
            trajectory.append(np.concatenate((obs, action)))
            behavior = action
            if student is not None and rng.random() < mix:
                behavior, _ = student.predict(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(behavior)
            if done or truncated:
                if info['is_success']:
                    trajectories.append(np.asarray(trajectory))
                break
    env.close()
    return trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seed', default=606, type=int)
    parser.add_argument('--expert-params', nargs=3, type=float, metavar=('APPROACH_X','RELEASE_X','SPEED'))
    parser.add_argument('--student-mix', default=0., type=float)
    parser.add_argument('--demo-episodes-per-worker', default=24, type=int)
    parser.add_argument('--imitation-updates', default=16, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    start = monotonic()
    with get_context('fork').Pool(12) as pool:
        groups = pool.map(demo_batch, [(args.seed*100+i, args.initial, args.expert_params,
                                      args.student_mix*(i%3)/2, args.demo_episodes_per_worker) for i in range(12)])
    trajectories = [traj for group in groups for traj in group]
    if not trajectories:
        raise RuntimeError('No successful teacher episodes')
    demos = torch.from_numpy(np.concatenate(trajectories))
    print(f'Successful demonstrations {len(trajectories)}/{12*args.demo_episodes_per_worker}, {len(demos)} expert transitions', flush=True)
    env = SubprocVecEnv([partial(TrainingEnv, args.seed * 1000 + i) for i in range(16)], start_method='fork')
    model = SAC.load(args.initial, env=env, seed=args.seed, device='cpu',
                     custom_objects={'learning_rate': 0.00005, 'buffer_size': 250000,
                                     'train_freq': (25,'step'), 'gradient_steps': 8,
                                     'learning_starts': 0, 'tensorboard_log': None})
    model.verbose = 0
    model.num_timesteps = 0
    model._n_updates = 0
    model._episode_num = 0
    # Keep the successful demonstrations available throughout SAC training.
    def imitate(count):
        for _ in range(count):
            batch = demos[rng.integers(len(demos), size=256)]
            pred = model.actor(batch[:, :-4], deterministic=True)
            loss = torch.nn.functional.smooth_l1_loss(pred, batch[:, -4:])
            model.actor.optimizer.zero_grad()
            loss.backward()
            model.actor.optimizer.step()
    for group in model.actor.optimizer.param_groups:
        group['lr'] = 0.00025
    imitate(5000)
    original_train = model.train
    def update(gradient_steps, batch_size):
        original_train(gradient_steps, batch_size)
        imitate(args.imitation_updates)
    # Leave the SB3 checkpoint portable by excluding the instance-level training hook.
    model.train = update
    val = PickPlaceEnv()
    best = (-1, -float('inf'))
    with (args.out / 'history.csv').open('w', newline='') as stream:
        log = csv.writer(stream)
        log.writerow(['timesteps','sac_updates','validation_successes','validation_trials','mean_return','elapsed_s'])
        for segment in range(20):
            model.learn(total_timesteps=50_000, reset_num_timesteps=False)
            assert model.num_timesteps == (segment + 1) * 50_000
            summary, rows = evaluate(val, sac_policy(model), list(range(802000, 802016)))
            score = (summary['successes'], np.mean([row['return'] for row in rows]))
            if score > best:
                best = score
                model.save(args.out / 'policy_best.zip', exclude=['train'])
            model.save(args.out / 'policy_final.zip', exclude=['train'])
            log.writerow([model.num_timesteps, model._n_updates,score[0],16,score[1],round(monotonic()-start)])
            stream.flush()
            print(f'[{model.num_timesteps}/1000000] validation {score[0]}/16 | SAC updates {model._n_updates} | elapsed {monotonic()-start:.0f}s', flush=True)
    env.close()
    val.close()


if __name__ == '__main__':
    main()
