"""Rule-based pick-and-place policy (RL 아님 — 환경·판정·파지 물리 검증용).

    python -m pick_place.scripted                 # Seed 0~9 결과 표
    python -m pick_place.scripted --seeds 0-49

정책 학습 전에 이 스크립트가 성공해야 환경(그리퍼 마찰, grasp offset, 판정)이 맞다고 볼 수 있다.
큐브 위치는 정책과 같은 perception 추정값만 쓰므로, 실물에서 인식·보정·제어를 RL과 분리해 검증할 때도 쓴다.
05에서는 학습(시연·증류)에 쓰지 않는다. RL 정책과 같은 5차원 행동 형식만 공유한다.
"""

from __future__ import annotations

import argparse

import numpy as np

from .env import PickPlaceEnv


class ScriptedPickPlace:
    HOVER_Z = 0.045
    CARRY_Z = 0.05

    def __init__(self, env: PickPlaceEnv) -> None:
        self.env = env
        self.reset()

    def reset(self) -> None:
        self.phase = "hover"
        self.counter = 0

    def _move(self, target: np.ndarray, current: np.ndarray, close: bool) -> np.ndarray:
        controller = self.env.controller
        action = np.zeros(5)
        action[:3] = np.clip((target - current) / controller.cfg.action_scale_m, -1.0, 1.0)
        if not close:                                    # 열린 동안 jaw를 관측된 큐브 yaw에 정렬
            desired = controller.aligned_roll(self.env.observed_cube_yaw())
            action[3] = np.clip((desired - controller.roll_target) / controller.cfg.roll_action_scale_rad,
                                -1.0, 1.0)
        action[4] = 1.0 if close else -1.0
        return action

    def __call__(self, _observation=None) -> np.ndarray:
        env = self.env
        grasp = env.controller.grasp_point()
        cube = env.cube_estimate().xyz                   # 실제 상태가 아니라 perception 추정값 (실물과 같은 조건)
        goal = env._goal_xyz
        cube_center_z = env.scene.surface_z + env.scene.cube_half[2]
        self.counter += 1

        def advance(name: str) -> None:
            self.phase, self.counter = name, 0

        if self.phase == "hover":
            target = np.array([cube[0], cube[1], self.HOVER_Z])
            if np.linalg.norm(target - grasp) < 0.004 and self.counter > 10:
                advance("descend")
            return self._move(target, grasp, close=False)
        if self.phase == "descend":
            target = np.array([cube[0], cube[1], cube_center_z])
            if np.linalg.norm(target - grasp) < 0.003 or self.counter > 80:   # 관절 속도 제한(1 rad/s)에서 느리게 내려감
                advance("close")
            return self._move(target, grasp, close=False)
        if self.phase == "close":
            if self.counter > 10:
                advance("lift")
            return self._move(grasp, grasp, close=True)
        if self.phase == "lift":
            target = np.array([grasp[0], grasp[1], self.CARRY_Z])
            if grasp[2] > self.CARRY_Z - 0.005:
                advance("carry")
            return self._move(target, grasp, close=True)
        if self.phase == "carry":
            in_hand = grasp - cube                       # 손 안의 큐브 오프셋 유지
            target = np.array([goal[0] + in_hand[0], goal[1] + in_hand[1], self.CARRY_Z])
            if np.linalg.norm(cube[:2] - goal[:2]) < 0.003 or self.counter > 120:
                advance("lower")
            return self._move(target, grasp, close=True)
        if self.phase == "lower":
            in_hand = grasp - cube
            target = np.array([goal[0] + in_hand[0], goal[1] + in_hand[1], cube_center_z + 0.003 + in_hand[2]])
            if np.linalg.norm(target - grasp) < 0.003 or self.counter > 40:
                advance("release")
            return self._move(target, grasp, close=True)
        if self.phase == "release":
            if self.counter > 12:
                advance("retreat")
            return self._move(grasp, grasp, close=False)
        target = np.array([grasp[0] - 0.03, grasp[1], 0.07])   # retreat & wait
        return self._move(target, grasp, close=False)


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    env = PickPlaceEnv()
    policy = ScriptedPickPlace(env)
    successes = 0
    for seed in parse_seeds(args.seeds):
        observation, info = env.reset(seed=seed)
        policy.reset()
        done = False
        last_phase = None
        while not done:
            action = policy(observation)
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if args.verbose and policy.phase != last_phase:
                j = info["judge"]
                print(f"  t={info['sim_time']:5.2f} phase={policy.phase:8s} grip_q={info['gripper_qpos']:.3f} "
                      f"pinched={j['grasped']} bottom={j['bottom_height']*1000:.1f}mm "
                      f"cube={np.round(info['cube_position'], 4)}")
                last_phase = policy.phase
        successes += int(info["is_success"])
        x, y, yaw = info["start_pose"]
        print(f"seed {seed:3d} start=({x:.3f}, {y:+.3f}, {np.degrees(yaw):+6.1f}°) "
              f"success={info['is_success']!s:5s} reason={info['termination_reason']:22s} "
              f"stage={info['stage']} t={info['sim_time']:.2f}s")
    print(f"success {successes}/{len(parse_seeds(args.seeds))}")


if __name__ == "__main__":
    main()
