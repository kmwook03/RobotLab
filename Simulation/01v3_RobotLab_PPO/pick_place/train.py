"""Train the 01v3 policy with asymmetric PPO.

    python -m pick_place.train --run-name ppo_s1
    python -m pick_place.train --run-name smoke --steps 50000 --validation-interval 20000      # 동작 확인
    python -m pick_place.train --run-name ppo_s1_ft --init outputs/ppo_s1/ppo_final.zip --steps 10000000 --start-progress 0.6
    python -m pick_place.train --run-name v3_ft --init-actor ../../Unused/Model/01v2_RobotLab_PPO/policies/ppo_s1_policy_final.zip \
        --start-progress 0.3 --steps 20000000 --learning-rate 0.0001 0.00003

정책은 5차원 행동(EE xyz 이동, 손목 yaw 이동, 그리퍼 개폐)을 직접 출력하고 IK가 추종한다. 규칙 기반 제어기,
시연, 선생 정책을 쓰지 않는다. actor는 실물에서 얻는 관측만, critic은 시뮬레이션 실제 상태까지 본다.

outputs/<run>/  config_used.yaml, reward_used.py, run.json, policy_best.zip, policy_final.zip (배포용 actor),
                ppo_best.zip, ppo_final.zip, checkpoints/ (학습 모델), progress.csv, validation.csv, tensorboard/
검증은 공식 시작 조건에서 무작위화 없이, 그리고 실물 수준 처짐·지연을 넣고 각각 한다. best는 두 성공률의 평균으로 고른다.

--init은 저장한 학습 모델에서 이어 학습한다. --start-progress는 시작 상태·무작위화·벌점 일정의 시작 위치(0~1)다.
--init-actor는 배포용 actor(policy_*.zip, 01v2 포함)의 가중치만 옮기고 critic은 새로 만든다. 처음 critic_warmup_steps
동안은 actor를 고정해 critic만 학습한다. 엉터리 가치 추정으로 계산한 advantage가 이미 배운 actor를 망가뜨리지 않게 하려는 것이다.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from . import ENVIRONMENT_VERSION
from .curriculum import STAGES
from .env import PickPlaceEnv, load_config
from .evaluate import evaluate_parallel, outputs_directory
from .scene import project_directory

VALIDATION_FIELD = {"sag_rad_per_nm": 0.10, "command_delay_steps": 1}     # '실물 수준' 검증 조건


def ramp(progress: float, interval, start: float, end: float) -> float:
    low, high = interval
    return start + (end - start) * float(np.clip((progress - low) / max(high - low, 1e-9), 0.0, 1.0))


def schedule(training: dict, progress: float) -> dict:
    starts = training["start_states"]
    return {
        "start_states": {s: ramp(progress, starts["ramp"], starts["start"][s], starts["end"][s]) for s in STAGES},
        "randomization_scale": ramp(progress, training["randomization_ramp"], 0.2, 1.0),
        "drag_limit_scale": ramp(progress, training["drag_limit"]["ramp"], training["drag_limit"]["start"], 1.0),
        "penalty_scale": ramp(progress, training["penalty_ramp"], 0.2, 1.0),
    }


def main() -> None:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    from .policy import AsymmetricPolicy, export_actor, load_actor_weights, set_actor_trainable
    from .observation import PRIVILEGED_SIZE
    from .vec_env import GroupedVecEnv

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--device", default="auto")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init", type=Path, default=None, help="이어 학습할 ppo_*.zip")
    init.add_argument("--init-actor", type=Path, default=None,
                      help="actor 가중치만 가져올 policy_*.zip (critic은 새로 학습)")
    parser.add_argument("--critic-warmup", type=int, default=None,
                        help="--init-actor 때 actor를 고정하고 critic만 학습할 step 수 (기본: config)")
    parser.add_argument("--start-progress", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, nargs=2, default=None, metavar=("START", "END"))
    parser.add_argument("--validation-interval", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    t = config["training"]
    total = int(args.steps or t["total_timesteps"])
    seed = int(t["seed"] if args.seed is None else args.seed)
    workers, n_envs = int(args.workers or t["workers"]), int(args.n_envs or t["n_envs"])
    lr_start, lr_end = args.learning_rate or t["learning_rate"]
    interval = int(args.validation_interval or t["validation_interval"])
    if Path(args.run_name).name != args.run_name or args.run_name in (".", "..", "latest"):
        parser.error("--run-name must be a plain directory name")
    run = outputs_directory() / args.run_name
    if run.exists():
        parser.error(f"Run already exists: {run}")
    (run / "checkpoints").mkdir(parents=True)
    shutil.copyfile(project_directory() / "config.yaml", run / "config_used.yaml")
    shutil.copyfile(Path(__file__).with_name("reward.py"), run / "reward_used.py")

    env = GroupedVecEnv(n_envs, workers, seed, {"observation_mode": "asymmetric", "randomize": True, "lean_info": True})
    validation_seeds = list(range(int(t["validation_seed"]), int(t["validation_seed"]) + int(t["validation_episodes"])))
    actor_size = env.observation_space.shape[0] - PRIVILEGED_SIZE
    learning_rate = lambda remaining: lr_end + (lr_start - lr_end) * remaining      # noqa: E731
    common = dict(learning_rate=learning_rate, n_steps=int(t["n_steps"]), batch_size=int(t["batch_size"]),
                  n_epochs=int(t["n_epochs"]), gamma=float(t["gamma"]), gae_lambda=float(t["gae_lambda"]),
                  clip_range=float(t["clip_range"]), target_kl=float(t["target_kl"]), ent_coef=float(t["ent_coef"]),
                  vf_coef=float(t["vf_coef"]), max_grad_norm=float(t["max_grad_norm"]),
                  tensorboard_log=str(run / "tensorboard"))
    if args.init is not None:
        source = PPO.load(str(args.init), device="cpu")
        if getattr(source, "environment_version", None) != ENVIRONMENT_VERSION:
            parser.error(f"--init was trained on {getattr(source, 'environment_version', None)}")
        del source
        model = PPO.load(str(args.init), env=env, device=args.device, custom_objects=common)
    else:
        model = PPO(AsymmetricPolicy, env, seed=seed, device=args.device, verbose=0, **common, policy_kwargs={
            "actor_size": actor_size, "actor_network": t["actor_network"], "critic_network": t["critic_network"],
            "log_std_init": float(t["log_std_init"])})
    model.environment_version, model.observation_mode = ENVIRONMENT_VERSION, "asymmetric"
    warmup = 0
    if args.init_actor is not None:
        actor_steps = load_actor_weights(model, args.init_actor)
        warmup = int(t["critic_warmup_steps"] if args.critic_warmup is None else args.critic_warmup)
        set_actor_trainable(model, warmup <= 0)
        print(f"Actor from {args.init_actor} ({actor_steps / 1e6:.1f}M steps); "
              f"critic warm-up {warmup / 1e6:.2f}M steps with the actor frozen", flush=True)
    (run / "run.json").write_text(json.dumps({
        "algorithm": "asymmetric PPO", "seed": seed, "total_timesteps": total, "workers": workers, "n_envs": n_envs,
        "learning_rate": [lr_start, lr_end], "init": str(args.init) if args.init else None,
        "init_actor": str(args.init_actor) if args.init_actor else None, "critic_warmup": warmup,
        "start_progress": args.start_progress, "environment_version": ENVIRONMENT_VERSION,
        "actor_observation": actor_size, "privileged_observation": PRIVILEGED_SIZE, "device": str(model.device)},
        indent=2), encoding="utf-8")

    def save(name: str) -> None:
        model.save(str(run / f"ppo_{name}"))
        export_actor(model, PickPlaceEnv).save(str(run / f"policy_{name}"))

    class Progress(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.started, self.next_validation, self.best = time.monotonic(), interval, (-1.0, -1.0)
            self.results = {s: deque(maxlen=200) for s in STAGES}
            self.reasons: dict[str, int] = defaultdict(int)
            self.rollouts = 0
            self.last_report = (0, time.monotonic())
            with (run / "progress.csv").open("w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "elapsed_s", "return", "length", "std", *STAGES, "approx_kl",
                                        "explained_variance", "value_loss", "reasons"])
            with (run / "validation.csv").open("w", newline="") as f:
                csv.writer(f).writerow(["timesteps", "elapsed_s", "nominal", "nominal_stage", "field", "field_stage"])

        def _progress(self) -> float:
            return args.start_progress + (1.0 - args.start_progress) * min(self.num_timesteps / total, 1.0)

        def _on_rollout_start(self) -> None:
            nonlocal warmup
            if warmup and self.num_timesteps >= warmup:
                warmup = 0
                set_actor_trainable(model, True)
                print(f"Critic warm-up done at {self.num_timesteps / 1e6:.2f}M: training the actor too", flush=True)
            if self.rollouts % 10 == 0:
                env.set_schedule(**schedule(t, self._progress()))
            if self.rollouts % 25 == 0 and self.rollouts:
                self._report()
            if self.num_timesteps >= self.next_validation:
                self.next_validation += interval
                self._validate()
            self.rollouts += 1

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if done:
                    self.results[info["start_stage"]].append(bool(info["is_success"]))
                    self.reasons[info["termination_reason"]] += 1
            return True

        def _report(self) -> None:
            now = time.monotonic()
            elapsed = now - self.started
            speed = (self.num_timesteps - self.last_report[0]) / max(now - self.last_report[1], 1e-9)
            self.last_report = (self.num_timesteps, now)
            rates = [round(float(np.mean(r)), 3) if r else "" for r in self.results.values()]
            episodes = self.model.ep_info_buffer
            mean = lambda key: float(np.mean([e[key] for e in episodes])) if episodes else 0.0       # noqa: E731
            logged = self.model.logger.name_to_value
            extra = [round(float(logged.get(f"train/{k}", np.nan)), 4)
                     for k in ("approx_kl", "explained_variance", "value_loss")]
            std = float(self.model.policy.log_std.detach().exp().mean())
            with (run / "progress.csv").open("a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, round(elapsed), round(mean("r"), 3), round(mean("l"), 1),
                                        round(std, 3), *rates, *extra, json.dumps(dict(self.reasons))])
            remaining = (total - self.num_timesteps) * elapsed / max(self.num_timesteps, 1) / 3600
            print(f"[{self.num_timesteps / 1e6:.2f}M/{total / 1e6:.0f}M {elapsed / 3600:.2f}h "
                  f"{speed:.0f}/s ETA {remaining:.1f}h] return {mean('r'):.2f} len {mean('l'):.0f} std {std:.2f} | "
                  + " ".join(f"{s}={r}" for s, r in zip(STAGES, rates)) + f" | kl,ev,vl={extra} {dict(self.reasons)}",
                  flush=True)
            self.reasons.clear()

        def _validate(self) -> None:
            from .judge import Stage
            self.model.save(str(run / "checkpoints" / f"ppo_{self.num_timesteps}"))
            candidate = run / "policy_candidate.zip"
            export_actor(self.model, PickPlaceEnv).save(str(candidate))
            scores = []
            for dynamics in ({}, VALIDATION_FIELD):
                summary, rows = evaluate_parallel(candidate, validation_seeds, dynamics, int(t["validation_jobs"]))
                scores += [summary["success_rate"], float(np.mean([Stage[r["stage_reached"]] for r in rows]))]
            score = (scores[0] + scores[2], scores[1] + scores[3])
            best = score > self.best
            if best:
                self.best = score
                save("best")
            elapsed = time.monotonic() - self.started
            with (run / "validation.csv").open("a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, round(elapsed), *scores])
            print(f"VALIDATION {self.num_timesteps / 1e6:.2f}M nominal={scores[0]:.0%} (stage {scores[1]:.2f}) "
                  f"field={scores[2]:.0%} (stage {scores[3]:.2f}){' *best*' if best else ''}", flush=True)

    print(f"Run {args.run_name}: {total} steps, {n_envs} envs / {workers} workers, device {model.device}, "
          f"actor obs {actor_size}, critic obs {env.observation_space.shape[0]}", flush=True)
    started = time.monotonic()
    callback = Progress()
    try:
        model.learn(total_timesteps=total, callback=callback, log_interval=10, tb_log_name="ppo")
        callback._validate()
        save("final")
        (outputs_directory() / "latest_run.txt").write_text(args.run_name, encoding="utf-8")
        print(f"DONE {run} in {(time.monotonic() - started) / 3600:.2f} h", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
