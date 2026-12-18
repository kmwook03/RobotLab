"""Train SAC policies: privileged teacher (stage 1) and deployable student fine-tuning (stage 3).

    python -m pick_place.train --role teacher --run-name teacher_s13
    python -m pick_place.distill --teacher outputs/teacher_s13/policy_best.zip --run-name distill_s13
    python -m pick_place.train --role student --init-policy outputs/distill_s13/policy_best.zip --run-name student_s13
    python -m pick_place.train --role asymmetric --init-policy outputs/distill_s13/policy_best.zip \
        --teacher outputs/teacher_s13/policy_final.zip --run-name asym_s13
    python -m pick_place.train --role teacher --steps 20000 --n-envs 2 --run-name smoke   # 동작 확인용
    python -m pick_place.train --role teacher --resume outputs/teacher_s13/policy_final.zip \
        --steps 1000000 --run-name teacher_s13_cont      # 이어 학습 (커리큘럼은 원래 run의 마지막 단계부터)

teacher  : 특권 관측(teacher) + 커리큘럼(place -> carry -> grasp -> full) + 도메인 무작위화로 SAC 학습.
student  : 실물 관측(student)만 쓰는 정책. distill.py가 DAgger로 만든 actor에서 시작해
           critic_warmup_steps 동안 critic만 학습한 뒤 actor까지 SAC로 미세조정한다.
asymmetric: student와 같지만 critic이 특권 관측도 본다 (asymmetric.py). critic은 선생 critic에서, actor는 증류된
           학생에서 시작하고, BC 대상은 선생 actor(bc_target: teacher) 또는 증류 actor 사본(distilled)이다.
           policy_best.zip·policy_final.zip은 학생 전용으로 내보낸 정책이고, 학습 모델은 asym_*.zip이다.
두 역할 모두 정책이 5차원 행동(EE xyz·yaw 이동, 그리퍼 개폐)을 직접 출력한다. 규칙 기반 제어기·시연은 쓰지 않는다.

outputs/<run>/ 에 config_used.yaml, reward_used.py, policy_best.zip, policy_final.zip,
checkpoints/, tensorboard/, monitor/, evaluations/history.csv, curriculum.csv, metrics.json 저장.
검증(best 선정)은 항상 공식 시작 조건(full), 무작위화 없이 한다.

이어 학습(--resume, teacher 전용): 저장된 모델(policy_*.zip 또는 checkpoints/*.zip)의 가중치·옵티마이저·엔트로피
계수를 불러 새 run 폴더에서 계속한다. step은 0부터 다시 세며 --steps는 '추가로' 학습할 step 수다.
커리큘럼은 --resume-stage, 없으면 원래 run의 curriculum.csv에서 그 모델이 저장된 step의 단계부터 시작한다
(단계별 최근 성공률 기록은 비운 채 시작). replay buffer는 --resume-buffer로 주지 않으면 비어 있으므로
처음 learning_starts step은 무작위 행동으로 다시 모은다. 원래 run에 --save-replay-buffer를 주면 끝에 저장된다.
주의: buffer 없이 이어 학습한 teacher_s13_v4_cont는 업데이트 시작 직후 모든 단계 성공률이 무너졌다
(release 100→21%, carry 69→0%). buffer 없이는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import shutil
import time
from pathlib import Path

import yaml

from . import ENVIRONMENT_VERSION
from .env import PickPlaceEnv, load_config
from .evaluate import evaluate, outputs_directory, sac_policy
from .reward import REWARD_TYPES
from .curriculum import STAGES
from .scene import project_directory

ROLE_OBSERVATION = {"teacher": "teacher", "student": "student", "asymmetric": "asymmetric"}
FINETUNE_ROLES = ("student", "asymmetric")       # 증류된 학생 actor에서 시작하는 역할


def _format_seconds(seconds: float) -> str:
    minutes, secs = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s" if hours else f"{minutes}m {secs:02d}s"


def resume_run_directory(model_path: Path) -> Path:
    """outputs/<run>/policy_final.zip 또는 outputs/<run>/checkpoints/sac_*.zip -> outputs/<run>."""
    model_path = Path(model_path)
    return model_path.parent.parent if model_path.parent.name == "checkpoints" else model_path.parent


def curriculum_frontier_at(curriculum_csv: Path, timesteps: int) -> str | None:
    """curriculum.csv에서 timesteps 시점의 frontier 단계 (기록이 없으면 None)."""
    frontier = None
    with Path(curriculum_csv).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["timesteps"]) > timesteps:
                break
            frontier = row["frontier"]
    return frontier


def main() -> None:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    from .curriculum import CurriculumScheduler

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=tuple(ROLE_OBSERVATION), required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--reward", choices=REWARD_TYPES, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1, help="torch threads for gradient updates")
    parser.add_argument("--device", default=None, help="cpu | cuda (기본: config.yaml training.device)")
    parser.add_argument("--init-policy", type=Path, default=None,
                        help="student·asymmetric: distill.py가 저장한 정책 (actor 초기값)")
    parser.add_argument("--teacher", type=Path, default=None,
                        help="asymmetric: 선생 정책 (critic 초기값, bc_target=teacher이면 BC 대상)")
    parser.add_argument("--critic-warmup-steps", type=int, default=None,
                        help="student: actor 고정 step 수 (기본: config training.student.critic_warmup_steps)")
    parser.add_argument("--bc-weight", type=float, default=None,
                        help="student: 증류 actor 고정 사본에 대한 BC 항 가중 (기본: config training.student.bc_weight)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="teacher: 이 모델(policy_*.zip, checkpoints/*.zip)에서 이어 학습. --steps는 추가 step 수")
    parser.add_argument("--resume-stage", choices=STAGES, default=None,
                        help="이어 학습의 커리큘럼 시작 단계 (기본: 원래 run의 curriculum.csv에서 그 모델 시점의 단계)")
    parser.add_argument("--resume-buffer", type=Path, default=None,
                        help="이어 학습에 쓸 replay buffer (--save-replay-buffer로 저장한 replay_buffer.pkl)")
    parser.add_argument("--save-replay-buffer", action="store_true",
                        help="학습 끝에 replay_buffer.pkl 저장 (이어 학습용, 선생 100만 개 기준 약 400 MB)")
    parser.add_argument("--no-curriculum", action="store_true", help="공식 시작 조건으로만 학습 (비교실험)")
    parser.add_argument("--no-randomize", action="store_true", help="도메인 무작위화 끄기 (비교실험)")
    args = parser.parse_args()

    config = load_config()
    training = config["training"]
    role_config = training[args.role]
    observation_mode = ROLE_OBSERVATION[args.role]
    reward_type = args.reward or config["reward"]["type"]
    total_steps = int(args.steps or role_config["total_timesteps"])
    seed = int(training["seed"] if args.seed is None else args.seed)
    n_envs = int(args.n_envs or training["n_envs"])
    randomize = not args.no_randomize
    use_curriculum = not args.no_curriculum
    if args.role in FINETUNE_ROLES and args.init_policy is None:
        parser.error(f"--role {args.role} requires --init-policy (distill.py output)")
    if args.role == "teacher" and args.init_policy is not None:
        parser.error("--init-policy is only for --role student or asymmetric")
    if (args.role == "asymmetric") != (args.teacher is not None):
        parser.error("--teacher is required for, and only for, --role asymmetric")
    if args.resume is None and (args.resume_stage or args.resume_buffer):
        parser.error("--resume-stage and --resume-buffer need --resume")
    if args.resume is not None:
        if args.role != "teacher":
            parser.error("--resume is only for --role teacher")
        if not args.resume.is_file():
            parser.error(f"--resume model not found: {args.resume}")
        if args.resume_buffer is not None and not args.resume_buffer.is_file():
            parser.error(f"--resume-buffer not found: {args.resume_buffer}")
        if args.resume_stage is not None and args.no_curriculum:
            parser.error("--resume-stage needs the curriculum (drop --no-curriculum)")
    torch.set_num_threads(args.threads)
    device = str(args.device or training.get("device", "cpu"))
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error(f"device={device} 이지만 torch가 CUDA를 못 찾습니다 "
                     f"(torch {torch.__version__}, 빌드 CUDA={torch.version.cuda}).")

    run_name = args.run_name or f"{args.role}_{datetime.now():%Y%m%d_%H%M%S}"
    if Path(run_name).name != run_name or run_name in (".", "..", "latest"):
        parser.error("--run-name must be a plain directory name other than 'latest'")
    run_directory = outputs_directory() / run_name
    if run_directory.exists():
        parser.error(f"Run already exists: {run_directory}")

    init_actor = None
    history = 1                     # 학생 관측 이력 길이: 증류된 정책(--init-policy)의 값을 따른다
    if args.init_policy is not None:
        source = SAC.load(str(args.init_policy), device="cpu")
        if getattr(source, "observation_mode", "student") != "student":
            parser.error("--init-policy must be a student policy (distill.py output)")
        if getattr(source, "environment_version", ENVIRONMENT_VERSION) != ENVIRONMENT_VERSION:
            parser.error(f"--init-policy was trained on {source.environment_version}")
        init_actor = source.policy.actor.state_dict()
        history = int(getattr(source, "student_history", 1))
        del source

    resume_steps, resume_stage = None, None
    if args.resume is not None:
        source = SAC.load(str(args.resume), device="cpu")
        if getattr(source, "observation_mode", None) != "teacher":
            parser.error("--resume must be a model trained with --role teacher")
        if getattr(source, "environment_version", None) != ENVIRONMENT_VERSION:
            parser.error(f"--resume was trained on {getattr(source, 'environment_version', None)}")
        resume_steps = int(source.num_timesteps)
        del source
        if use_curriculum:
            resume_stage = args.resume_stage
            if resume_stage is None:
                log = resume_run_directory(args.resume) / "curriculum.csv"
                resume_stage = curriculum_frontier_at(log, resume_steps) if log.is_file() else None
                if resume_stage is None:
                    parser.error(f"cannot read the curriculum stage from {log}; pass --resume-stage")
            if resume_stage not in training["curriculum"]["stages"]:
                parser.error(f"stage {resume_stage!r} is not in training.curriculum.stages")

    (run_directory / "checkpoints").mkdir(parents=True)
    (run_directory / "evaluations").mkdir()
    shutil.copyfile(project_directory() / "config.yaml", run_directory / "config_used.yaml")
    shutil.copyfile(Path(__file__).with_name("reward.py"), run_directory / "reward_used.py")
    (run_directory / "run_effective.yaml").write_text(yaml.safe_dump({
        "role": args.role, "observation_mode": observation_mode, "reward_type": reward_type,
        "total_timesteps": total_steps, "seed": seed, "n_envs": n_envs, "device": device, "curriculum": use_curriculum,
        "randomize": randomize, "init_policy": str(args.init_policy) if args.init_policy else None,
        "critic_warmup_steps": (role_config.get("critic_warmup_steps") if args.critic_warmup_steps is None
                                else args.critic_warmup_steps) if args.role in FINETUNE_ROLES else None,
        "bc_weight": (role_config.get("bc_weight", 0.0) if args.bc_weight is None else args.bc_weight)
                     if args.role in FINETUNE_ROLES else None,
        "bc_target": role_config.get("bc_target", "distilled") if args.role in FINETUNE_ROLES else None,
        "teacher": str(args.teacher) if args.teacher else None,
        "ent_coef": str(role_config.get("ent_coef", training["ent_coef"])),
        "student_history": history,
        "environment_version": ENVIRONMENT_VERSION,
        "resume_from": str(args.resume) if args.resume else None,
        "resume_source_timesteps": resume_steps,
        "resume_stage": resume_stage,
        "resume_buffer": str(args.resume_buffer) if args.resume_buffer else None,
    }, sort_keys=False), encoding="utf-8")

    env_kwargs = {"reward_type": reward_type, "observation_mode": observation_mode, "randomize": randomize,
                  "student_history": history}
    env = make_vec_env(
        PickPlaceEnv, n_envs=n_envs, seed=seed, env_kwargs=env_kwargs,
        vec_env_cls=SubprocVecEnv if n_envs > 1 else DummyVecEnv,
        monitor_dir=str(run_directory / "monitor"),
        monitor_kwargs={"info_keywords": ("is_success", "termination_reason", "stage", "start_stage")},
    )
    validation_env = PickPlaceEnv(reward_type=reward_type, observation_mode=observation_mode,
                                  student_history=history)
    validation_seeds = list(range(int(training["validation_seed"]),
                                  int(training["validation_seed"]) + int(training["validation_episodes"])))

    curriculum_config = training["curriculum"]
    scheduler = None
    if use_curriculum:
        stages = list(curriculum_config["stages"])
        scheduler = CurriculumScheduler(
            stages, curriculum_config["advance_success_rate"], curriculum_config["window_episodes"],
            curriculum_config["frontier_probability"],
            # 증류된 학생은 이미 전체 동작을 배운 상태이므로 마지막 단계 비율로 시작한다
            # 이어 학습은 원래 run이 멈춘 단계부터
            start_index=(stages.index(resume_stage) if resume_stage is not None
                         else 0 if args.role == "teacher" else len(stages) - 1),
        )
        env.env_method("set_curriculum", scheduler.probabilities())

    class CurriculumCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.path = run_directory / "curriculum.csv"
            with self.path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(["timesteps", "event", "frontier", "probabilities", "success_rates"])
            self._write("start")

        def _rates(self) -> dict:
            return {s: (None if scheduler.success_rate(s) is None else round(scheduler.success_rate(s), 3))
                    for s in scheduler.stages}

        def _write(self, event: str) -> None:
            with self.path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([self.num_timesteps, event, scheduler.frontier,
                                             json.dumps(scheduler.probabilities()), json.dumps(self._rates())])

        def _on_step(self) -> bool:
            for done, info in zip(self.locals["dones"], self.locals["infos"]):
                if not done:
                    continue
                if scheduler.record(info["start_stage"], info["is_success"]):
                    self.training_env.env_method("set_curriculum", scheduler.probabilities())
                    self._write("advance")
                    print(f"[{self.num_timesteps}] curriculum -> {scheduler.frontier} "
                          f"{scheduler.probabilities()}", flush=True)
            if self.n_calls % 1000 == 0:
                self.logger.record("curriculum/frontier_index", scheduler.index)
                for stage, rate in self._rates().items():
                    if rate is not None:
                        self.logger.record(f"curriculum/success_{stage}", rate)
            return True

    class CriticWarmup(BaseCallback):
        """student: actor를 고정하고 critic만 학습 (증류된 actor가 무작위 critic에 망가지지 않게)."""

        def __init__(self, steps: int) -> None:
            super().__init__()
            self.steps = int(steps)
            self.frozen = False

        def _set(self, trainable: bool) -> None:
            for parameter in self.model.policy.actor.parameters():
                parameter.requires_grad_(trainable)
            self.frozen = not trainable

        def _on_training_start(self) -> None:
            if self.steps > 0:
                self._set(False)
                print(f"Critic warm-up: actor frozen for {self.steps} steps", flush=True)

        def _on_step(self) -> bool:
            if self.frozen and self.num_timesteps >= self.steps:
                self._set(True)
                print(f"[{self.num_timesteps}] actor unfrozen", flush=True)
            return True

    class ProgressAndValidation(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.started = time.monotonic()
            self.interval = int(training["validation_interval"])
            self.next_validation = self.interval
            self.best = (-1.0, -1.0)
            self.validation_seconds = 0.0
            self.history = run_directory / "evaluations" / "history.csv"
            with self.history.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(["timesteps", "success_rate", "mean_stage", "frontier", "elapsed_s"])

        def _on_step(self) -> bool:
            if self.num_timesteps < self.next_validation:
                return True
            self.next_validation += self.interval
            started = time.monotonic()
            summary, rows = evaluate(validation_env, sac_policy(self.model), validation_seeds)
            from .judge import Stage
            mean_stage = sum(Stage[r["stage_reached"]] for r in rows) / len(rows)
            elapsed = time.monotonic() - self.started
            frontier = scheduler.frontier if scheduler else "full"
            with self.history.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([self.num_timesteps, summary["success_rate"], mean_stage, frontier,
                                             round(elapsed)])
            score = (summary["success_rate"], mean_stage)
            if score > self.best:
                self.best = score
                save_policy("best")
            self.logger.record("validation/success_rate", summary["success_rate"])
            self.logger.record("validation/mean_stage", mean_stage)
            rate = self.num_timesteps / max(elapsed, 1e-9)
            print(f"[{self.num_timesteps}/{total_steps}] validation(full) success={summary['success_rate']:.0%} "
                  f"mean_stage={mean_stage:.2f} | curriculum={frontier} | updates={self.model._n_updates} "
                  f"| elapsed {_format_seconds(elapsed)} "
                  f"ETA {_format_seconds((total_steps - self.num_timesteps) / max(rate, 1e-9))}", flush=True)
            self.validation_seconds += time.monotonic() - started
            return True

    from .anchored_sac import AnchoredSAC
    from . import asymmetric

    def new_model(policy_class, policy_kwargs, bc_weight):
        return AnchoredSAC(
            policy_class, env, bc_weight=bc_weight,
            learning_rate=float(training["learning_rate"]),
            buffer_size=int(training["buffer_size"]),
            learning_starts=int(role_config.get("learning_starts", training["learning_starts"])),
            batch_size=int(training["batch_size"]),
            gamma=float(training["gamma"]),
            tau=float(training["tau"]),
            ent_coef=role_config.get("ent_coef", training["ent_coef"]),
            train_freq=int(training["train_freq"]),
            gradient_steps=int(training["gradient_steps"]),
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(run_directory / "tensorboard"),
            seed=seed, device=device, verbose=1,
        )
    bc_weight = 0.0
    if args.role in FINETUNE_ROLES:
        bc_weight = float(role_config.get("bc_weight", 0.0) if args.bc_weight is None else args.bc_weight)
    net_arch = list(training["network_architecture"])
    if args.role == "asymmetric":
        policy_class, policy_kwargs = asymmetric.AsymmetricSACPolicy, asymmetric.policy_kwargs(history, net_arch)
    else:
        policy_class, policy_kwargs = "MlpPolicy", {"net_arch": net_arch}
    if args.resume is not None:
        # 가중치·옵티마이저·엔트로피 계수를 그대로 불러온다. 하이퍼파라미터는 저장된 값을 쓴다.
        model = AnchoredSAC.load(str(args.resume), env=env, device=device,
                                 tensorboard_log=str(run_directory / "tensorboard"))
        model.set_random_seed(seed)
        if args.resume_buffer is not None:
            model.load_replay_buffer(str(args.resume_buffer))
            model.learning_starts = 0       # 모아 둔 경험이 있으므로 바로 학습
        else:
            model.learning_starts = int(role_config.get("learning_starts", training["learning_starts"]))
        print(f"Resumed from {args.resume} ({resume_steps} steps) | curriculum stage {resume_stage} "
              f"| replay buffer {model.replay_buffer.size()} transitions", flush=True)
    else:
        model = new_model(policy_class, policy_kwargs, bc_weight)
    model.environment_version = ENVIRONMENT_VERSION
    model.observation_mode = observation_mode
    model.student_history = history
    if init_actor is not None:
        model.policy.actor.load_state_dict(init_actor)
        print(f"Actor initialized from {args.init_policy}", flush=True)
        bc_target = role_config.get("bc_target", "distilled")
        if args.role == "asymmetric":
            teacher = SAC.load(str(args.teacher), device="cpu")
            if getattr(teacher, "observation_mode", None) != "teacher":
                parser.error("--teacher must be a policy trained with --role teacher")
            if getattr(teacher, "environment_version", None) != ENVIRONMENT_VERSION:
                parser.error(f"--teacher was trained on {getattr(teacher, 'environment_version', None)}")
            asymmetric.transplant_teacher_critic(model, teacher)
            print(f"Critic transplanted from {args.teacher}", flush=True)
            model.set_anchor(asymmetric.teacher_anchor(model, teacher) if bc_target == "teacher" else None)
            del teacher
        else:
            if bc_target != "distilled":
                parser.error("training.student.bc_target must be 'distilled'")
            model.set_anchor()
        print(f"BC anchor: {bc_target} actor, weight {bc_weight}", flush=True)

    def save_policy(name: str) -> None:
        """policy_<name>.zip: 평가·배포용. asymmetric은 학습 모델을 asym_<name>.zip으로, 학생 전용 정책을 내보낸다."""
        if args.role == "asymmetric":
            model.save(str(run_directory / f"asym_{name}"))
            asymmetric.export_student(model, history, ENVIRONMENT_VERSION).save(str(run_directory / f"policy_{name}"))
        else:
            model.save(str(run_directory / f"policy_{name}"))

    progress = ProgressAndValidation()
    callback_list = [progress, CheckpointCallback(
        save_freq=max(1, int(training["checkpoint_frequency"]) // n_envs),
        save_path=str(run_directory / "checkpoints"), name_prefix=f"sac_{args.role}")]
    if scheduler is not None:
        callback_list.insert(0, CurriculumCallback())
    if args.role in FINETUNE_ROLES:
        warmup = role_config["critic_warmup_steps"] if args.critic_warmup_steps is None else args.critic_warmup_steps
        callback_list.insert(0, CriticWarmup(int(warmup)))

    started = time.monotonic()
    try:
        print(f"Run: {run_name} | role={args.role} obs={observation_mode} | reward={reward_type} "
              f"| steps={total_steps} | envs={n_envs} | seed={seed} | curriculum={use_curriculum} "
              f"| randomize={randomize}", flush=True)
        model.learn(total_timesteps=total_steps, callback=CallbackList(callback_list), reset_num_timesteps=True,
                    log_interval=int(training["log_interval"]), tb_log_name="sac")
        save_policy("final")
        if args.save_replay_buffer:
            model.save_replay_buffer(str(run_directory / "replay_buffer.pkl"))
        if not (run_directory / "policy_best.zip").exists():
            shutil.copyfile(run_directory / "policy_final.zip", run_directory / "policy_best.zip")
        (outputs_directory() / "latest_run.txt").write_text(run_name, encoding="utf-8")
        elapsed = time.monotonic() - started
        metrics = {
            "run_name": run_name, "role": args.role, "observation_mode": observation_mode,
            "reward_type": reward_type, "total_timesteps": int(model.num_timesteps),
            "resume_from": str(args.resume) if args.resume else None,
            "resume_source_timesteps": resume_steps,
            "training_seconds": elapsed, "validation_seconds": progress.validation_seconds,
            "steps_per_second": model.num_timesteps / max(elapsed, 1e-9),
            "gradient_updates": int(model._n_updates),
            "best_validation": {"success_rate": progress.best[0], "mean_stage": progress.best[1]},
            "curriculum_final": None if scheduler is None else {
                "frontier": scheduler.frontier, "probabilities": scheduler.probabilities()},
        }
        (run_directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved: {run_directory / 'policy_final.zip'} | time {_format_seconds(elapsed)}")
    finally:
        env.close()
        validation_env.close()


if __name__ == "__main__":
    main()
