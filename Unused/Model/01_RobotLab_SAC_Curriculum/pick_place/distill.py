"""Stage 2: distill the privileged RL teacher into a deployable student (DAgger).

    python -m pick_place.distill --teacher outputs/teacher_s13/policy_best.zip --run-name distill_s13
    python -m pick_place.distill --teacher ... --run-name smoke --rounds 1 --episodes 4 --validation-episodes 2
    python -m pick_place.distill --teacher ... --run-name distill_h4 --history 4   # 학생이 최근 4 step 관측을 봄
    python -m pick_place.distill --teacher ... --run-name d --rounds 32 --updates 10000 --net-arch 512 512 512 \
        --lift-weight 4 --device cuda   # 학습량·망 크기·쥔 뒤 들기 구간 가중치 (기본값이면 이전과 같음)

teacher는 train.py --role teacher로 학습한 SAC 정책(특권 관측)이다. 규칙 기반 정책은 쓰지 않는다.
매 회차 학생과 teacher를 섞어 실행하고(teacher 비율은 회차마다 감소), 방문한 모든 상태에 대해
teacher가 특권 관측으로 낸 행동을 학생 관측의 정답으로 모은다 (Ross et al., 2011).
학생 actor는 누적 데이터로 학습한다: 결정적 행동의 MSE + 탐색 분산을 initial_std로 맞추는 항.
--lift-weight W는 '쥐었고 아직 운반 인정 전'인 상태(쥔 직후 들어 올리는 구간)의 MSE에 W배 가중치를 준다.
이 구간에서 학생이 선생처럼 먼저 수직으로 들지 않고 대각선으로 들다 끌기 판정에 걸리기 때문이다.
결과는 SAC 형식으로 저장하므로 train.py --role student --init-policy로 바로 미세조정할 수 있다.

outputs/<run>/ 에 policy_best.zip, round_<k>.zip, history.csv, teacher_validation.json, metrics.json 저장.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import ENVIRONMENT_VERSION
from .env import PickPlaceEnv, load_config
from .evaluate import outputs_directory, run_episode, sac_policy
from .judge import Stage

DAGGER_SEED_START = 200_000
_worker: dict = {}


def _init_worker(teacher_path: str, stage_probabilities: dict, randomize: bool, history: int) -> None:
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    train_env = PickPlaceEnv(observation_mode="student", randomize=randomize, student_history=history)
    train_env.set_curriculum(stage_probabilities)
    _worker.update(
        teacher=SAC.load(teacher_path, device="cpu"),
        train_env=train_env,
        validation_env=PickPlaceEnv(observation_mode="student", student_history=history),
        student=None, student_path=None,
    )


def _student(path: Optional[str]):
    from stable_baselines3 import SAC
    if path is None:
        return None
    if _worker["student_path"] != path:
        _worker["student"] = SAC.load(path, device="cpu")
        _worker["student_path"] = path
    return _worker["student"]


def _collect(job: tuple) -> dict:
    """One DAgger episode: returns student observations, teacher labels and the outcome."""
    seed, student_path, teacher_share, chunk = job
    env, teacher, student = _worker["train_env"], _worker["teacher"], _student(student_path)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    observations, labels, lifting = [], [], []
    use_teacher, done, step, info = True, False, 0, {}
    while not done:
        views = env.last_observations()
        label, _ = teacher.predict(views["teacher"], deterministic=True)
        observations.append(views["student"])
        labels.append(label)
        judge = env.judge_state()
        lifting.append(judge.grasped and not judge.carried)
        if step % chunk == 0:
            use_teacher = student is None or rng.random() < teacher_share
        action = label if use_teacher else student.predict(views["student"], deterministic=True)[0]
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
    return {"observations": np.asarray(observations, np.float32), "labels": np.asarray(labels, np.float32),
            "lifting": np.asarray(lifting, bool),
            "success": bool(info["is_success"]), "start_stage": info["start_stage"]}


def _validate(job: tuple) -> dict:
    seed, path, role = job
    model = _worker["teacher"] if role == "teacher" else _student(path)
    env = _worker["validation_env"]
    env.set_observation_mode("teacher" if role == "teacher" else "student")
    return run_episode(env, sac_policy(model), seed)


def _summary(rows: list[dict]) -> tuple[float, float]:
    success = sum(r["success"] for r in rows) / len(rows)
    stage = sum(Stage[r["stage_reached"]] for r in rows) / len(rows)
    return success, stage


def main() -> None:
    import torch
    from stable_baselines3 import SAC

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None, help="episodes per round")
    parser.add_argument("--validation-episodes", type=int, default=None)
    parser.add_argument("--no-randomize", action="store_true")
    parser.add_argument("--history", type=int, default=None,
                        help="학생이 이어 붙여 보는 최근 관측 수 (기본: config distill.student_history)")
    parser.add_argument("--updates", type=int, default=None, help="라운드당 actor 업데이트 수 (기본: config)")
    parser.add_argument("--net-arch", type=int, nargs="+", default=None,
                        help="학생 망 은닉층 (기본: config training.network_architecture)")
    parser.add_argument("--lift-weight", type=float, default=1.0,
                        help="쥐었고 운반 인정 전인 상태의 MSE 가중치 (1 = 가중치 없음)")
    parser.add_argument("--device", default="cpu", help="actor 업데이트 장치 (수집 프로세스는 항상 CPU)")
    args = parser.parse_args()

    config = load_config()
    cfg, training = config["distill"], config["training"]
    rounds = int(args.rounds or cfg["rounds"])
    history = int(args.history or cfg.get("student_history", 1))
    episodes = int(args.episodes or cfg["episodes_per_round"])
    updates = int(args.updates or cfg["updates_per_round"])
    net_arch = list(args.net_arch or training["network_architecture"])
    shares = list(cfg["teacher_share"])
    if len(shares) < rounds:
        shares += [shares[-1]] * (rounds - len(shares))
    validation_seeds = list(range(int(cfg["validation_seed"]),
                                  int(cfg["validation_seed"]) + int(args.validation_episodes or cfg["validation_episodes"])))

    teacher = SAC.load(str(args.teacher), device="cpu")
    if getattr(teacher, "observation_mode", None) != "teacher":
        parser.error("--teacher must be a policy trained with train.py --role teacher")
    if getattr(teacher, "environment_version", None) != ENVIRONMENT_VERSION:
        parser.error(f"teacher was trained on {getattr(teacher, 'environment_version', None)}")
    del teacher

    run_directory = outputs_directory() / args.run_name
    if run_directory.exists():
        parser.error(f"Run already exists: {run_directory}")
    run_directory.mkdir(parents=True)

    torch.manual_seed(int(training["seed"]))
    rng = np.random.default_rng(int(training["seed"]))
    student_config = training["student"]
    student = SAC(
        "MlpPolicy", PickPlaceEnv(observation_mode="student", student_history=history),
        learning_rate=float(training["learning_rate"]), buffer_size=1, learning_starts=0,
        batch_size=int(training["batch_size"]), gamma=float(training["gamma"]),
        ent_coef=student_config.get("ent_coef", training["ent_coef"]),
        policy_kwargs={"net_arch": net_arch},
        seed=int(training["seed"]), device=args.device,
    )
    student.environment_version = ENVIRONMENT_VERSION
    student.observation_mode = "student"
    student.student_history = history
    actor = student.policy.actor
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(cfg["learning_rate"]))
    target_log_std = float(np.log(float(cfg.get("initial_std", 0.2))))

    history_path = run_directory / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["round", "teacher_share", "episodes", "samples", "collect_success_rate",
                                     "bc_loss", "validation_success_rate", "validation_mean_stage", "elapsed_s"])
    started = time.monotonic()
    data_x, data_y, data_lift = [], [], []
    best, best_path = (-1.0, -1.0), None
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(args.workers, mp_context=context, initializer=_init_worker,
                             initargs=(str(args.teacher), dict(cfg["stage_probabilities"]),
                                       not args.no_randomize, history)) as pool:
        teacher_rows = list(pool.map(_validate, [(s, None, "teacher") for s in validation_seeds]))
        teacher_score = _summary(teacher_rows)
        (run_directory / "teacher_validation.json").write_text(json.dumps(
            {"success_rate": teacher_score[0], "mean_stage": teacher_score[1], "rows": teacher_rows},
            indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"teacher validation(full) success={teacher_score[0]:.0%} mean_stage={teacher_score[1]:.2f} "
              f"| student history={history}", flush=True)

        current: Optional[str] = None
        for k in range(1, rounds + 1):
            share = float(shares[k - 1])
            # 평가(0~9)·검증·벤치마크(1700000~) Seed와 겹치지 않는 구간
            seeds = [DAGGER_SEED_START + 1000 * k + i for i in range(episodes)]
            results = list(pool.map(_collect, [(s, current, share, 10) for s in seeds]))
            data_x.extend(r["observations"] for r in results)
            data_y.extend(r["labels"] for r in results)
            data_lift.extend(r["lifting"] for r in results)
            device = student.device
            x = torch.from_numpy(np.concatenate(data_x)).to(device)
            y = torch.from_numpy(np.clip(np.concatenate(data_y), -1.0, 1.0)).to(device)
            w = torch.from_numpy(np.where(np.concatenate(data_lift), args.lift_weight, 1.0).astype(np.float32)).to(device)
            loss_value = 0.0
            for _ in range(updates):
                ids = torch.from_numpy(rng.integers(0, len(x), size=int(cfg["batch_size"]))).to(device)
                mean_actions, log_std, _ = actor.get_action_dist_params(x[ids])
                prediction = torch.tanh(mean_actions)
                per_sample = ((prediction - y[ids]) ** 2).mean(dim=1)
                loss = ((w[ids] * per_sample).sum() / w[ids].sum()
                        + 0.01 * ((log_std - target_log_std) ** 2).mean())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = float(loss.item())
            path = run_directory / f"round_{k}.zip"
            student.save(str(path))
            current = str(path)
            rows = list(pool.map(_validate, [(s, current, "student") for s in validation_seeds]))
            score = _summary(rows)
            if score > best:
                best, best_path = score, path
                student.save(str(run_directory / "policy_best"))
            collect_rate = sum(r["success"] for r in results) / len(results)
            elapsed = time.monotonic() - started
            with history_path.open("a", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow([k, share, len(results), len(x), round(collect_rate, 3),
                                             round(loss_value, 5), score[0], score[1], round(elapsed)])
            print(f"round {k}/{rounds} teacher_share={share:.2f} samples={len(x)} collect_success={collect_rate:.0%} "
                  f"bc_loss={loss_value:.4f} | student validation(full) success={score[0]:.0%} "
                  f"mean_stage={score[1]:.2f} | elapsed {elapsed:.0f}s", flush=True)

    metrics = {"teacher": str(args.teacher), "teacher_validation": teacher_score, "rounds": rounds,
               "student_history": history, "episodes_per_round": episodes, "updates_per_round": updates,
               "net_arch": net_arch, "lift_weight": args.lift_weight,
               "lifting_share": float(np.concatenate(data_lift).mean()) if data_lift else None,
               "best_round": best_path.name if best_path else None,
               "best_validation": {"success_rate": best[0], "mean_stage": best[1]},
               "samples": int(sum(len(a) for a in data_x)), "seconds": time.monotonic() - started}
    (run_directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved: {run_directory / 'policy_best.zip'} (from {metrics['best_round']})")


if __name__ == "__main__":
    main()
