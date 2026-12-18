"""Evaluate a policy on fixed seeds (기본 평가: Seed 0~9).

    python -m pick_place.evaluate --run latest            # 최근 학습의 policy_final
    python -m pick_place.evaluate --run <name> --model best
    python -m pick_place.evaluate --policy path/to/policy.zip
    python -m pick_place.evaluate --scripted              # 규칙 기반 정책 (환경 검증, RL 아님)

평가는 공식 시작 조건에서 진행한다. 정책은 실물에서 얻는 관측만 쓴다.
--sag, --delay로 실물 서보 처짐(rad/N·m)과 행동 지연(step)을 고정해 시험할 수 있다.

결과: evaluation_episodes.csv (회차·Seed·시작 배치·성공 여부·종료 원인·단계·시간), evaluation_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from . import ENVIRONMENT_VERSION
from .env import PickPlaceEnv, load_config
from .record_preview import PreviewWriter
from .judge import Stage
from .scene import project_directory

Policy = Callable[[np.ndarray], np.ndarray]


def outputs_directory() -> Path:
    return project_directory() / "outputs"


def resolve_run_directory(run_name: str = "latest") -> Path:
    root = outputs_directory()
    if run_name == "latest":
        latest = root / "latest_run.txt"
        if not latest.is_file():
            raise FileNotFoundError("No trained run yet. Run `python -m pick_place.train` first.")
        run_name = latest.read_text(encoding="utf-8").strip()
    directory = root / run_name
    if not directory.is_dir():
        raise FileNotFoundError(f"Run directory not found: {directory}")
    return directory


def model_policy(model) -> Policy:
    def act(observation: np.ndarray) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return action
    return act


def run_episode(env: PickPlaceEnv, policy: Policy, seed: int,
                on_step: Optional[Callable[[PickPlaceEnv, dict], None]] = None,
                on_reset: Optional[Callable[[], None]] = None) -> dict[str, Any]:
    observation, info = env.reset(seed=seed)
    if on_reset:
        on_reset()
    if on_step:
        on_step(env, info)
    episode_return, ik_rejected, floor_contacts = 0.0, 0, 0
    max_press, max_sink = 0.0, 0.0
    done = False
    while not done:
        observation, reward, terminated, truncated, info = env.step(policy(observation))
        episode_return += reward
        ik_rejected += int(info["ik_rejected"])
        floor_contacts += int(info["robot_floor_contact"])
        max_press = max(max_press, info["cube_floor_force_n"] + info["robot_floor_force_n"])
        max_sink = max(max_sink, info["cube_sink_m"])
        done = terminated or truncated
        if on_step:
            on_step(env, info)
    x, y, yaw = info["start_pose"]
    return {
        "seed": seed,
        "start_x_m": round(float(x), 4),
        "start_y_m": round(float(y), 4),
        "start_yaw_deg": round(float(np.degrees(yaw)), 1),
        "success": bool(info["is_success"]),
        "termination_reason": info["termination_reason"],
        "final_goal_status": "inside" if info["judge"]["in_goal"] else "outside",
        "final_goal_overrun_mm": info["judge"]["goal_overrun_mm"],
        "first_goal_exit_s": info["judge"]["first_goal_exit_s"],
        "stage_reached": Stage(info["stage"]).name,
        "sim_time_s": round(float(info["sim_time"]), 2),
        "return": round(episode_return, 3),
        "ik_rejected_steps": ik_rejected,
        "robot_floor_contact_steps": floor_contacts,
        "max_surface_force_n": round(max_press, 2),
        "max_cube_sink_mm": round(1e3 * max_sink, 2),
        "final_cube_x_m": round(float(info["cube_position"][0]), 4),
        "final_cube_y_m": round(float(info["cube_position"][1]), 4),
    }


def evaluate(env: PickPlaceEnv, policy: Policy, seeds: list[int],
             on_reset: Optional[Callable[[], None]] = None,
             preview: Optional[PreviewWriter] = None) -> tuple[dict, list[dict]]:
    if preview is not None:
        from .trial_view import trial_cameras, trial_frame
        cameras = trial_cameras()
    rows = []
    for trial, seed in enumerate(seeds, start=1):
        def show(environment, info):
            if preview.enabled:
                preview.write(trial_frame(environment, info, cameras, trial, len(seeds), seed))

        row = {"trial": trial, **run_episode(env, policy, seed, on_reset=on_reset,
                                             on_step=show if preview is not None else None)}
        rows.append(row)
    return summarize(rows), rows


def summarize(rows: list[dict]) -> dict:
    successes = sum(row["success"] for row in rows)
    stages = [row["stage_reached"] for row in rows]
    summary = {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": successes / max(1, len(rows)),
        "reasons": {r: sum(row["termination_reason"] == r for row in rows)
                    for r in sorted({row["termination_reason"] for row in rows})},
        "stages": {s.name: stages.count(s.name) for s in Stage},
        "mean_success_time_s": (float(np.mean([r["sim_time_s"] for r in rows if r["success"]]))
                                if successes else None),
        "max_surface_force_n": max((r["max_surface_force_n"] for r in rows), default=0.0),
        "mean_max_surface_force_n": float(np.mean([r["max_surface_force_n"] for r in rows])) if rows else 0.0,
        "max_cube_sink_mm": max((r["max_cube_sink_mm"] for r in rows), default=0.0),
        "environment_version": ENVIRONMENT_VERSION,
    }
    return summary


def _evaluate_chunk(job: tuple) -> list[dict]:
    import torch

    from .policy import load_actor
    from .vec_env import release_memory
    policy_path, seeds, dynamics = job
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    release_memory()
    env.set_fixed_dynamics(**dynamics)
    act = model_policy(load_actor(policy_path))
    try:
        return [run_episode(env, act, seed) for seed in seeds]
    finally:
        env.close()


def evaluate_parallel(policy_path: str | Path, seeds: list[int], dynamics: dict, jobs: int) -> tuple[dict, list[dict]]:
    """evaluate()와 같은 결과를 프로세스 여러 개로 계산한다 (회차는 시드로만 정해진다)."""
    from .vec_env import shared_context
    jobs = max(1, min(int(jobs), len(seeds)))
    chunks = [(str(policy_path), seeds[i::jobs], dynamics) for i in range(jobs)]
    with shared_context().Pool(jobs) as pool:
        rows = [row for part in pool.map(_evaluate_chunk, chunks) for row in part]
    rows = [{"trial": i, **row} for i, row in enumerate(sorted(rows, key=lambda row: row["seed"]), start=1)]
    return summarize(rows), rows


def print_rows(summary: dict, rows: list[dict]) -> None:
    for row in rows:
        print(f"trial {row['trial']:2d} seed {row['seed']:5d} "
              f"start=({row['start_x_m']:.3f}, {row['start_y_m']:+.3f}, {row['start_yaw_deg']:+6.1f}°) "
              f"{'SUCCESS' if row['success'] else 'fail   '} {row['termination_reason']:22s} "
              f"stage={row['stage_reached']:16s} t={row['sim_time_s']:.2f}s "
              f"goal={row['final_goal_status']} overrun={row['final_goal_overrun_mm']:.2f} mm "
              f"first_exit_s={row['first_goal_exit_s']}")
    print(f"success {summary['successes']}/{summary['episodes']} ({100 * summary['success_rate']:.0f}%)")


def write_results(summary: dict, rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (directory / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_policy(args, env: PickPlaceEnv) -> tuple[Policy, Path, Optional[Callable[[], None]]]:
    """Returns (policy, output directory, per-episode reset hook)."""
    if args.scripted:
        from .scripted import ScriptedPickPlace
        scripted = ScriptedPickPlace(env)
        return scripted, outputs_directory() / "scripted", scripted.reset
    from .policy import load_actor
    if args.policy:
        path = Path(args.policy).expanduser().resolve()
        directory = path.parent
    else:
        directory = resolve_run_directory(args.run)
        path = directory / f"policy_{args.model}.zip"
    model = load_actor(path)
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(f"policy observation shape {model.observation_space.shape} does not match {env.observation_space.shape}")
    print(f"Policy: {path}")
    return model_policy(model), directory, None


def add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", default="latest")
    parser.add_argument("--model", choices=("best", "final"), default="final")
    parser.add_argument("--policy", default=None, help="explicit policy .zip")
    parser.add_argument("--scripted", action="store_true", help="rule-based policy")
    parser.add_argument("--seeds", default=None, help="e.g. 0-9 or 0,3,5 (default: config)")


def seeds_from_args(text: Optional[str]) -> list[int]:
    if text is None:
        return [int(s) for s in load_config()["evaluation"]["seeds"]]
    from .scripted import parse_seeds
    return parse_seeds(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sag", type=float, default=0.0, help="서보 처짐 rad/N·m (실물 약 0.14)")
    parser.add_argument("--delay", type=int, default=0, help="명령 지연 step (50 ms씩)")
    parser.add_argument("--jobs", type=int, default=1, help="병렬 프로세스 수")
    parser.add_argument("--preview", action="store_true", help="Show this evaluation live")
    args = parser.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    preview = PreviewWriter(None, True) if args.preview else None
    env = PickPlaceEnv(render_mode="rgb_array", render_size=(400, 280)) if args.preview else PickPlaceEnv()
    env.set_fixed_dynamics(sag_rad_per_nm=args.sag, command_delay_steps=args.delay)
    try:
        policy, directory, on_reset = load_policy(args, env)
        seeds = seeds_from_args(args.seeds)
        if args.jobs > 1 and preview is None and not args.scripted:
            path = args.policy or directory / f"policy_{args.model}.zip"
            summary, rows = evaluate_parallel(path, seeds, env._fixed_dynamics, args.jobs)
        else:
            summary, rows = evaluate(env, policy, seeds, on_reset=on_reset, preview=preview)
        print_rows(summary, rows)
        out = args.output_dir or directory / "evaluation"
        write_results(summary, rows, out)
        print(f"Results: {out}")
    finally:
        if preview is not None:
            preview.release()
        env.close()


if __name__ == "__main__":
    main()
