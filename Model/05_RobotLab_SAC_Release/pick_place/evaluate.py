"""Evaluate a policy on fixed seeds (제출 기준: Seed 0~9).

    python -m pick_place.evaluate --run latest            # 최근 학습의 policy_final
    python -m pick_place.evaluate --run <name> --model best
    python -m pick_place.evaluate --policy path/to/policy.zip
    python -m pick_place.evaluate --scripted              # 규칙 기반 정책 (환경 검증)

결과: evaluation_episodes.csv (회차·Seed·시작 배치·성공 여부·종료 원인·단계·시간), evaluation_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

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


def sac_policy(model) -> Policy:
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
    done = False
    while not done:
        observation, reward, terminated, truncated, info = env.step(policy(observation))
        episode_return += reward
        ik_rejected += int(info["ik_rejected"])
        floor_contacts += int(info["robot_floor_contact"])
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
        "reward_type": env.reward_type,
        "environment_version": env.environment_version,
    }
    return summary, rows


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
    from stable_baselines3 import SAC
    if args.policy:
        path = Path(args.policy).expanduser().resolve()
        directory = path.parent
    else:
        directory = resolve_run_directory(args.run)
        path = directory / f"policy_{args.model}.zip"
    if not path.is_file():
        raise FileNotFoundError(f"Policy not found: {path}")
    model = SAC.load(str(path), device="cpu")
    if getattr(model,'observer_settings',None) is not None:
        from .fused_tracker import configure_observer
        configure_observer(env,model.observer_settings)
    version = getattr(model, "environment_version", None)
    if version is not None and version != env.environment_version:
        raise ValueError(f"policy was trained on {version}, environment is {env.environment_version}")
    print(f"Policy: {path}")
    if model.observation_space.shape != env.observation_space.shape:
        from .sensor_history import HistoryActor, HISTORY_SIZE, TIME_SCALES
        if model.observation_space.shape not in ((HISTORY_SIZE,), (HISTORY_SIZE+len(TIME_SCALES),), (HISTORY_SIZE+len(TIME_SCALES)+12,)):
            raise ValueError(f"Unsupported actor observation space {model.observation_space.shape}")
        actor = HistoryActor(model)
        return actor, directory, actor.reset
    return sac_policy(model), directory, None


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
    parser.add_argument("--preview", action="store_true", help="Show this evaluation live")
    args = parser.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    preview = PreviewWriter(None, True) if args.preview else None
    env = PickPlaceEnv(render_mode="rgb_array", render_size=(400, 280)) if args.preview else PickPlaceEnv()
    try:
        policy, directory, on_reset = load_policy(args, env)
        summary, rows = evaluate(env, policy, seeds_from_args(args.seeds), on_reset=on_reset, preview=preview)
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
