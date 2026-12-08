"""Record the submission video: 10 trials (Seed 0~9) in one file + result summary.

    python -m pick_place.record_video --run latest --model best
    python -m pick_place.record_video --scripted --seeds 0-2       # 동작 확인

제출 규칙(TERM_PROJECT.md 1.4) 반영:
    - 회차 내부는 편집·배속 없이 control step마다 1프레임, fps = 1/control_dt (실시간 1배속)
    - 화면에 회차 번호·Seed·시뮬레이션 경과 시간 표시
    - 회차 사이에는 짧은 안내 화면만 넣음 (초기화 구간 단축은 허용)
    - 마지막에 10회 각각의 성공 여부와 전체 성공률 표시

WSL에서 화면이 깨지면:  LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=glfw python -m pick_place.record_video ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .record_preview import PreviewWriter, add_preview_options
from .trial_view import trial_cameras, trial_frame
from .env import PickPlaceEnv
from .evaluate import (add_policy_arguments, load_policy, print_rows, run_episode,
                       seeds_from_args, write_results)
from .judge import Stage

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREEN, RED, YELLOW = (255, 255, 255), (60, 220, 90), (60, 60, 230), (40, 200, 255)


def _text(image, text, origin, scale=0.8, color=WHITE, thickness=2):
    cv2.putText(image, text, origin, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)


def _card(size, lines, seconds, fps):
    width, height = size
    image = np.full((height, width, 3), 24, dtype=np.uint8)
    y = height // 2 - 30 * len(lines)
    for line, color in lines:
        _text(image, line, (60, y), 1.0, color)
        y += 60
    return [image] * max(1, int(round(seconds * fps)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_arguments(parser)
    parser.add_argument("--camera", default=None, help="Single-view override: demo_view | top_view")
    parser.add_argument("--with-top-inset", action="store_true", help="top_view를 오른쪽 위에 작게 표시")
    parser.add_argument("--output", type=Path, default=None)
    add_preview_options(parser)
    args = parser.parse_args()

    split = args.camera is None and not args.with_top_inset
    size = (800, 328) if split else (960, 720)
    cameras = trial_cameras()
    env = PickPlaceEnv(render_mode="rgb_array", render_camera=args.camera or "demo_view", render_size=(400, 280) if split else size)
    policy, directory, on_reset = load_policy(args, env)
    seeds = seeds_from_args(args.seeds)
    fps = env.metadata["render_fps"]
    output = args.output or directory / "video" / "simulation_10_trials.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    writer = PreviewWriter(writer, args.preview)
    label = "scripted (verification)" if args.scripted else "SAC policy"

    trial_index = {"value": 0, "seed": 0}

    def on_step(environment: PickPlaceEnv, info: dict) -> None:
        if split:
            frame = trial_frame(environment, info, cameras, trial_index["value"], len(seeds), trial_index["seed"])
            writer.write(frame)
            return
        frame = environment.render()
        if args.with_top_inset:
            inset = cv2.resize(environment.render_view("top_view"), (320, 240))
            frame[10:250, size[0] - 330:size[0] - 10] = inset
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        judge = info["judge"]
        _text(frame, f"Trial {trial_index['value']}/{len(seeds)}   Seed {trial_index['seed']}", (20, 40), 1.0)
        _text(frame, f"sim time {info['sim_time']:6.2f} s / 30.00 s", (20, 80), 0.9)
        _text(frame, f"stage: {Stage(info['stage']).name}", (20, 120), 0.8, YELLOW)
        status = "IN" if judge["in_goal"] else "OUT"
        line = f"Goal footprint: {status} | overrun {judge['goal_overrun_mm']:.2f} mm"
        if judge["first_goal_exit_s"] is not None:
            line += f" | first exit {judge['first_goal_exit_s']:.2f} s"
        _text(frame, line, (20, 200), 0.7, YELLOW)
        if judge["hold_time"] > 0:
            _text(frame, f"hold {judge['hold_time']:.2f} / 2.00 s", (20, 160), 0.8, YELLOW)
        if info["termination_reason"]:
            color = GREEN if info["is_success"] else RED
            _text(frame, f"RESULT: {info['termination_reason'].upper()}", (20, size[1] - 30), 1.1, color, 3)
        _text(frame, label, (size[0] - 330, size[1] - 20), 0.6)
        writer.write(frame)

    rows = []
    try:
        for trial, seed in enumerate(seeds, start=1):
            trial_index.update(value=trial, seed=seed)
            for card in _card(size, [(f"Trial {trial} / {len(seeds)}", WHITE), (f"Seed {seed}", WHITE)], 1.0, fps):
                writer.write(card)
            row = run_episode(env, policy, seed, on_step=on_step, on_reset=on_reset)
            rows.append({"trial": trial, **row})
            # 결과가 보이도록 마지막 프레임을 1초 유지 (회차 종료 후 구간)
            for _ in range(fps):
                on_step(env, {**env._info({}, 0.0, None)})

        successes = sum(r["success"] for r in rows)
        lines = [("Simulation results", WHITE)]
        lines += [(f"Trial {r['trial']:2d}  Seed {r['seed']:3d}  "
                   f"{'SUCCESS' if r['success'] else 'FAIL   '}  {r['termination_reason']:<22s} {r['sim_time_s']:5.2f}s  goal {r['final_goal_status']} {r['final_goal_overrun_mm']:.1f}mm",
                   GREEN if r["success"] else RED) for r in rows]
        lines.append((f"Success rate: {successes}/{len(rows)} ({100 * successes / len(rows):.0f}%)", YELLOW))
        width, height = size
        summary = np.full((height, width, 3), 24, dtype=np.uint8)
        if split:
            _text(summary, label, (26, 38), .9)
            per_column = (len(rows) + 1) // 2
            for index, row in enumerate(rows):
                x = 24 + 394 * (index // per_column)
                y = 68 + (index % per_column) * min(37, 202 // per_column)
                outcome = "PASS" if row["success"] else "FAIL"
                _text(summary, f"Seed {row['seed']}: {outcome}  {row['sim_time_s']:.2f}s  "
                      f"goal {row['final_goal_status']} {row['final_goal_overrun_mm']:.1f}mm", (x, y), .52)
            _text(summary, f"Success {successes}/{len(rows)} ({100 * successes / len(rows):.0f}%)", (26, 294), .9)
        else:
            y = 70
            for line, color in lines:
                _text(summary, line, (40, y), 0.62, color)
                y += max(40, min(56, (height - 100) // len(lines)))
        for _ in range(5 * fps):
            writer.write(summary)
    finally:
        writer.release()
        env.close()

    summary_dict = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
                    "success_rate": sum(r["success"] for r in rows) / max(1, len(rows))}
    print_rows(summary_dict, rows)
    write_results(summary_dict, rows, output.parent)
    print(f"Video: {output}")


if __name__ == "__main__":
    main()
