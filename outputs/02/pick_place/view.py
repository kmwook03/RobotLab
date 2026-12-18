"""Live viewer that works on WSLg (화면 확인용, 녹화·평가에는 영향 없음).

    python -m pick_place.view --scripted --seeds 0-9
    python -m pick_place.view --run shaped_s13 --model best --seeds 0-2
    python -m pick_place.view --scripted --camera top_view --speed 0.5

mujoco.viewer(GLFW 창 + 하드웨어 OpenGL)는 WSLg에서 화면이 검게 나오는 경우가 있다.
여기서는 MuJoCo가 소프트웨어 OpenGL로 화면 밖(offscreen)에서 렌더링하고,
그 이미지를 OpenCV(Qt) 창에 띄우므로 OpenGL 창을 쓰지 않는다.

키:  space 일시정지/재개 | . 한 step (일시정지 중) | n 다음 seed | r 현재 seed 다시
     c 카메라 전환 (demo_view <-> top_view) | +/- 재생 속도 | q, ESC 종료
"""

from __future__ import annotations

import os

# mujoco·OpenGL을 불러오기 전에 설정해야 적용된다.
os.environ.setdefault("MUJOCO_GL", "glfw")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import argparse
import time

import cv2
import numpy as np

from .env import PickPlaceEnv
from .evaluate import add_policy_arguments, load_policy, seeds_from_args
from .judge import Stage

WINDOW = "pick_place viewer"
CAMERAS = ("demo_view", "top_view")
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREEN, RED, YELLOW = (255, 255, 255), (60, 220, 90), (60, 60, 230), (40, 200, 255)


def _text(image, text, origin, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(image, text, origin, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, FONT, scale, color, thickness, cv2.LINE_AA)


class Viewer:
    def __init__(self, env: PickPlaceEnv, camera: str, speed: float) -> None:
        self.env = env
        self.camera = camera
        self.speed = speed
        self.paused = False

    def frame(self, seed: int, info: dict, phase: str | None) -> np.ndarray:
        image = cv2.cvtColor(self.env.render_view(self.camera), cv2.COLOR_RGB2BGR)
        judge = info.get("judge", {})
        _text(image, f"Seed {seed}   sim {info.get('sim_time', 0.0):5.2f} / 30.00 s", (12, 26), 0.7)
        _text(image, f"stage: {Stage(info.get('stage', 0)).name}", (12, 54), 0.6, YELLOW)
        if phase:
            _text(image, f"phase: {phase}", (12, 80), 0.6, YELLOW)
        estimate = info.get("cube_estimate")
        if estimate:
            seen = "held" if estimate["held"] else ("seen" if estimate["age"] < 0.25 else "NOT SEEN")
            _text(image, f"camera: {seen}  age {estimate['age']:.2f}s  "
                         f"est err {1000 * info.get('cube_estimate_error_m', 0.0):.1f} mm", (12, 106), 0.55)
        if judge.get("hold_time", 0.0) > 0:
            _text(image, f"hold {judge['hold_time']:.2f} / 2.00 s", (12, 132), 0.6, YELLOW)
        if info.get("termination_reason"):
            color = GREEN if info.get("is_success") else RED
            _text(image, f"RESULT: {info['termination_reason'].upper()}", (12, image.shape[0] - 16), 0.9, color, 2)
        status = f"{self.camera}  x{self.speed:g}" + ("  [PAUSED]" if self.paused else "")
        _text(image, status, (image.shape[1] - 12 - 10 * len(status), image.shape[0] - 16), 0.5)
        return image

    def show(self, image: np.ndarray, wait_ms: int) -> str | None:
        """Show a frame; returns a command from the keyboard or window."""
        cv2.imshow(WINDOW, image)
        key = cv2.waitKey(max(1, wait_ms)) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if key in (ord("q"), 27):
            return "quit"
        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("c"):
            self.camera = CAMERAS[(CAMERAS.index(self.camera) + 1) % len(CAMERAS)]
        elif key in (ord("+"), ord("=")):
            self.speed = min(8.0, self.speed * 2.0)
        elif key in (ord("-"), ord("_")):
            self.speed = max(0.125, self.speed / 2.0)
        elif key == ord("n"):
            return "next"
        elif key == ord("r"):
            return "restart"
        elif key == ord("."):
            return "step"
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_arguments(parser)
    parser.add_argument("--camera", default="demo_view", choices=CAMERAS)
    parser.add_argument("--speed", type=float, default=1.0, help="재생 배속 (1.0 = 실시간)")
    parser.add_argument("--size", default="800x600", help="창 크기 WxH")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))

    env = PickPlaceEnv(render_mode="rgb_array", render_camera=args.camera, render_size=(width, height))
    policy, _, on_reset = load_policy(args, env)
    viewer = Viewer(env, args.camera, args.speed)
    seeds = seeds_from_args(args.seeds)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def phase() -> str | None:
        return getattr(policy, "phase", None)      # scripted 정책이면 현재 단계 표시

    index = 0
    try:
        while index < len(seeds):
            seed = seeds[index]
            observation, info = env.reset(seed=seed)
            if on_reset:
                on_reset()
            command, done = None, False
            while command not in ("quit", "next", "restart"):
                started = time.monotonic()
                step_once = command == "step"
                if not done and (not viewer.paused or step_once):
                    observation, _, terminated, truncated, info = env.step(policy(observation))
                    done = terminated or truncated
                    if done:
                        print(f"seed {seed:3d}: {'SUCCESS' if info['is_success'] else 'fail'} "
                              f"{info['termination_reason']} stage={Stage(info['stage']).name} "
                              f"t={info['sim_time']:.2f}s")
                        done_at = time.monotonic()
                image = viewer.frame(seed, info, phase())
                spent_ms = int(1000 * (time.monotonic() - started))
                wait_ms = int(1000 * env.control_dt / viewer.speed) - spent_ms
                command = viewer.show(image, wait_ms)
                # 결과를 1.5초 보여준 뒤 다음 seed로 (일시정지 중이면 대기)
                if done and command is None and not viewer.paused and time.monotonic() - done_at > 1.5:
                    command = "next"
            if command == "quit":
                break
            if command == "next":
                index += 1
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
