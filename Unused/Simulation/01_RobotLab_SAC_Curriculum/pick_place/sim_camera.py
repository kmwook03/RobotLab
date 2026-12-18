"""Simulated top camera for the YOLO integration test: rendered frames and a matching board calibration.

실물에서는 탑 카메라 영상 -> yolo/cube_vision(YOLO Pose + homography + HSV yaw) -> /vision/cube/pose 이다.
YOLO 통합 시험(pick_place.yolo_integration)에서는 MuJoCo가 탑 카메라 영상을 그려 /top_cam으로 보내고,
실물과 같은 cube_vision 노드가 이를 처리한다. 이 모듈은 그 두 가지를 준비한다.

    TopCameraRenderer   top_view 카메라를 실물 출력 규격(기본 640x480, bgr8)으로 렌더링한다.
                        목표·시작 영역 표시(site group 2)는 시뮬레이션 전용이라 숨긴다.
                        appearance="lab"이면 노란 로봇을 실물처럼 흰색으로, 큐브를 실물 초록에 가깝게 칠한다.
                        YOLO는 실물 사진으로만 학습해서 노란 그리퍼가 큐브 옆에 오면 큐브를 놓친다.
                        색만 바꾸며(mat_rgba) 접촉·질량 등 물리에는 영향이 없다.
    sim_calibration     cube_vision의 보정 파일(top_camera_calibration.yaml)과 같은 형식의 dict.
                        실물 cube_calibrate.py는 큐브 중심을 아는 xy에 놓고 YOLO Box 중심을 대응점으로 쓴다.
                        여기서는 같은 배치에서 큐브 8꼭짓점을 카메라 모델로 투영한 Box 중심(완벽한 검출기의 출력)을 쓴다.

    python -m pick_place.sim_camera --calibration outputs/yolo_integration/sim_calibration.yaml
    python -m pick_place.sim_camera --snapshots outputs/yolo_integration/frames --seeds 0-9
"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
from typing import Iterable, Optional

import mujoco
import numpy as np

from .scene import Scene, object_id

# 실물 cube_pose.yaml의 calibration.points_m과 같은 8점 + 시작 범위·목표를 고르게 덮는 격자.
CALIBRATION_POINTS_M = tuple(
    [(0.270, -0.060), (0.330, -0.060), (0.330, 0.060), (0.270, 0.060),
     (0.300, 0.000), (0.390, 0.000), (0.415, -0.025), (0.415, 0.025)]
    + [(x, y) for x in (0.255, 0.285, 0.315, 0.345, 0.375, 0.405) for y in (-0.075, -0.025, 0.025, 0.075)]
)
SIM_SITE_GROUP = 2          # pick_scene.xml의 goal_region, spawn_region
APPEARANCES = ("lab", "sim")
SIM_ROBOT_RGBA = (1.0, 0.82, 0.12)          # robot.xml 출력 부품의 노란색
LAB_ROBOT_RGBA = (0.93, 0.93, 0.91, 1.0)    # 실물 SO-101 출력 부품 (흰색)
LAB_CUBE_RGBA = (0.08, 0.45, 0.20, 1.0)     # 실물 탑캠 사진의 초록 큐브


def apply_appearance(model: mujoco.MjModel, appearance: str) -> None:
    """Recolor visuals only (material rgba). 'sim' leaves the model unchanged."""
    if appearance not in APPEARANCES:
        raise ValueError(f"appearance must be one of {APPEARANCES}, got {appearance!r}")
    if appearance == "sim":
        return
    for i in range(model.nmat):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if np.allclose(model.mat_rgba[i, :3], SIM_ROBOT_RGBA, atol=0.01):
            model.mat_rgba[i] = LAB_ROBOT_RGBA
        elif name == "object_cube_material":
            model.mat_rgba[i] = LAB_CUBE_RGBA


class TopCameraRenderer:
    """Renders the scene camera as an OpenCV-style BGR uint8 image (H, W, 3)."""

    def __init__(self, scene: Scene, camera: str = "top_view", width: int = 640, height: int = 480,
                 appearance: str = "lab") -> None:
        self.scene = scene
        apply_appearance(scene.model, appearance)      # 이 scene의 모델 색을 바꾼다 (렌더링 전용)
        self.camera = camera
        self.width, self.height = int(width), int(height)
        self.camera_id = object_id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        # offscreen 버퍼가 작으면 Renderer가 거부한다. 모델 사본이 아니라 원본의 global 설정을 늘린다.
        visual = scene.model.vis.global_
        visual.offwidth = max(int(visual.offwidth), self.width)
        visual.offheight = max(int(visual.offheight), self.height)
        self._renderer = mujoco.Renderer(scene.model, height=self.height, width=self.width)
        self._option = mujoco.MjvOption()
        self._option.sitegroup[SIM_SITE_GROUP] = 0

    def render_bgr(self) -> np.ndarray:
        self._renderer.update_scene(self.scene.data, camera=self.camera, scene_option=self._option)
        rgb = self._renderer.render()
        return np.ascontiguousarray(rgb[:, :, ::-1])

    def close(self) -> None:
        self._renderer.close()


def project_world(scene: Scene, camera_id: int, points_world: np.ndarray, width: int, height: int) -> np.ndarray:
    """MuJoCo pinhole camera (looks along -z, +y up) -> image pixels (u right, v down), shape (N, 2)."""
    m, d = scene.model, scene.data
    position = np.asarray(d.cam_xpos[camera_id])
    rotation = np.asarray(d.cam_xmat[camera_id]).reshape(3, 3)       # columns = camera axes in world
    local = (np.asarray(points_world, dtype=np.float64).reshape(-1, 3) - position) @ rotation
    depth = -local[:, 2]
    if np.any(depth <= 1e-6):
        raise ValueError("point behind the camera")
    focal = 0.5 * height / math.tan(0.5 * math.radians(float(m.cam_fovy[camera_id])))
    u = 0.5 * width + focal * local[:, 0] / depth
    v = 0.5 * height - focal * local[:, 1] / depth
    return np.stack([u, v], axis=1)


def cube_box_center_px(scene: Scene, camera_id: int, width: int, height: int) -> np.ndarray:
    """Center of the image bounding box of the 8 cube corners (= YOLO box_center of a perfect detector)."""
    corners_world = np.asarray([scene.to_world(c) for c in scene.cube_corners()])
    pixels = project_world(scene, camera_id, corners_world, width, height)
    return 0.5 * (pixels.min(axis=0) + pixels.max(axis=0))


def sim_calibration(scene: Scene, camera: str = "top_view", width: int = 640, height: int = 480,
                    points_m: Iterable = CALIBRATION_POINTS_M) -> dict:
    """Board calibration (cube_vision BoardCalibration.save format) for the simulated top camera.

    큐브를 yaw 0으로 각 점에 놓고(실물 보정 절차와 같음) Box 중심 픽셀 -> base_link xy homography를 맞춘다.
    scene 상태(큐브 위치)를 바꾸므로 회차를 시작하기 전에 부른다.
    """
    import cv2

    camera_id = object_id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    saved = scene.data.qpos.copy(), scene.data.qvel.copy()
    board_xy = np.asarray(list(points_m), dtype=np.float64).reshape(-1, 2)
    pixels = []
    try:
        for xy in board_xy:
            scene.place_cube(xy, 0.0, lift=0.0)
            mujoco.mj_forward(scene.model, scene.data)
            pixels.append(cube_box_center_px(scene, camera_id, width, height))
    finally:
        scene.data.qpos[:], scene.data.qvel[:] = saved
        mujoco.mj_forward(scene.model, scene.data)
    pixels = np.asarray(pixels)
    if np.any(pixels < 0) or np.any(pixels[:, 0] >= width) or np.any(pixels[:, 1] >= height):
        raise ValueError("a calibration point is outside the image")
    homography, _ = cv2.findHomography(pixels, board_xy, method=0)
    if homography is None:
        raise ValueError("homography fit failed")
    mapped = np.hstack([pixels, np.ones((len(pixels), 1))]) @ homography.T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    rms = float(np.sqrt(np.mean(np.sum((mapped - board_xy) ** 2, axis=1))))
    return {
        "description": "SIMULATED top camera (MuJoCo top_view): YOLO box center pixel -> base_link xy (m). "
                       "Not for the real camera.",
        "created": datetime.now().isoformat(timespec="seconds"),
        "image_size": [width, height],
        "rms_error_m": rms,
        "homography": [[float(v) for v in row] for row in homography],
        "points": [{"pixel": [float(u), float(v)], "board_xy_m": [float(x), float(y)]}
                   for (u, v), (x, y) in zip(pixels, board_xy)],
    }


def write_calibration(path: Path, calibration: dict) -> Path:
    import yaml

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(calibration, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            seeds.extend(range(int(low), int(high) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, help="write the simulated board calibration YAML here")
    parser.add_argument("--snapshots", type=Path, help="write rendered top camera PNGs for --seeds here")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--appearance", choices=APPEARANCES, default="lab")
    args = parser.parse_args(argv)
    if args.calibration is None and args.snapshots is None:
        parser.error("give --calibration and/or --snapshots")

    from .env import PickPlaceEnv

    env = PickPlaceEnv(observation_mode="student")
    if args.calibration is not None:
        calibration = sim_calibration(env.scene, width=args.width, height=args.height)
        write_calibration(args.calibration, calibration)
        print(f"wrote {args.calibration} (rms {calibration['rms_error_m'] * 1000:.2f} mm, "
              f"{len(calibration['points'])} points)")
    if args.snapshots is not None:
        import cv2

        args.snapshots.mkdir(parents=True, exist_ok=True)
        renderer = TopCameraRenderer(env.scene, width=args.width, height=args.height, appearance=args.appearance)
        for seed in _parse_seeds(args.seeds):
            env.reset(seed=seed)
            path = args.snapshots / f"seed{seed:03d}.png"
            cv2.imwrite(str(path), renderer.render_bgr())
            x, y, yaw = env._start_pose
            print(f"{path}  cube=({x:.4f},{y:.4f}) yaw={math.degrees(yaw):+.1f}deg")
        renderer.close()


if __name__ == "__main__":
    main()
