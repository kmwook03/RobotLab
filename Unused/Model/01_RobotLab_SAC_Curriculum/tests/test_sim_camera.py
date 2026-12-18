"""Simulated top camera for the YOLO integration test (pick_place.sim_camera).

- 카메라 모델로 투영한 큐브 Box 중심이 렌더링된 영상의 큐브 위치와 맞는다.
- 보정(homography)이 Box 중심 픽셀을 실제 큐브 xy로 1 mm 안에서 되돌린다 (cube_vision과 같은 형식).
- appearance="lab"은 색만 바꾸고 물리 결과는 같다.
렌더링(EGL/OSMesa 등)이 안 되는 환경에서는 렌더링 테스트를 건너뛴다.
"""

import math

import cv2
import mujoco
import numpy as np
import pytest

from pick_place.env import PickPlaceEnv
from pick_place.sim_camera import (APPEARANCES, TopCameraRenderer, apply_appearance, cube_box_center_px,
                                   sim_calibration)


def _to_board(calibration, pixels):
    h = np.asarray(calibration["homography"])
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    mapped = np.hstack([pixels, np.ones((len(pixels), 1))]) @ h.T
    return mapped[:, :2] / mapped[:, 2:3]


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv(observation_mode="student")


def test_calibration_format_and_accuracy(env):
    calibration = sim_calibration(env.scene)
    assert calibration["image_size"] == [640, 480]
    assert np.asarray(calibration["homography"]).shape == (3, 3)
    assert calibration["rms_error_m"] < 0.001
    camera = env.scene.model.camera("top_view").id
    for seed in range(5):
        env.reset(seed=seed)
        pixel = cube_box_center_px(env.scene, camera, 640, 480)
        xy = _to_board(calibration, pixel)[0]
        assert np.linalg.norm(xy - env.scene.cube_position()[:2]) < 0.001


def test_calibration_restores_scene_state(env):
    env.reset(seed=3)
    before = env.scene.data.qpos.copy()
    sim_calibration(env.scene)
    np.testing.assert_array_equal(env.scene.data.qpos, before)


def test_appearance_changes_colors_only():
    lab, sim = PickPlaceEnv(observation_mode="student"), PickPlaceEnv(observation_mode="student")
    apply_appearance(lab.scene.model, "lab")
    apply_appearance(sim.scene.model, "sim")
    assert not np.allclose(lab.scene.model.mat_rgba, sim.scene.model.mat_rgba)
    with pytest.raises(ValueError):
        apply_appearance(sim.scene.model, "unknown")
    for env in (lab, sim):
        env.reset(seed=1)
    action = np.array([0.5, -0.2, -1.0, 0.3, 1.0])
    for _ in range(40):
        lab.step(action)
        sim.step(action)
    np.testing.assert_array_equal(lab.scene.data.qpos, sim.scene.data.qpos)


@pytest.mark.parametrize("appearance", APPEARANCES)
def test_rendered_cube_matches_projection(appearance):
    env = PickPlaceEnv(observation_mode="student")
    try:
        renderer = TopCameraRenderer(env.scene, appearance=appearance)
    except Exception as error:                       # noqa: BLE001  (no offscreen GL here)
        pytest.skip(f"offscreen rendering unavailable: {error}")
    camera = env.scene.model.camera("top_view").id
    try:
        for seed in (1, 5, 9):                       # cube away from the gripper at the start pose
            env.reset(seed=seed)
            image = renderer.render_bgr()
            assert image.shape == (480, 640, 3) and image.dtype == np.uint8
            u, v = cube_box_center_px(env.scene, camera, 640, 480)
            # 투영한 Box 중심 주변에서 cube_vision 기본 HSV 범위(초록)로 큐브를 찾는다.
            x0, y0 = int(u) - 20, int(v) - 20
            hsv = cv2.cvtColor(image[y0:y0 + 40, x0:x0 + 40], cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([35, 60, 40], np.uint8), np.array([85, 255, 255], np.uint8))
            ys, xs = np.nonzero(mask)
            assert len(xs) > 100, "cube not green enough for cube_vision segmentation"
            assert math.hypot(xs.mean() + x0 - u, ys.mean() + y0 - v) < 3.0
    finally:
        renderer.close()
