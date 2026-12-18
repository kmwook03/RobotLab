"""Perception contract: the policy's cube estimate uses only what real sensors provide."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from pick_place.env import PickPlaceEnv, load_config
from pick_place.perception import CubeDetection, CubeTracker
from pick_place.scripted import ScriptedPickPlace

SURFACE_Z, HALF = -0.005, 0.0125


def detection(t, x, y, yaw=0.0):
    return CubeDetection(time=t, xy=np.array([x, y]), yaw=yaw)


# ------------------------------------------------------------------ tracker (no MuJoCo)
def test_resting_cube_sits_on_the_surface():
    tracker = CubeTracker(SURFACE_Z, HALF)
    estimate = tracker.reset(detection(0.0, 0.30, 0.01, 0.2))
    assert estimate.xyz == pytest.approx([0.30, 0.01, SURFACE_Z + HALF])
    assert estimate.yaw == pytest.approx(0.2)


def test_occluded_cube_keeps_last_estimate_and_ages():
    tracker = CubeTracker(SURFACE_Z, HALF)
    tracker.reset(detection(0.0, 0.30, 0.0))
    estimate = tracker.update(0.5, None, held=False, grasp_point=np.array([0.3, 0.0, 0.05]))
    assert estimate.xyz[:2] == pytest.approx([0.30, 0.0])
    assert not estimate.visible and estimate.age == pytest.approx(0.5)


def test_held_cube_follows_the_hand_and_ignores_camera():
    tracker = CubeTracker(SURFACE_Z, HALF)
    tracker.reset(detection(0.0, 0.30, 0.0))
    grasp = np.array([0.305, 0.002, 0.012])
    tracker.update(0.1, None, held=True, grasp_point=grasp)          # offset captured here
    moved = grasp + np.array([0.05, 0.0, 0.03])
    estimate = tracker.update(0.2, detection(0.15, 0.10, 0.10), held=True, grasp_point=moved)
    assert estimate.held
    assert estimate.xyz == pytest.approx([0.35, 0.0, SURFACE_Z + HALF + 0.03])


def test_released_cube_drops_onto_surface_until_next_detection():
    tracker = CubeTracker(SURFACE_Z, HALF)
    tracker.reset(detection(0.0, 0.30, 0.0))
    grasp = np.array([0.30, 0.0, 0.01])
    tracker.update(0.1, None, held=True, grasp_point=grasp)
    tracker.update(0.2, None, held=True, grasp_point=grasp + [0.09, 0.0, 0.04])
    released = tracker.update(0.3, None, held=False, grasp_point=grasp + [0.09, 0.0, 0.04])
    assert released.xyz == pytest.approx([0.39, 0.0, SURFACE_Z + HALF])
    seen = tracker.update(0.4, detection(0.35, 0.392, 0.004), held=False, grasp_point=grasp)
    assert seen.xyz[:2] == pytest.approx([0.392, 0.004]) and seen.age == pytest.approx(0.05)


# ------------------------------------------------------------------ environment
@pytest.fixture(scope="module")
def env():
    environment = PickPlaceEnv()
    yield environment
    environment.close()


def test_camera_sees_the_cube_at_reset(env):
    for seed in range(5):
        env.reset(seed=seed)
        assert env.detector.visible_points() == 5


def test_estimate_error_stays_small_at_rest(env):
    _, info = env.reset(seed=1)
    for _ in range(20):
        _, _, _, _, info = env.step(np.zeros(5))
    assert info["cube_estimate_error_m"] < 0.01       # 노이즈 2 mm + 보정 오차 1.5 mm 수준


def test_empty_gripper_is_not_a_grasp(env):
    env.reset(seed=0)
    for _ in range(30):
        _, _, _, _, info = env.step(np.array([0.0, 0.0, 0.5, 0.0, 1.0]))   # 공중에서 닫기
        assert not info["grasp_estimate"]


def test_grasp_estimate_while_carrying(env):
    observation, _ = env.reset(seed=9)
    policy = ScriptedPickPlace(env)
    carrying = []
    for _ in range(200):
        observation, _, terminated, truncated, info = env.step(policy(observation))
        if policy.phase == "carry":
            carrying.append(info["grasp_estimate"] == info["judge"]["grasped"])
        if terminated or truncated:
            break
    assert carrying and all(carrying)


def test_ideal_mode_reports_the_true_state(tmp_path: Path):
    config = load_config()
    config["task"]["perception"]["mode"] = "ideal"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    ideal = PickPlaceEnv(config_path=path)
    ideal.reset(seed=2)
    _, _, _, _, info = ideal.step(np.zeros(5))
    assert info["cube_estimate_error_m"] == pytest.approx(0.0, abs=1e-12)
    ideal.close()
