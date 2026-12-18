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
    seen = 0
    for seed in range(20):
        env.reset(seed=seed)
        seen += env.detector.is_visible()
    assert seen >= 19                    # 공식 시작 자세에서는 보인다 (실물 사실). 기준값에서 약 99%


# ------------------------------------------------------------------ occlusion (2026-12-18 실물 bag에 맞춤)
# 실물 bag에서 꺼낸 시뮬레이션 관절각(rad)과 그 순간 YOLO가 본 큐브 위치
REAL_DEADLOCK = ([0.1307, 0.0697, 0.6107, 0.3535, 2.7952, 0.5906], (0.297, -0.041), 0.48)   # 그리퍼가 큐브를 덮고 멈춤
REAL_APPROACH = ([0.1675, -0.6589, 1.2259, 0.309, 0.3638, 0.5906], (0.272, -0.058), 0.48)   # 접근 시작, 실물은 검출


def _pose(env, case):
    import mujoco
    q, xy, yaw = case
    s = env.scene
    s.data.qpos[s.qpos_addr] = q
    s.place_cube(np.array(xy), yaw)
    mujoco.mj_forward(s.model, s.data)


def test_gripper_over_the_cube_hides_it_like_the_real_camera(env):
    env.reset(seed=0)
    _pose(env, REAL_DEADLOCK)
    assert not env.detector.is_visible() and env.detector._gripper_near_cube()
    _pose(env, REAL_APPROACH)
    assert env.detector.is_visible() and not env.detector._gripper_near_cube()


def test_early_exit_matches_the_full_count(env):
    det, rng = env.detector, np.random.default_rng(3)
    nominal = det.cfg.min_visible_fraction
    try:
        for seed in range(6):
            env.reset(seed=seed)
            for _ in range(5):
                env.step(rng.uniform(-1, 1, 5))
                for threshold in (0.5, 0.8, 0.96, 1.0):
                    det.cfg.min_visible_fraction = threshold
                    assert det.is_visible() == (det.visible_fraction() >= threshold - 1e-9)
    finally:
        det.cfg.min_visible_fraction = nominal


def test_near_gripper_dropout_only_near_the_cube(env):
    det = env.detector
    nominal = det.cfg.near_gripper_dropout
    try:
        env.reset(seed=0)                                                  # reset이 기준값을 되돌리므로 그 뒤에 바꾼다
        det.cfg.near_gripper_dropout = 1.0
        _pose(env, REAL_APPROACH)
        hits = sum(det._capture(0.0) is not None for _ in range(200))   # 멀면 근접 실패 없음 (기본 놓침 5%만)
        assert hits > 170
        det.cfg.min_visible_fraction, saved = 0.0, det.cfg.min_visible_fraction
        _pose(env, REAL_DEADLOCK)                                          # 기하 가림을 끄고 근접 실패만 본다
        assert all(det._capture(0.0) is None for _ in range(50))
        det.cfg.min_visible_fraction = saved
    finally:
        det.cfg.near_gripper_dropout = nominal


def test_occlusion_is_randomized_per_episode_and_restored_for_evaluation():
    config = load_config()
    r, p = config["task"]["randomization"], config["task"]["perception"]
    env = PickPlaceEnv(randomize=True)
    env.randomization_scale = 1.0
    cameras, fractions, near = [], [], []
    for seed in range(8):
        env.reset(seed=seed)
        c = env.perception_config
        cameras.append(c.camera_position_m.copy()); fractions.append(c.min_visible_fraction); near.append(c.near_gripper_dropout)
    cameras = np.array(cameras)
    box = np.array(r["camera_position_m"])
    assert np.all(cameras >= box[:, 0] - 1e-9) and np.all(cameras <= box[:, 1] + 1e-9)
    assert np.ptp(cameras, axis=0).min() > 0.0
    assert min(fractions) >= r["min_visible_fraction"][0] - 1e-9 and max(fractions) <= r["min_visible_fraction"][1] + 1e-9
    assert min(near) >= r["near_gripper_dropout"][0] - 1e-9 and max(near) <= r["near_gripper_dropout"][1] + 1e-9
    env.randomize = False                                                   # 평가: 기준값으로 돌아간다
    env.reset(seed=0)
    c = env.perception_config
    assert c.camera_position_m == pytest.approx(p["camera_position_m"])
    assert c.min_visible_fraction == pytest.approx(p["min_visible_fraction"])
    assert c.near_gripper_dropout == pytest.approx(p["near_gripper_dropout"])
    env.close()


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
