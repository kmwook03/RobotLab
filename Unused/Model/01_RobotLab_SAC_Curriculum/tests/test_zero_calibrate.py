"""영점 터치 보정: 알려진 영점 오차로 만든 가짜 터치에서 영점을 되찾는지 (ROS 없음)."""

import numpy as np
import pytest

from pick_place.zero_calibrate import Touch, ZeroCalibrator, write_offsets

READY = np.array([-0.0031, -0.7548, 1.1268, 0.5076, 0.0, 0.6])
TRUE_OFFSETS = np.array([0.04, -0.05, 0.06, -0.04, 0.03, -0.27])     # 실물 영점 (q_sim = sign·q_real + offset)
SIGNS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
CORNERS = [(0, 0), (1, 0), (2, 0), (0, 1), (1, -1), (2, 1), (-1, -1), (1, 2)]


@pytest.fixture(scope="module")
def calibrator():
    return ZeroCalibrator()


def touch_pose(cal: ZeroCalibrator, corner, roll=0.0) -> np.ndarray:
    """jaw 끝이 꼭짓점에 닿고 접근축이 수직에 가까운 q_sim (사람이 손으로 대는 자세 흉내)."""
    q = READY.copy()
    q[4] = roll
    target = cal.corner_point(corner)
    for _ in range(500):
        def res(qq):
            tip = cal.tip(qq)
            axis = cal.controller.approach_axis()
            return np.concatenate([tip - target, 0.003 * (axis - [0, 0, -1])])
        r = res(q)
        J = np.zeros((6, 4))
        for j in range(4):
            d = np.zeros(6)
            d[j] = 1e-6
            J[:, j] = (res(q + d) - res(q - d)) / 2e-6
        step = np.linalg.solve(J.T @ J + 1e-4 * np.eye(4), -J.T @ r)       # 감쇠 최소제곱
        step = np.clip(step, -0.1, 0.1)
        low, high = cal.scene.joint_range[:4, 0], cal.scene.joint_range[:4, 1]
        q[:4] = np.clip(q[:4] + step, low, high)
        if np.abs(step).max() < 1e-10:
            break
    assert np.linalg.norm(cal.tip(q) - target) < 5e-4       # 수직 조건과 절충한 만큼 (0.2 mm 이하)
    return q


def test_tip_is_ahead_of_grasp_point(calibrator):
    tip = calibrator.tip(READY)
    calibrator.set_joints(READY)
    grasp = calibrator.controller.grasp_point()
    assert 0.005 < np.linalg.norm(tip - grasp) < 0.05
    assert tip[2] < grasp[2]                  # 준비 자세에서 jaw 끝이 grasp point보다 아래


def test_recovers_offsets_from_corner_touches(calibrator):
    rng = np.random.default_rng(0)
    touches = []
    for corner in CORNERS:
        q_sim = touch_pose(calibrator, corner, roll=rng.uniform(-0.3, 0.3))
        q_real = (q_sim - TRUE_OFFSETS) / SIGNS
        q_real[:4] += rng.normal(0.0, 0.002, 4)          # 손 떨림·서보 분해능 (약 0.1°)
        touches.append(Touch(q_real))
    start = TRUE_OFFSETS.copy()
    start[:4] = 0.0                                       # 영점을 모르는 상태에서 시작 (오차 2–3.5°)
    solution = calibrator.solve(touches, SIGNS, start)
    assert solution.corners == CORNERS
    np.testing.assert_allclose(np.degrees(solution.offsets[:4]), np.degrees(TRUE_OFFSETS[:4]), atol=0.6)
    assert solution.rms_m < 0.002
    np.testing.assert_allclose(solution.offsets[4:], start[4:])          # 풀지 않는 관절은 그대로


def test_wrong_lift_sign_gives_large_residual(calibrator):
    touches = [Touch((touch_pose(calibrator, c) - TRUE_OFFSETS) / SIGNS) for c in CORNERS[:6]]
    signs = SIGNS.copy()
    signs[1] = -1.0
    offsets = TRUE_OFFSETS.copy()
    offsets[1] = 0.0
    assert calibrator.solve(touches, signs, offsets).rms_m > 0.004


def test_wrong_pan_sign_shows_mirrored_corners(calibrator):
    """pan 부호가 틀리면 좌우가 뒤집힌 해도 똑같이 맞는다. 터미널에 표시되는 꼭짓점(왼쪽↔오른쪽)으로 드러난다."""
    touches = [Touch((touch_pose(calibrator, c) - TRUE_OFFSETS) / SIGNS) for c in CORNERS[:6]]
    signs = SIGNS.copy()
    signs[0] = -1.0
    solution = calibrator.solve(touches, signs, TRUE_OFFSETS * [0, 1, 1, 1, 1, 1])
    assert solution.corners == [(f, -l) for f, l in CORNERS[:6]]


def test_roll_offset_aligns_jaw_with_grid(calibrator):
    q_sim = touch_pose(calibrator, (1, 0), roll=0.0)
    q_sim[4] -= calibrator.jaw_heading(q_sim) - np.round(calibrator.jaw_heading(q_sim) / (np.pi / 2)) * np.pi / 2
    # jaw_heading이 wrist_roll에 정확히 비례하지 않으므로 몇 번 반복해 칸 선과 나란한 자세를 만든다
    for _ in range(5):
        h = calibrator.jaw_heading(q_sim)
        q_sim[4] -= h - np.round(h / (np.pi / 2)) * np.pi / 2
    q_real = (q_sim - TRUE_OFFSETS) / SIGNS
    offsets = TRUE_OFFSETS.copy()
    offsets[4] = 0.0
    assert abs(calibrator.roll_offset(q_real, SIGNS, offsets) - TRUE_OFFSETS[4]) < np.radians(0.3)


def test_write_offsets_keeps_comments(tmp_path):
    path = tmp_path / "robot_params.yaml"
    path.write_text("/**:\n  ros__parameters:\n    # 주석\n    joint_offsets: [0.0, 0.0, 0.0, 0.0, 0.0, -0.27]\n"
                    "    gripper_load_scale: -0.01\n", encoding="utf-8")
    write_offsets(path, np.array([0.01, -0.02, 0.03, 0.0, 0.0, -0.27]))
    text = path.read_text(encoding="utf-8")
    assert "# 주석" in text and "joint_offsets: [0.0100, -0.0200, 0.0300, 0.0000, 0.0000, -0.2700]" in text
    assert (tmp_path / "robot_params.yaml.bak").exists()


def test_touch_error_for_verify_mode(calibrator):
    q_sim = touch_pose(calibrator, (2, -1))
    corner, error = calibrator.touch_error(q_sim)
    assert corner == (2, -1) and np.linalg.norm(error) < 5e-4
    q_sim[1] += np.radians(1.0)                          # 영점이 1° 틀어지면 jaw 끝이 수 mm 벗어난다
    assert np.linalg.norm(calibrator.touch_error(q_sim)[1]) > 0.003


def test_gripper_offset_from_cube_contact(calibrator):
    # 2026-12-09 실물: 25 mm 큐브에 +0.219 rad에서 닿음 -> 손으로 정했던 −0.27과 같은 값
    assert calibrator.gripper_offset(0.219, 1.0) == pytest.approx(-0.269)
    # 부호가 반대인 그리퍼도 접촉이 sim closed_rad + 0.05가 된다
    offset = calibrator.gripper_offset(-0.219, -1.0)
    assert -1.0 * -0.219 + offset == pytest.approx(calibrator.gripper_closed + 0.05)
    with pytest.raises(ValueError):                       # 큐브 없이 활짝 연 채로 누름
        calibrator.gripper_offset(1.2, 1.0)
