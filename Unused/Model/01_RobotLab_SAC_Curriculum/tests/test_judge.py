"""Unit tests for the success/failure state machine (MuJoCo 없이 실행)."""

import numpy as np
import pytest

from pick_place.env import load_config
from pick_place.judge import JudgeConfig, JudgeSnapshot, PickPlaceJudge, Reason, Stage

HALF = 0.0125
DT = 0.05


@pytest.fixture
def judge() -> PickPlaceJudge:
    return PickPlaceJudge(JudgeConfig.from_config(load_config()["task"]))


def rotation_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def snapshot(judge, t, xy, *, bottom=0.0, yaw=0.0, pinched=False, contact=None, open_=False, speed=0.0):
    rotation = rotation_z(yaw)
    center = np.array([xy[0], xy[1], judge.cfg.surface_z + HALF + bottom])
    signs = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], dtype=float)
    corners = center + (signs * HALF) @ rotation.T
    return JudgeSnapshot(
        time=t, cube_corners=corners, cube_rotation=rotation, cube_speed=speed,
        cube_pinched=pinched, robot_cube_contact=pinched if contact is None else contact,
        gripper_fully_open=open_,
    )


def run_pick_and_place(judge, place_xy=(0.39, 0.0), place_yaw=0.0, hold_s=2.5):
    """잡기 -> 들기 -> 운반 -> 놓기 -> 유지 시퀀스. 마지막 결과를 반환."""
    t = 0.0
    for _ in range(5):                                  # 시작 위치에서 잡음
        judge.update(snapshot(judge, t, (0.30, 0.0), pinched=True)); t += DT
    for _ in range(5):                                  # 들어 올림
        judge.update(snapshot(judge, t, (0.30, 0.0), bottom=0.03, pinched=True)); t += DT
    for _ in range(5):                                  # 목표 위로 운반
        judge.update(snapshot(judge, t, place_xy, bottom=0.03, pinched=True)); t += DT
    for _ in range(3):                                  # 내려놓고 아직 잡고 있음
        judge.update(snapshot(judge, t, place_xy, yaw=place_yaw, pinched=True)); t += DT
    result = None
    for _ in range(int(hold_s / DT) + 1):               # 해제 후 유지
        result = judge.update(snapshot(judge, t, place_xy, yaw=place_yaw, open_=True)); t += DT
        if result.success:
            break
    return result, t


def test_full_sequence_succeeds_after_two_seconds(judge):
    result, _ = run_pick_and_place(judge)
    assert result.success and result.reason == Reason.SUCCESS
    assert result.stage == Stage.SUCCESS
    assert result.hold_time >= 2.0 - 1e-9


def test_hold_shorter_than_two_seconds_is_not_success(judge):
    result, _ = run_pick_and_place(judge, hold_s=1.9)
    assert not result.success
    assert result.stage == Stage.RELEASED_IN_GOAL


def test_push_only_is_not_success(judge):
    """잡지 않고 밀어서 목표에 넣은 경우."""
    result = None
    for k in range(80):
        result = judge.update(snapshot(judge, k * DT, (0.39, 0.0), contact=False, open_=True))
    assert not result.success and result.stage == Stage.START


def test_holding_cube_in_goal_is_not_success(judge):
    """그리퍼로 잡은 채 위치만 맞춘 경우."""
    t = 0.0
    for _ in range(5):
        judge.update(snapshot(judge, t, (0.30, 0.0), bottom=0.03, pinched=True)); t += DT
    result = None
    for _ in range(80):
        result = judge.update(snapshot(judge, t, (0.39, 0.0), pinched=True)); t += DT
    assert not result.success and not result.released


def test_rotated_cube_corner_outside_goal(judge):
    """중심은 목표 안이지만 45° 회전으로 모서리가 밖으로 나간 경우 (밑면 전체 기준)."""
    result, _ = run_pick_and_place(judge, place_xy=(0.39 + 0.010, 0.0), place_yaw=np.pi / 4)
    assert not result.success and not result.in_goal


def test_axis_aligned_cube_at_edge_is_inside(judge):
    result, _ = run_pick_and_place(judge, place_xy=(0.39 + 0.012, 0.0))
    assert result.success


def test_timeout_at_thirty_seconds(judge):
    result = None
    t = 0.0
    while t < 30.0 + DT:
        result = judge.update(snapshot(judge, t, (0.30, 0.0)))
        if result.timeout:
            break
        t += DT
    assert result.timeout and result.reason == Reason.TIMEOUT
    assert t == pytest.approx(30.0, abs=DT)


def test_cube_out_of_workspace_fails(judge):
    result = judge.update(snapshot(judge, 0.0, (0.60, 0.0)))
    assert result.failure and result.reason == Reason.CUBE_OUT_OF_WORKSPACE


def test_moving_cube_does_not_count_as_resting(judge):
    result, _ = run_pick_and_place(judge, hold_s=0.0)
    judge.reset()
    t = 0.0
    for _ in range(5):
        judge.update(snapshot(judge, t, (0.30, 0.0), bottom=0.03, pinched=True)); t += DT
    for _ in range(5):
        judge.update(snapshot(judge, t, (0.39, 0.0), bottom=0.03, pinched=True)); t += DT
    for _ in range(60):
        result = judge.update(snapshot(judge, t, (0.39, 0.0), open_=True, speed=0.05)); t += DT
    assert not result.resting and not result.success


def test_goal_exit_and_timeout_are_independent(judge):
    start = judge.update(snapshot(judge, 0, (.30, 0)))
    assert not start.in_goal and start.first_goal_exit_s is None
    inside = judge.update(snapshot(judge, 1, (.390, 0)))
    assert inside.in_goal and inside.goal_overrun_mm == 0
    edge = judge.update(snapshot(judge, 2, (.405, 0)))
    assert not edge.in_goal and edge.goal_overrun_mm == pytest.approx(2.5)
    assert edge.first_goal_exit_s == 2
    final = judge.update(snapshot(judge, 30, (.390, 0)))
    assert final.reason == Reason.TIMEOUT and final.in_goal
    assert final.first_goal_exit_s == 2
    judge.reset()
    outside = judge.update(snapshot(judge, 30, (.55, 0)))
    assert outside.reason == Reason.CUBE_OUT_OF_WORKSPACE
    assert outside.first_goal_exit_s is None


# ------------------------------------------------------------- 끌기·낮은 운반 (2026-12-10)
def carry_path(judge, bottom, *, start=(0.30, 0.0), goal=(0.39, 0.0), steps=20, t=0.0):
    """시작점에서 쥔 뒤 높이 bottom으로 목표까지 직선 운반. 마지막 결과와 시각을 반환."""
    result = judge.update(snapshot(judge, t, start, pinched=True)); t += DT
    for k in range(1, steps + 1):
        xy = np.asarray(start) + (np.asarray(goal) - np.asarray(start)) * k / steps
        result = judge.update(snapshot(judge, t, xy, bottom=bottom, pinched=True)); t += DT
        if result.failure:
            break
    return result, t


def test_dragging_cube_to_goal_fails(judge):
    result, _ = carry_path(judge, bottom=0.0)
    assert result.failure and result.reason == Reason.CUBE_DRAGGED
    assert not result.carried and result.low_travel_mm > 1000 * judge.cfg.max_low_travel


def test_carrying_just_above_lift_height_fails(judge):
    result, _ = carry_path(judge, bottom=0.008)            # 들어 올림(5 mm)은 넘지만 운반 높이(15 mm) 미만
    assert result.lifted and result.failure and result.reason == Reason.CUBE_DRAGGED


def test_pushing_cube_without_grasp_counts_as_dragging(judge):
    t = 0.0
    for k in range(20):
        result = judge.update(snapshot(judge, t, (0.30 + 0.005 * k, 0.0), contact=True)); t += DT
    assert result.reason == Reason.CUBE_DRAGGED


def test_small_nudge_during_grasp_is_allowed(judge):
    t = 0.0
    for k in range(5):                                     # 닫는 동안 10 mm 밀림
        judge.update(snapshot(judge, t, (0.30 + 0.002 * k, 0.0), contact=True)); t += DT
    result, _ = carry_path(judge, bottom=0.02, start=(0.308, 0.0), t=t)
    assert not result.failure and result.carried and result.low_travel_mm < 1000 * judge.cfg.max_low_travel


def test_carried_needs_carry_height_over_goal(judge):
    t = 0.0
    judge.update(snapshot(judge, t, (0.30, 0.0), pinched=True)); t += DT
    judge.update(snapshot(judge, t, (0.30, 0.0), bottom=0.03, pinched=True)); t += DT
    judge.update(snapshot(judge, t, (0.39, 0.03), bottom=0.03, pinched=True)); t += DT  # 목표 옆까지 높이 운반
    low = judge.update(snapshot(judge, t, (0.39, 0.02), bottom=0.010, pinched=True)); t += DT  # 목표 위, 10 mm
    assert low.lifted and not low.carried and not low.failure
    high = judge.update(snapshot(judge, t, (0.39, 0.02), bottom=0.016, pinched=True))
    assert high.carried


def test_travel_after_carried_is_not_counted(judge):
    result, t = carry_path(judge, bottom=0.02)
    assert result.carried
    for k in range(20):                                    # 목표 안에서 내려놓으며 미끄러짐
        result = judge.update(snapshot(judge, t, (0.39 + 0.001 * (k % 3), 0.0), pinched=True)); t += DT
    assert not result.failure


def test_reward_carry_height_matches_judge(judge):
    from pick_place.reward import POTENTIAL
    assert POTENTIAL["carry_height_m"] == judge.cfg.carry_height
