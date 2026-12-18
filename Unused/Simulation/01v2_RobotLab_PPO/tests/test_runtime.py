"""PolicyRuntime (실물 실행)이 시뮬레이션 환경과 같은 관측·관절 목표를 내는지 확인.

환경을 '실물 로봇'처럼 써서 관절각·그리퍼 부하·카메라 검출만 runtime에 넘기고, runtime이 낸 행동으로 환경을 진행한다.
"""

import numpy as np
import pytest

from pick_place.env import PickPlaceEnv
from pick_place.perception import CubeDetection
from pick_place.runtime import PolicyRuntime


class _RandomPolicy:
    """큐브 쪽으로 움직이며 잡음을 섞는 시험용 행동 (집기 근처의 접촉·부하까지 지나가게)."""

    def __init__(self):
        self.rng, self.count = np.random.default_rng(0), 0

    def predict(self, observation, deterministic=True):
        self.count += 1
        relative = observation[-36:][22:25] * 0.10                   # cube_minus_grasp_point
        action = np.zeros(5)
        action[:3] = np.clip(relative / 0.008, -1, 1) + self.rng.normal(0, 0.2, 3)
        action[3] = self.rng.normal(0, 0.5)
        action[4] = 1.0 if self.count > 40 else -1.0
        return np.clip(action, -1, 1).astype(np.float32), None


class _RecordingDetector:
    def __init__(self, detector):
        self.detector, self.last = detector, None

    def detect(self, now):
        self.last = self.detector.detect(now)
        return self.last

    def __getattr__(self, name):
        return getattr(self.detector, name)


@pytest.mark.parametrize("seed, dynamics", [(0, {}), (3, {"sag_rad_per_nm": 0.14}),
                                            (4, {"sag_rad_per_nm": 0.1, "command_delay_steps": 2})])
def test_runtime_matches_the_simulation_step_for_step(seed, dynamics):
    env = PickPlaceEnv()
    env.set_fixed_dynamics(**dynamics)
    runtime = PolicyRuntime(None, policy=_RandomPolicy())
    env_obs, _ = env.reset(seed=seed)
    env.detector = _RecordingDetector(env.detector)
    first = env.cube_estimate()
    runtime.reset(0.0, env.scene.joint_positions(), CubeDetection(time=0.0, xy=first.xyz[:2], yaw=first.yaw))
    detection = None
    for _ in range(120):
        out = runtime.step(float(env.scene.data.time), env.scene.joint_positions(), env.controller.gripper_load(), detection)
        np.testing.assert_allclose(out.observation, env_obs, atol=1e-5)
        env_obs, _, terminated, truncated, _ = env.step(out.action)
        np.testing.assert_allclose(out.joint_targets, env.controller.commanded_joints(), atol=1e-9)
        detection = env.detector.last
        if terminated or truncated:
            break


def test_runtime_refuses_a_closed_gripper():
    env = PickPlaceEnv()
    runtime = PolicyRuntime(None, policy=_RandomPolicy())
    env.reset(seed=0)
    q = env.scene.joint_positions()
    q[5] = -0.1
    with pytest.raises(RuntimeError, match="gripper must start open"):
        runtime.reset(0.0, q, CubeDetection(time=0.0, xy=np.array([0.3, 0.0]), yaw=0.0))


def test_perceived_success_holds_the_last_target():
    env = PickPlaceEnv()
    runtime = PolicyRuntime(None, policy=_RandomPolicy())
    env.reset(seed=0)
    q, goal = env.scene.joint_positions(), runtime.goal_center
    runtime.reset(0.0, q, CubeDetection(time=0.0, xy=goal.copy(), yaw=0.0))
    status, t = "running", 0.0
    while status == "running" and t < 5.0:
        t += 0.05
        runtime.policy.count = 0                                     # 그리퍼를 계속 연다
        status = runtime.step(t, q, 0.0, CubeDetection(time=t - 0.05, xy=goal.copy(), yaw=0.0)).status
    assert status == "success" and t == pytest.approx(2.0, abs=0.06)
    held = runtime.step(t + 0.05, q, 0.0, None)
    assert held.status == "success" and not held.action.any()


def _run_success_check(seen, close_after=None, duration=6.0):
    """큐브를 목표 중심에 두고 열린 그리퍼로 정지한 채 runtime을 돌린다.

    seen(t) -> None(검출 없음, 카메라 가림) 또는 검출 xy. close_after 이후에는 정책이 그리퍼를 닫는다.
    성공한 시각(없으면 None)을 돌려준다.
    """
    env = PickPlaceEnv()
    runtime = PolicyRuntime(None, policy=_RandomPolicy())
    env.reset(seed=0)
    q, goal = env.scene.joint_positions(), runtime.goal_center
    runtime.reset(0.0, q, CubeDetection(time=0.0, xy=goal.copy(), yaw=0.0))
    for k in range(1, int(round(duration / 0.05)) + 1):
        t = 0.05 * k
        closing = close_after is not None and t > close_after
        runtime.policy.count = 100 if closing else 0                 # 41번째 행동부터 닫기
        xy = seen(t)
        detection = None if xy is None else CubeDetection(time=t - 0.05, xy=np.asarray(xy, float), yaw=0.0)
        if runtime.step(t, q, 0.0, detection).status == "success":
            return t
    return None


def _every(period, xy):
    """period 초마다 한 번만 검출이 오고 나머지 step은 가림."""
    return lambda t: xy if abs(t / period - round(t / period)) < 1e-6 else None


def test_perceived_success_survives_camera_occlusion_after_release():
    # 실물 2026-12-18: 놓은 뒤 팔이 위에 머물러 검출이 1~1.9 s 간격으로만 들어왔다. 예전 판정(검출 0.5 s 이내)은 끝내 성공하지 못했다.
    goal = PolicyRuntime(None, policy=_RandomPolicy()).goal_center
    t = _run_success_check(_every(1.5, goal))
    assert t == pytest.approx(3.5, abs=0.06)                          # 1.5 s 첫 목표 안 검출부터 2 s 유지


def test_perceived_success_needs_a_detection_in_the_goal_after_release():
    # 시작 추정이 목표 안이어도, 놓은 뒤 카메라로 목표 안을 본 적이 없으면 성공하지 않는다.
    assert _run_success_check(lambda t: None) is None


def test_perceived_success_restarts_after_a_long_occlusion():
    goal = PolicyRuntime(None, policy=_RandomPolicy()).goal_center
    # 0.05 s에 한 번 보고 3 s 동안 가림 -> 2 s를 넘는 가림에서 유지가 끊긴다. 3.05 s부터 다시 보면 5.05 s에 성공.
    t = _run_success_check(lambda t: goal if t < 0.06 or t > 3.0 else None)
    assert t == pytest.approx(5.05, abs=0.06)


def test_perceived_success_restarts_when_the_cube_is_seen_outside_the_goal():
    goal = PolicyRuntime(None, policy=_RandomPolicy()).goal_center
    outside = goal + np.array([0.0, 0.03])
    # 1.0 s에 목표 밖 검출 한 번 -> 그 뒤 목표 안 검출(1.05 s)부터 다시 2 s.
    t = _run_success_check(lambda t: outside if abs(t - 1.0) < 1e-6 else goal)
    assert t == pytest.approx(3.05, abs=0.06)


def test_perceived_success_restarts_when_the_gripper_closes():
    goal = PolicyRuntime(None, policy=_RandomPolicy()).goal_center
    # 1 s부터 정책이 그리퍼를 닫는다 (실물에서 놓은 뒤 다시 닫던 동작) -> 가림 중이어도 성공하지 않는다.
    assert _run_success_check(_every(0.5, goal), close_after=1.0) is None
