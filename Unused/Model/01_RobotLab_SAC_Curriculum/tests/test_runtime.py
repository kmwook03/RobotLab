"""PolicyRuntime (실물 실행 핵심)이 시뮬레이션 환경과 같은 관측·관절 목표를 내는지 확인.

환경을 '실물 로봇'처럼 써서 관절각·그리퍼 부하·카메라 검출만 runtime에 넘기고, runtime이 낸 행동으로
환경을 진행한다. 매 step 학생 관측과 관절 목표가 환경 내부 계산과 같아야 한다.
"""

import numpy as np
import pytest
from stable_baselines3 import SAC

from pick_place import ENVIRONMENT_VERSION
from pick_place.env import PickPlaceEnv
from pick_place.perception import CubeDetection
from pick_place.runtime import PolicyRuntime


def _student_policy(env):
    model = SAC("MlpPolicy", env, seed=0, device="cpu")
    model.observation_mode = "student"
    model.student_history = env.student_history
    model.environment_version = ENVIRONMENT_VERSION
    return model


class _RecordingDetector:
    """env.detector.detect 결과를 그대로 기록 (실물에서는 /vision/cube/pose 메시지)."""

    def __init__(self, detector):
        self.detector, self.last = detector, None

    def detect(self, now):
        self.last = self.detector.detect(now)
        return self.last

    def __getattr__(self, name):
        return getattr(self.detector, name)


def run_in_lockstep(seed: int, steps: int = 120, history: int = 1):
    env = PickPlaceEnv(observation_mode="student", student_history=history)
    policy = _student_policy(env)
    runtime = PolicyRuntime(None, policy=policy)
    env_obs, _ = env.reset(seed=seed)
    recorder = _RecordingDetector(env.detector)
    env.detector = recorder
    first = env.cube_estimate()
    runtime.reset(0.0, env.scene.joint_positions(), CubeDetection(time=0.0, xy=first.xyz[:2], yaw=first.yaw))
    detection = None
    for _ in range(steps):
        now = float(env.scene.data.time)
        out = runtime.step(now, env.scene.joint_positions(), env.controller.gripper_load(), detection)
        np.testing.assert_allclose(out.observation, env_obs, atol=1e-5)
        env_obs, _, terminated, truncated, info = env.step(out.action)
        np.testing.assert_allclose(out.joint_targets, env.scene.data.ctrl[env.scene.actuator_ids], atol=1e-9)
        detection = recorder.last
        if terminated or truncated:
            break
    return runtime


@pytest.mark.parametrize("seed, history", [(0, 1), (3, 1), (0, 4)])
def test_runtime_matches_the_simulation_step_for_step(seed, history):
    run_in_lockstep(seed, history=history)


def test_runtime_refuses_teacher_policy_and_closed_gripper():
    env = PickPlaceEnv(observation_mode="teacher")
    teacher = SAC("MlpPolicy", env, seed=0, device="cpu")
    teacher.observation_mode = "teacher"
    with pytest.raises(ValueError, match="student"):
        PolicyRuntime(None, policy=teacher)
    student_env = PickPlaceEnv(observation_mode="student")
    runtime = PolicyRuntime(None, policy=_student_policy(student_env))
    q = student_env.reset(seed=0)[1] and student_env.scene.joint_positions()
    q[5] = -0.1                                            # 그리퍼 닫힘
    with pytest.raises(RuntimeError, match="gripper must start open"):
        runtime.reset(0.0, q, CubeDetection(time=0.0, xy=np.array([0.3, 0.0]), yaw=0.0))


def test_perceived_success_holds_the_last_target():
    env = PickPlaceEnv(observation_mode="student")
    runtime = PolicyRuntime(None, policy=_student_policy(env))
    env.reset(seed=0)
    q = env.scene.joint_positions()
    goal = runtime.goal_center
    runtime.reset(0.0, q, CubeDetection(time=0.0, xy=goal.copy(), yaw=0.0))
    status, t = "running", 0.0
    while status == "running" and t < 5.0:
        t += 0.05
        detection = CubeDetection(time=t - 0.05, xy=goal.copy(), yaw=0.0)
        out = runtime.step(t, q, 0.0, detection)               # 관절은 그대로 (그리퍼 열림, 큐브는 목표 안)
        status = out.status
    assert status == "success" and t == pytest.approx(2.0, abs=0.06)
    held = runtime.step(t + 0.05, q, 0.0, None)
    assert held.status == "success" and not held.action.any()
