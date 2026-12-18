"""Policy runtime for the real arm: measurements in, joint targets out (no ROS here).

ros_node.py가 20 Hz로 이 클래스를 부른다. 시뮬레이션 환경(env.py)과 같은 코드를 그대로 쓴다.

    ArmController  행동 -> grasp point 목표 -> IK -> 관절 목표 (MuJoCo 모델은 기구학 계산기로만 사용)
    CubeTracker    카메라 검출 + 파지 추정 + grasp point -> 정책이 보는 큐브 추정
    ObservationBuilder.build_student  학생 관측 29차원 (정책의 student_history만큼 최근 관측을 이어 붙임)

한 제어 주기(step)의 순서는 env.step과 같다.
    1. 측정한 관절각을 MuJoCo data.qpos에 넣고 기구학 갱신 (env.step의 '물리 계산 직후' 상태에 해당)
    2. 그리퍼 부하로 파지 추정 갱신        (env: controller.update_grasp_estimate)
    3. 새 카메라 검출로 큐브 추정 갱신      (env: _update_cube_estimate)
    4. 학생 관측 -> 정책 -> 행동            (env: _observation, 다음 step의 policy 호출)
    5. 행동 -> IK -> 관절 목표              (env: controller.apply)

실물에는 판정(judge)이 없으므로 '인식상 성공'(카메라로 본 큐브가 목표 안, 그리퍼 완전 열림, 파지 아님이
유지 시간 동안 이어짐)과 시간 제한으로 회차를 끝낸다. 시뮬레이션 학습은 성공 순간 회차가 끝나므로
그 뒤의 정책 행동은 학습되지 않았다. 그래서 끝나면 마지막 관절 목표를 유지한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from . import ENVIRONMENT_VERSION
from .controller import ArmController, ControlConfig
from .env import load_config
from .observation import ACTION_SIZE, ObservationBuilder, StudentHistory
from .perception import CubeDetection, CubeEstimate, CubeTracker, PerceptionConfig
from .scene import GRIPPER, Scene, project_directory

READY_GRIPPER_TOLERANCE_RAD = 0.10   # 시작할 때 그리퍼가 이만큼 이상 열려 있어야 함 (open_rad 기준)
PARKED_CUBE_XY = (1.0, 1.0)          # 기구학 계산용 MuJoCo 장면의 큐브는 로봇에서 멀리 치워 둔다


@dataclass
class RuntimeStep:
    joint_targets: np.ndarray          # (6,) MuJoCo 관절 순서, rad
    action: np.ndarray                 # (5,) 정책 출력
    observation: np.ndarray            # 학생 관측
    cube: CubeEstimate
    grasp_estimate: bool
    ik_rejected: bool
    status: str                        # running | success | timeout


@dataclass
class _SuccessMonitor:
    hold_time_s: float
    started: Optional[float] = None
    elapsed: float = 0.0

    def update(self, now: float, ok: bool) -> bool:
        if not ok:
            self.started, self.elapsed = None, 0.0
            return False
        if self.started is None:
            self.started = now
        self.elapsed = now - self.started
        return self.elapsed >= self.hold_time_s - 1.0e-9


@dataclass
class RuntimeConfig:
    time_limit_s: float = 30.0
    max_detection_age_for_success_s: float = 0.5
    extra: dict = field(default_factory=dict)


class PolicyRuntime:
    def __init__(self, policy_path: str | Path, config_path: Optional[str | Path] = None,
                 policy=None, runtime_config: Optional[RuntimeConfig] = None,
                 sag_comp_gain: float = 0.0, sag_comp_max_rad: float = 0.0) -> None:
        """policy: 이미 불러온 SAC 모델 (테스트용). 없으면 policy_path에서 불러온다."""
        self.full_config = load_config(config_path)
        task = self.full_config["task"]
        self.task = task
        self.scene = Scene(project_directory() / "models" / task["model_file"], surface_z=task["surface_z_m"])
        self.scene.place_cube(np.asarray(PARKED_CUBE_XY), 0.0)
        control = ControlConfig.from_config(task)
        if sag_comp_gain or sag_comp_max_rad:               # 실물 처짐 보정 (ControlConfig 설명 참고)
            if not (0.0 <= sag_comp_gain <= 1.0) or not (0.0 <= sag_comp_max_rad <= 0.2):
                raise ValueError("sag_comp_gain must be in [0, 1] and sag_comp_max_rad in [0, 0.2]")
            control.sag_comp_gain, control.sag_comp_max_rad = float(sag_comp_gain), float(sag_comp_max_rad)
        self.controller = ArmController(self.scene, control)
        perception = PerceptionConfig.from_config(task)
        self.tracker = CubeTracker(task["surface_z_m"], float(self.scene.cube_half[2]))
        self.observations = ObservationBuilder(self.scene.joint_range, task["workspace"], task["goal"]["center_xy"],
                                               age_scale_s=perception.age_scale_s)
        self.goal_center = np.asarray(task["goal"]["center_xy"], dtype=np.float64)
        self.goal_half = float(task["goal"]["half_size_m"])
        self.cube_half = float(task["cube"]["half_size_m"])
        self.gripper_open = float(task["gripper"]["open_rad"])
        self.cfg = runtime_config or RuntimeConfig(time_limit_s=float(task["judge"]["time_limit_s"]))
        self._success = _SuccessMonitor(float(task["judge"]["hold_time_s"]))

        if policy is None:
            from stable_baselines3 import SAC
            policy = SAC.load(str(policy_path), device="cpu")
        mode = getattr(policy, "observation_mode", "student")
        if mode != "student":
            raise ValueError(f"실물에는 학생(student) 정책만 올릴 수 있다. 이 정책의 관측은 {mode!r}")
        version = getattr(policy, "environment_version", ENVIRONMENT_VERSION)
        if version != ENVIRONMENT_VERSION:
            raise ValueError(f"policy was trained on {version}, runtime is {ENVIRONMENT_VERSION}")
        self.policy = policy
        self.history = StudentHistory(int(getattr(policy, "student_history", 1)))
        self._history_fresh = True

        self._previous_action = np.zeros(ACTION_SIZE)
        self._targets = np.zeros(6)
        self._start_time = 0.0
        self._status = "idle"
        self.cube_estimate: CubeEstimate = self.tracker.estimate

    # ------------------------------------------------------------- state
    @property
    def status(self) -> str:
        return self._status

    def _set_joints(self, q: np.ndarray) -> None:
        s = self.scene
        s.data.qpos[s.qpos_addr] = q
        s.data.qvel[s.dof_addr] = 0.0
        mujoco.mj_kinematics(s.model, s.data)

    def check_ready(self, q: np.ndarray) -> Optional[str]:
        """시작 전 점검. 문제가 있으면 이유를, 없으면 None을 돌려준다."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            return "joint state must be 6 finite values"
        if q[GRIPPER] < self.gripper_open - READY_GRIPPER_TOLERANCE_RAD:
            return (f"gripper must start open (q={q[GRIPPER]:.3f} rad, need >= "
                    f"{self.gripper_open - READY_GRIPPER_TOLERANCE_RAD:.3f})")
        low, high = self.scene.joint_range[:, 0], self.scene.joint_range[:, 1]
        if np.any(q < low - 1e-3) or np.any(q > high + 1e-3):
            return "joint state outside the model joint range"
        return None

    def reset(self, now: float, q: np.ndarray, detection: CubeDetection) -> None:
        """회차 시작. 빈 그리퍼가 열린 상태, 큐브 검출이 하나 있어야 한다 (env.reset과 같은 가정)."""
        problem = self.check_ready(q)
        if problem:
            raise RuntimeError(problem)
        q = np.asarray(q, dtype=np.float64)
        self._set_joints(q)
        self.controller.measured_gripper_load = 0.0
        self.controller.reset(q)
        self.cube_estimate = self.tracker.reset(detection)
        self._previous_action[:] = 0.0
        self._history_fresh = True          # 첫 step의 관측으로 이력을 채운다 (env.reset과 같음)
        self._targets = q.copy()
        self._start_time = float(now)
        self._success = _SuccessMonitor(self._success.hold_time_s)
        self._status = "running"

    # ------------------------------------------------------------- loop
    def observation(self, q: np.ndarray) -> np.ndarray:
        """현재 학생 관측 1개 (이력 없음)."""
        c = self.controller
        e = self.cube_estimate
        return self.observations.build_student(
            joint_qpos=q, grasp_point=c.grasp_point(), jaw_heading=c.jaw_heading(),
            gripper_opening=c.gripper_opening(), cube_xyz=e.xyz, cube_yaw=e.yaw, cube_estimate_age=e.age,
            grasp_estimate=c.grasp_estimate(), previous_action=self._previous_action,
        )

    def step(self, now: float, q: np.ndarray, gripper_load: float,
             detection: Optional[CubeDetection]) -> RuntimeStep:
        """One 20 Hz control cycle. now·detection.time은 같은 시계(초)여야 한다."""
        if self._status == "idle":
            raise RuntimeError("runtime is idle; call reset() first")
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,) or not np.all(np.isfinite(q)) or not np.isfinite(gripper_load):
            raise ValueError("invalid joint state or gripper load")
        c = self.controller
        self._set_joints(q)
        c.measured_gripper_load = float(gripper_load)
        c.update_grasp_estimate()
        self.cube_estimate = self.tracker.update(now, detection, c.grasp_estimate(), c.grasp_point())
        single = self.observation(q)
        observation = self.history.reset(single) if self._history_fresh else self.history.push(single)
        self._history_fresh = False

        if self._status == "running":
            if self._success.update(now, self._perceived_placed(q)):
                self._status = "success"
            elif now - self._start_time >= self.cfg.time_limit_s - 1.0e-9:
                self._status = "timeout"
        if self._status != "running":                       # 끝나면 행동하지 않고 마지막 목표 유지
            return RuntimeStep(self._targets.copy(), np.zeros(ACTION_SIZE), observation, self.cube_estimate,
                               c.grasp_estimate(), False, self._status)

        action, _ = self.policy.predict(observation, deterministic=True)
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_SIZE), -1.0, 1.0)
        info = c.apply(action)
        s = self.scene
        self._targets = s.data.ctrl[s.actuator_ids].astype(np.float64).copy()
        self._previous_action = action.copy()
        return RuntimeStep(self._targets.copy(), action, observation, self.cube_estimate,
                           c.grasp_estimate(), bool(info.ik_rejected), self._status)

    # ------------------------------------------------------------- perceived success
    def _perceived_placed(self, q: np.ndarray) -> bool:
        """카메라로 본 큐브 밑면이 목표 안 + 그리퍼 완전 열림 + 파지 아님 + 최근 검출."""
        e, c = self.cube_estimate, self.controller
        if e.held or c.close_command or e.age > self.cfg.max_detection_age_for_success_s:
            return False
        if q[GRIPPER] < self.gripper_open - 0.05:
            return False
        cos, sin = np.cos(e.yaw), np.sin(e.yaw)
        rotation = np.array([[cos, -sin], [sin, cos]])
        corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * self.cube_half @ rotation.T + e.xyz[:2]
        return bool(np.all(np.abs(corners - self.goal_center) <= self.goal_half))
