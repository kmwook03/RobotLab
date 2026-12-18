"""Run the four-action Release policy with measured joints, servo load and YOLO poses."""


from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from . import ENVIRONMENT_VERSION
from .controller import ArmController, ControlConfig
from .direct_actor import PHASES
from .env import load_config
from .field_policy import FieldPolicy
from .placement import Placement, PickClearance
from .planar_calibration import PlanarCalibration
import os

ACTION_SIZE = 4
from .perception import CubeDetection, CubeEstimate, CubeTracker, PerceptionConfig
from .scene import GRIPPER, Scene, project_directory

READY_GRIPPER_TOLERANCE_RAD = 0.10   # 시작할 때 그리퍼가 이만큼 이상 열려 있어야 함 (open_rad 기준)
PARKED_CUBE_XY = (1.0, 1.0)          # 기구학 계산용 MuJoCo 장면의 큐브는 로봇에서 멀리 치워 둔다


@dataclass
class RuntimeStep:
    joint_targets: np.ndarray          # (6,) MuJoCo 관절 순서, rad
    action: np.ndarray                 # (4,) 정책 출력
    cube: CubeEstimate
    grasp_estimate: bool
    ik_rejected: bool
    status: str                        # running | success | outside_goal | timeout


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


class MeasuredController(ArmController):
    def gripper_load(self):
        return self.measured_gripper_load


class PolicyRuntime:
    def __init__(self, policy_path: str | Path, config_path: Optional[str | Path] = None,
                 runtime_config: Optional[RuntimeConfig] = None,
                 sag_comp_gain: float = 0.0, sag_comp_max_rad: float = 0.0, *,
                 hold_lift_x: bool = False, placement_guard: bool = False,
                 pick_clearance: bool = False) -> None:
        self.hold_lift_x = hold_lift_x
        self.placement_guard = placement_guard
        self.finish_outside_goal = False
        self.center_release = False
        self.pick_clearance = pick_clearance
        self.lift_x_m: Optional[float] = None
        self.phase = "idle"
        self.raw_dx_m = 0.0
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
        self.controller = MeasuredController(self.scene, control)
        self.goal_center = np.asarray(task["goal"]["center_xy"], dtype=np.float64)
        self.goal_half = float(task["goal"]["half_size_m"])
        self.cube_half = float(task["cube"]["half_size_m"])
        self.gripper_open = float(task["gripper"]["open_rad"])
        self.cfg = runtime_config or RuntimeConfig(time_limit_s=float(task["judge"]["time_limit_s"]))
        self._success = _SuccessMonitor(float(task["judge"]["hold_time_s"]))

        calibration = os.environ.get("ROBOTLAB_BOARD_CALIBRATION")
        self.field = FieldPolicy(policy_path, surface_z_m=task["surface_z_m"],
                                 planar_calibration=PlanarCalibration.load(calibration) if calibration else None)
        if self.field.model.action_space.shape != (4,) or self.field.model.environment_version != ENVIRONMENT_VERSION:
            raise ValueError("Expected a Release v1 four-action checkpoint")
        self.tracker = self.field.tracker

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
        self.field.reset(detection)
        self.placement = Placement()
        self.center_shift = np.zeros(2)
        self.pick = PickClearance()
        self.cube_estimate = self.tracker.estimate
        self.lift_x_m = None
        self.phase = "idle"
        self.raw_dx_m = 0.0
        self._previous_action[:] = 0.0
        self._targets = q.copy()
        self.scene.data.ctrl[self.scene.actuator_ids] = q
        self._start_time = float(now)
        self._success = _SuccessMonitor(self._success.hold_time_s)
        self._outside = _SuccessMonitor(self._success.hold_time_s)
        self._status = "running"

    # ------------------------------------------------------------- loop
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
        action = self.field.infer(time_s=now, detection=detection, joint_rad=q, grasp_point_m=c.grasp_point(),
                                  opening=c.gripper_opening(), held=c.grasp_estimate(), previous_action=self._previous_action)
        self.cube_estimate = self.tracker.estimate

        if self._status == "running":
            self.placement.reason = self._placement_reason(q)
            if self._success.update(now, self.placement.reason == "inside"):
                self._status = "success"
            elif now - self._start_time >= self.cfg.time_limit_s - 1.0e-9:
                self._status = "timeout"
            elif self.finish_outside_goal and self._outside.update(
                now, self.placement_guard and self.placement.stage == "verify"
                and self.placement.reason == "outside_goal"
            ):
                self._status = "outside_goal"
        if self._status != "running":                       # 끝나면 행동하지 않고 마지막 목표 유지
            return RuntimeStep(self._targets.copy(), np.zeros(ACTION_SIZE), self.cube_estimate,
                               c.grasp_estimate(), False, self._status)

        if not np.isfinite(action).all():
            raise ValueError("Non-finite Release action")
        # The selected expert and its memory can change on every reset.
        memory = self.field.actor.frames.memory
        mode = memory.mode if memory is not None else -1
        self.phase = PHASES[mode] if 0 <= mode < len(PHASES) else "unknown"
        x_step = float(c.cfg.action_scale_m[0])
        self.raw_dx_m = float(action[0]) * x_step
        if self.hold_lift_x and self.phase == "lift" and c.grasp_estimate() and action[3] > 0 and x_step > 0:
            # Use measured FK. Zero delta alone lets tracking drift accumulate.
            current_x = float(c.grasp_point()[0])
            if self.lift_x_m is None:
                self.lift_x_m = current_x
            action = action.copy()
            action[0] = np.clip((self.lift_x_m - current_x) / x_step, -1.0, 1.0)
        else:
            self.lift_x_m = None
        stage = None
        if self.pick_clearance and self.placement.stage is None:
            action = self.pick.command(now, action, self.phase, c.grasp_point(),
                                       c.grasp_estimate(), self.goal_center,
                                       np.asarray(c.cfg.action_scale_m))
        if self.pick.realigning:
            self.placement.filtered = None
        elif self.placement_guard:
            action = self.placement.command(
                now, action, self.phase, c.grasp_point(), c.grasp_estimate(),
                q[GRIPPER] >= self.gripper_open - .05 and not c.close_command,
                self.goal_center, np.asarray(c.cfg.action_scale_m))
            stage = self.placement.stage
            if stage:
                self.phase = stage
        self.center_shift[:] = 0.
        if (self.center_release and not self.pick.realigning and self.pick.stage == "landing" and stage is None
                and self.phase == "lower" and action[3] > 0 and c.grasp_estimate()
                and c.grasp_point()[2] >= .025 and self.cube_estimate.age <= .25):
            scale = np.asarray(c.cfg.action_scale_m)[:2]
            xy = action[:2] * scale
            residual = self.goal_center - self.cube_estimate.xyz[:2] - xy
            if np.linalg.norm(residual) > .008:
                self.center_shift = np.clip(.10 * residual, -.0008, .0008)
                action = action.copy()
                action[:2] = np.clip((xy + self.center_shift) / scale, -1., 1.)
        tilt_mode = "full"
        if self.pick.stage == "transport":
            tilt_mode = "damped"
        elif self.pick.stage == "landing" or stage in ("rise", "clear_view"):
            tilt_mode = "off"
        info = c.apply(action, self.cube_estimate.yaw,
                       hold_arm=self.pick.stage == "closing" or stage in ("opening", "verify"),
                       lock_roll=stage is not None, tilt_mode=tilt_mode)
        s = self.scene
        self._targets = s.data.ctrl[s.actuator_ids].astype(np.float64).copy()
        self._previous_action = action.copy()
        return RuntimeStep(self._targets.copy(), action, self.cube_estimate,
                           c.grasp_estimate(), bool(info.ik_rejected), self._status)

    # ------------------------------------------------------------- perceived success
    def _placement_reason(self, q: np.ndarray) -> str:
        """카메라로 본 큐브 밑면이 목표 안 + 그리퍼 완전 열림 + 파지 아님 + 최근 검출."""
        e, c = self.cube_estimate, self.controller
        if self.placement_guard and self.placement.stage != "verify":
            return self.placement.stage or ("transport" if self.placement.lifted else "awaiting_lift")
        if e.held:
            return "held"
        if c.close_command or q[GRIPPER] < self.gripper_open - 0.05:
            return "not_open"
        if e.age > self.cfg.max_detection_age_for_success_s:
            return "stale_camera"
        cos, sin = np.cos(e.yaw), np.sin(e.yaw)
        rotation = np.array([[cos, -sin], [sin, cos]])
        corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * self.cube_half @ rotation.T + e.xyz[:2]
        return "inside" if np.all(np.abs(corners - self.goal_center) <= self.goal_half) else "outside_goal"
