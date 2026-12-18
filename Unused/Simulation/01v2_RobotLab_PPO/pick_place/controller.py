"""Action -> grasp-point target -> IK -> joint/gripper commands.

이 모듈은 MuJoCo 모델을 '기구학 계산기'로만 사용하므로 실물 로봇에서도
같은 코드로 관절 목표를 계산할 수 있다 (관절 읽기값을 data.qpos에 넣고 apply 호출).

Action (5D, [-1, 1]) — 정책이 EE 목표 자세와 그리퍼를 모두 결정한다:
    [0:3]  grasp point XYZ 이동 요청 (base_link, action_scale_m 배)
    [3]    손목 yaw(wrist_roll) 이동 요청 (roll_action_scale_rad 배)
    [4]    > 0 이면 그리퍼 닫기, <= 0 이면 열기

EE 자세 중 정책이 다루지 않는 성분은 고정 제약이다 (행동을 대신 정하는 규칙이 아님).
    wrist_flex : IK의 2순위 목표(null-space)로 접근축 기울기를 target_tilt_deg에 맞춤
                 (목표 X 0.39에 도달하려면 최소 약 30° 기울기가 필요 — README 근거)

aligned_roll()은 정책이 쓰지 않는다. 커리큘럼 시작 상태(이미 집은 자세)를 만들 때와
환경 검증용 scripted 정책에서만 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .scene import ELBOW, GRIPPER, LIFT, PAN, WRIST_FLEX, WRIST_ROLL, Scene

IK_JOINTS = (PAN, LIFT, ELBOW, WRIST_FLEX)
QUARTER_TURN = 0.5 * np.pi
ROLL_LIMIT_MARGIN_RAD = 0.03    # 드라이버 관절 한계에 닿지 않게 남기는 여유
ROLL_SAMPLES = 1200             # wrist_roll 정렬 해 탐색 격자 (~0.27°)
ROLL_DISTANCE_PENALTY = 0.02    # 수평도 대비 현재 각도와의 거리 가중치 (1/rad)
IK_CONVERGED_RAD = 1.0e-5       # solve_ik 조기 종료: 관절 갱신량이 이보다 작으면 수렴
IK_POSITION_TOL_M = 2.0e-4      # solve_ik 조기 종료: 위치 오차와
IK_AXIS_TOL = 4.0e-3            #   접근축 오차(외적 크기, 약 0.2°)가 모두 이보다 작으면 충분


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.cross for 3-vectors without its axis-handling overhead (solve_ik inner loop)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def wrap_quarter(angle: float) -> float:
    """Wrap to [-pi/4, pi/4): a cube looks the same every 90 degrees."""
    return float((angle + 0.25 * np.pi) % QUARTER_TURN - 0.25 * np.pi)


@dataclass
class ControlConfig:
    action_scale_m: np.ndarray
    workspace_low: np.ndarray
    workspace_high: np.ndarray
    grasp_center_offset: np.ndarray
    target_tilt_deg: float
    orientation_weight: float
    ik_iterations: int
    ik_damping: float
    max_joint_delta_rad: float
    max_accepted_ik_error_m: float
    gripper_open_rad: float
    gripper_closed_rad: float
    gripper_max_delta_rad: float
    gripper_deadband: float
    grasp_detect_force: float
    grasp_confirm_steps: int
    grasp_release_force: float
    roll_action_scale_rad: float = 0.15
    roll_leash_rad: float = 0.30
    # 관절별 목표 변화 속도 상한 (rad/s, 관절 6개 순서). 실물 드라이버의 속도 제한과 같게 두면 드라이버가 목표를
    # 따로 늦추지 않으므로 시뮬레이션과 실물의 움직임이 같아진다. None이면 제한 없음 (asym_s13_v1까지).
    max_joint_speed_rad_s: np.ndarray | None = None
    frame_skip: int = 25
    # 처짐 보정. 01v2는 학습·평가·실물 모두 같은 값으로 켠다 (2026-12-12 실물 시험에서 확인한 방식).
    # 실물 서보는 중력·데드밴드 때문에 목표에 몇 도 못 미친 채 멈춘다. 정책은 측정 위치 + 몇 mm를
    # 목표로 주므로 이 오차보다 작은 이동은 일어나지 않는다. 관절(pan·lift·elbow·wrist_flex)마다
    # (직전 IK 목표 - 측정값)을 sag_comp_gain 비율로 적분해 명령에 더한다.
    # 적분값은 ±sag_comp_max_rad로 자른다 (바닥·큐브에 막혔을 때 미는 힘의 상한).
    sag_comp_gain: float = 0.0
    sag_comp_max_rad: float = 0.0

    @classmethod
    def from_config(cls, task: dict) -> "ControlConfig":
        control, gripper, workspace = task["control"], task["gripper"], task["workspace"]
        return cls(
            action_scale_m=np.asarray(control["action_scale_m"], dtype=np.float64),
            workspace_low=np.asarray([workspace[a][0] for a in ("eef_x", "eef_y", "eef_z")]),
            workspace_high=np.asarray([workspace[a][1] for a in ("eef_x", "eef_y", "eef_z")]),
            grasp_center_offset=np.asarray(control["grasp_center_offset_local_m"], dtype=np.float64),
            target_tilt_deg=float(control["target_tilt_deg"]),
            orientation_weight=float(control["orientation_weight"]),
            ik_iterations=int(control["ik_iterations"]),
            ik_damping=float(control["ik_damping"]),
            max_joint_delta_rad=float(control["max_joint_delta_rad"]),
            max_accepted_ik_error_m=float(control["max_accepted_ik_error_m"]),
            gripper_open_rad=float(gripper["open_rad"]),
            gripper_closed_rad=float(gripper["closed_rad"]),
            gripper_max_delta_rad=float(gripper["max_delta_rad"]),
            gripper_deadband=float(gripper["action_deadband"]),
            grasp_detect_force=float(gripper["grasp_detect_force"]),
            grasp_confirm_steps=int(gripper["grasp_confirm_steps"]),
            grasp_release_force=float(gripper["grasp_release_force"]),
            roll_action_scale_rad=float(control["roll_action_scale_rad"]),
            roll_leash_rad=float(control["roll_leash_rad"]),
            max_joint_speed_rad_s=(None if control.get("max_joint_speed_rad_s") is None
                                   else np.asarray(control["max_joint_speed_rad_s"], dtype=np.float64)),
            frame_skip=int(control["frame_skip"]),
            sag_comp_gain=float(control.get("sag_comp_gain", 0.0)),
            sag_comp_max_rad=float(control.get("sag_comp_max_rad", 0.0)),
        )


@dataclass
class ControlInfo:
    target_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ik_error: float = 0.0
    ik_rejected: bool = False
    gripper_close_command: bool = False
    joint_bias: np.ndarray = field(default_factory=lambda: np.zeros(4))   # 처짐 보정값 (IK 관절 순서, rad)


class ArmController:
    def __init__(self, scene: Scene, config: ControlConfig) -> None:
        self.scene = scene
        self.cfg = config
        self._ik = mujoco.MjData(scene.model)
        # 측정한 관절각으로 계산한 로봇 상태. 정책 관측·IK는 이것만 쓴다. 시뮬레이션에서 영점 오차를 무작위화하면
        # 실제 상태(scene.data)와 달라진다 (실물에서 관절 영점이 틀린 것과 같은 상황). measure()로 갱신한다.
        self.kin = mujoco.MjData(scene.model)
        self._ik_qpos = scene.qpos_addr[list(IK_JOINTS)]
        self._ik_dofs = scene.dof_addr[list(IK_JOINTS)]
        self._ik_range = scene.joint_range[list(IK_JOINTS)]
        self._roll_range = scene.joint_range[WRIST_ROLL]
        self._eef_body = int(scene.model.site_bodyid[scene.eef_site])
        self._approach_local, self._closing_local = self._gripper_axes()
        self.gripper_ctrl = 0.0
        self.roll_target = 0.0
        self.close_command = False
        self._grasp_steps = 0
        self._grasped = False
        self._closing_sign = float(np.sign(config.gripper_closed_rad - config.gripper_open_rad))
        # 실물 실행(runtime.py)에서 서보 present load를 넣는다. None이면 시뮬레이션 actuator 힘을 쓴다.
        self.measured_gripper_load: float | None = None
        # 한 제어 주기에 관절 목표가 바뀔 수 있는 최대량 (rad). 제한이 없으면 inf.
        period = float(scene.model.opt.timestep) * config.frame_skip
        speed = config.max_joint_speed_rad_s
        if speed is not None and np.shape(speed) != (6,):
            raise ValueError("max_joint_speed_rad_s must have 6 values (shoulder_pan … gripper)")
        self.max_step_rad = np.full(6, np.inf) if speed is None else np.asarray(speed, dtype=np.float64) * period
        self._ik_targets = np.zeros(len(IK_JOINTS))      # 직전 IK 관절 목표 (속도 제한 기준, 처짐 보정 제외)
        self._joint_bias = np.zeros(len(IK_JOINTS))      # 처짐 보정 적분값
        self._ik_command = np.zeros(len(IK_JOINTS))      # 직전에 보낸 명령 (IK 목표 + 처짐 보정)

    # ------------------------------------------------------------- measurement
    def measure(self, joint_positions: np.ndarray) -> None:
        """Set the measured joint angles (rad, 6) used by observations and IK."""
        self.kin.qpos[:] = self.scene.data.qpos
        self.kin.qpos[self.scene.qpos_addr] = joint_positions
        mujoco.mj_kinematics(self.scene.model, self.kin)

    def measured_joints(self) -> np.ndarray:
        return self.kin.qpos[self.scene.qpos_addr].copy()

    def commanded_joints(self) -> np.ndarray:
        """마지막으로 서보에 보낸 관절 목표 (6,). 측정값과의 차이는 처짐·지연·접촉을 알려 준다."""
        return np.array([*self._ik_command, self.roll_target, self.gripper_ctrl])

    # ------------------------------------------------------------- geometry
    def _gripper_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Approach / jaw-closing axes in the `gripperframe` local frame.

        approach : wrist_roll anchor -> gripperframe (손목에서 손끝 방향)
        closing  : 그리퍼를 열 때 moving fingertip이 이동하는 방향 (approach 성분 제거)
        """
        m, d, s = self.scene.model, self._ik, self.scene
        tips = []
        for angle in (0.1, 0.6):
            d.qpos[:] = m.qpos0
            d.qpos[s.qpos_addr[GRIPPER]] = angle
            mujoco.mj_kinematics(m, d)
            rotation = d.site_xmat[s.eef_site].reshape(3, 3)
            tips.append(rotation.T @ (d.site_xpos[s.tip_site] - d.site_xpos[s.eef_site]))
            anchor = d.xanchor[s.joint_ids[WRIST_ROLL]]
            approach = rotation.T @ (d.site_xpos[s.eef_site] - anchor)
        approach /= np.linalg.norm(approach)
        closing = tips[1] - tips[0]
        closing -= approach * float(closing @ approach)
        return approach, closing / np.linalg.norm(closing)

    def grasp_point(self, data: mujoco.MjData | None = None) -> np.ndarray:
        """Point between the jaws that the policy moves (base frame)."""
        d = data if data is not None else self.kin
        rotation = d.site_xmat[self.scene.eef_site].reshape(3, 3)
        world = d.site_xpos[self.scene.eef_site] + rotation @ self.cfg.grasp_center_offset
        return self.scene.to_base(world)

    def approach_axis(self) -> np.ndarray:
        rotation = self.scene.data.site_xmat[self.scene.eef_site].reshape(3, 3)
        return self.scene.base_rotation().T @ (rotation @ self._approach_local)

    def jaw_heading(self, data: mujoco.MjData | None = None) -> float:
        """Heading (rad, base XY) of the jaw-closing axis. 실물에서도 관절각 + 기구학으로 계산된다."""
        d = data if data is not None else self.kin
        rotation = d.site_xmat[self.scene.eef_site].reshape(3, 3)
        closing = self.scene.base_rotation().T @ (rotation @ self._closing_local)
        return float(np.arctan2(closing[1], closing[0]))

    def jaw_closing_axis(self, data: mujoco.MjData | None = None) -> np.ndarray:
        """Unit jaw-closing axis in base_link (보상 전용: 기울기로 jaw 정렬 해 둘 중 바른 쪽을 고른다)."""
        d = data if data is not None else self.scene.data
        rotation = d.site_xmat[self.scene.eef_site].reshape(3, 3)
        closing = self.scene.base_rotation().T @ (rotation @ self._closing_local)
        return closing / max(float(np.linalg.norm(closing)), 1e-12)

    def gripper_opening(self, data: mujoco.MjData | None = None) -> float:
        """0 = closed command angle, 1 = open command angle."""
        d = data if data is not None else self.kin
        q = float(d.qpos[self.scene.qpos_addr[GRIPPER]])
        lo, hi = self.cfg.gripper_closed_rad, self.cfg.gripper_open_rad
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def gripper_fully_open(self, tolerance_rad: float = 0.05) -> bool:
        q = float(self.scene.data.qpos[self.scene.qpos_addr[GRIPPER]])
        return (not self.close_command) and q >= self.cfg.gripper_open_rad - tolerance_rad

    def gripper_load(self) -> float:
        """그리퍼 서보가 닫는 방향으로 내는 힘 (N·m). 실물에서는 STS3215 present load 읽기값."""
        if self.measured_gripper_load is not None:
            return float(self.measured_gripper_load)
        force = float(self.scene.data.actuator_force[self.scene.actuator_ids[GRIPPER]])
        return self._closing_sign * force

    def grasp_estimate(self) -> bool:
        """실물에서도 얻을 수 있는 파지 추정: 닫기 명령이 끝까지 들어갔는데도 그리퍼 서보가
        닫는 방향으로 큰 부하를 계속 냄 (큐브에 막힘).

        각도로는 구분이 안 된다: 큐브를 잡았을 때(약 -0.09 rad)와 빈 그리퍼(-0.10 rad)의
        차이가 0.01 rad뿐이다. 부하는 잡고 있는 동안 0.7~3.35 N·m, 빈 그리퍼는 거의 0이므로
        시작(grasp_detect_force)과 해제(grasp_release_force) 기준을 나눈 히스테리시스로 판단한다.
        """
        return self._grasped

    def update_grasp_estimate(self) -> None:
        """Call once per control step, after the physics step."""
        command_done = self.close_command and abs(self.gripper_ctrl - self.cfg.gripper_closed_rad) < 1.0e-9
        load = self.gripper_load()
        if not command_done:
            self._grasped, self._grasp_steps = False, 0
        elif self._grasped:
            self._grasped = load > self.cfg.grasp_release_force
        else:
            self._grasp_steps = self._grasp_steps + 1 if load > self.cfg.grasp_detect_force else 0
            if self._grasp_steps >= self.cfg.grasp_confirm_steps:
                self._grasped, self._grasp_steps = True, 0

    # ------------------------------------------------------------- lifecycle
    def observed_action(self, action: np.ndarray) -> np.ndarray:
        """관측에 넣는 직전 행동. 그리퍼 칸은 실제로 유지 중인 명령(±1)이다 (deadband 안의 출력은 명령을 바꾸지 않으므로)."""
        observed = np.array(action, dtype=np.float64)
        observed[4] = 1.0 if self.close_command else -1.0
        return observed

    def snapshot(self) -> dict:
        return {"gripper_ctrl": self.gripper_ctrl, "roll_target": self.roll_target, "close_command": self.close_command,
                "_grasped": self._grasped, "_ik_targets": self._ik_targets.copy()}

    def restore(self, state: dict, bias: np.ndarray) -> None:
        """커리큘럼 시작 상태 복원. bias: 처짐과 균형을 이룬 보정값 (쥔 채 시작할 때 팔이 떨어지지 않게)."""
        for name, value in state.items():
            setattr(self, name, value.copy() if isinstance(value, np.ndarray) else value)
        self._grasp_steps = 0
        self._joint_bias = np.clip(bias, -self.cfg.sag_comp_max_rad, self.cfg.sag_comp_max_rad)
        self._ik_command = self._ik_targets + self._joint_bias

    def reset(self, qpos: np.ndarray, *, closed: bool = False, grasped: bool = False) -> None:
        """closed/grasped: 커리큘럼에서 이미 큐브를 쥔 상태로 시작할 때.

        닫힌 상태의 그리퍼 목표는 닫기 명령 각도다 (큐브에 막힌 실제 각도가 아님). 그래야
        grasp_estimate의 '닫기 명령 완료' 조건이 일반 회차와 같게 유지된다.
        """
        self.gripper_ctrl = self.cfg.gripper_closed_rad if closed else float(qpos[GRIPPER])
        self.roll_target = float(qpos[WRIST_ROLL])
        self._ik_targets = np.asarray(qpos, dtype=np.float64)[list(IK_JOINTS)].copy()
        self._joint_bias = np.zeros(len(IK_JOINTS))
        self._ik_command = self._ik_targets.copy()
        self.close_command = bool(closed)
        self._grasp_steps = 0
        self._grasped = bool(grasped)

    def apply(self, action: np.ndarray) -> ControlInfo:
        """Write actuator targets into scene.data.ctrl for one control step."""
        cfg, s = self.cfg, self.scene
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if action.shape != (5,):
            raise ValueError(f"action must have shape (5,), got {action.shape}")
        info = ControlInfo()

        # Gripper: binary command chosen by the policy, rate-limited servo target.
        # ±deadband 안이면 직전 명령 유지: 탐색 잡음 한 번에 쥔 큐브를 놓거나 연 그리퍼를 닫지 않게 한다.
        if abs(float(action[4])) > cfg.gripper_deadband:
            self.close_command = bool(action[4] > 0.0)
        info.gripper_close_command = self.close_command
        goal = cfg.gripper_closed_rad if self.close_command else cfg.gripper_open_rad
        gripper_step = min(cfg.gripper_max_delta_rad, self.max_step_rad[GRIPPER])
        self.gripper_ctrl += float(np.clip(goal - self.gripper_ctrl, -gripper_step, gripper_step))

        # Wrist roll (EE yaw): incremental target chosen by the policy.
        roll_step = float(np.clip(action[3] * cfg.roll_action_scale_rad,
                                  -self.max_step_rad[WRIST_ROLL], self.max_step_rad[WRIST_ROLL]))
        # 목표가 측정값보다 roll_leash_rad 넘게 앞서지 않게 한다. 실물 지연에서 누적 목표가 앞서 나가 흔들리고
        # 관절 한계에 걸렸다 (01 trial_01_dry_1829).
        roll_now = float(self.kin.qpos[s.qpos_addr[WRIST_ROLL]])
        self.roll_target = float(np.clip(self.roll_target + roll_step,
                                         max(self._roll_range[0] + ROLL_LIMIT_MARGIN_RAD, roll_now - cfg.roll_leash_rad),
                                         min(self._roll_range[1] - ROLL_LIMIT_MARGIN_RAD, roll_now + cfg.roll_leash_rad)))

        # Position: reduce the Cartesian step if the IK solver rejects the target.
        current = self.grasp_point()
        target = np.clip(current + action[:3] * cfg.action_scale_m, cfg.workspace_low, cfg.workspace_high)
        info.target_xyz = target
        joints_now = self.kin.qpos[self._ik_qpos].copy()
        if cfg.sag_comp_gain > 0.0:
            self._joint_bias = np.clip(self._joint_bias + cfg.sag_comp_gain * (self._ik_targets - joints_now),
                                       -cfg.sag_comp_max_rad, cfg.sag_comp_max_rad)
        accepted = joints_now
        info.ik_rejected, info.ik_error = True, float("inf")
        for scale in (1.0, 0.5, 0.25, 0.125):
            solution, error = self.solve_ik(current + scale * (target - current), self.roll_target)
            info.ik_error = min(info.ik_error, error)
            if error <= cfg.max_accepted_ik_error_m:
                accepted = np.clip(solution, joints_now - cfg.max_joint_delta_rad,
                                   joints_now + cfg.max_joint_delta_rad)
                info.ik_rejected, info.ik_error = False, error
                break

        # 드라이버 속도 제한. 관절마다 따로 자르면 손끝 경로가 휘어 수평 이동 중 높이가 약 17 mm 떨어졌다.
        # 네 관절을 같은 비율로 줄여 방향을 유지한다.
        limit = self.max_step_rad[list(IK_JOINTS)]
        change = accepted - self._ik_targets
        accepted = self._ik_targets + change / max(1.0, float(np.max(np.abs(change) / limit)))
        self._ik_targets = accepted.copy()
        command = accepted
        if cfg.sag_comp_gain > 0.0:         # 보정을 더한 명령도 드라이버 속도 제한 안에서만 바꾼다
            info.joint_bias = self._joint_bias.copy()
            command = np.clip(accepted + self._joint_bias, self._ik_command - limit, self._ik_command + limit)
            command = np.clip(command, self._ik_range[:, 0], self._ik_range[:, 1])
        self._ik_command = command.copy()
        s.data.ctrl[s.actuator_ids[list(IK_JOINTS)]] = command
        s.data.ctrl[s.actuator_ids[WRIST_ROLL]] = self.roll_target
        s.data.ctrl[s.actuator_ids[GRIPPER]] = self.gripper_ctrl
        return info

    # ------------------------------------------------------------- IK
    def solve_ik(self, target_base: np.ndarray, roll: float,
                 seed_qpos: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Position first; approach-axis tilt as a null-space secondary goal.

        Returns (pan, lift, elbow, wrist_flex) and the position error in meters.
        """
        m, s, d, cfg = self.scene.model, self.scene, self._ik, self.cfg
        d.qpos[:] = self.kin.qpos if seed_qpos is None else seed_qpos
        d.qvel[:] = 0.0
        d.qpos[s.qpos_addr[WRIST_ROLL]] = roll
        q = d.qpos[self._ik_qpos].copy()
        target = s.to_world(target_base)
        base_rotation = s.base_rotation()
        up = base_rotation[:, 2]
        tilt = np.deg2rad(cfg.target_tilt_deg)
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        eye3, eye4 = np.eye(3), np.eye(4)
        error_norm = float("inf")
        for _ in range(cfg.ik_iterations):
            d.qpos[self._ik_qpos] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rotation = d.site_xmat[s.eef_site].reshape(3, 3)
            point = d.site_xpos[s.eef_site] + rotation @ cfg.grasp_center_offset
            position_error = target - point
            error_norm = float(np.linalg.norm(position_error))

            # Desired approach axis: tilted outward in the arm plane (pan axis -> target).
            radial = target - d.xanchor[s.joint_ids[PAN]]
            radial -= up * float(radial @ up)
            radial /= max(float(np.linalg.norm(radial)), 1.0e-9)
            desired_axis = np.sin(tilt) * radial - np.cos(tilt) * up
            axis_error = _cross3(rotation @ self._approach_local, desired_axis)
            # 위치 0.2 mm, 접근축 약 0.2° 안이면 충분하다 (허용 IK 오차는 10 mm). 남은 반복은 시간만 쓴다.
            if error_norm < IK_POSITION_TOL_M and float(axis_error @ axis_error) < IK_AXIS_TOL ** 2:
                break

            mujoco.mj_jac(m, d, jacp, jacr, point, self._eef_body)
            jp, jr = jacp[:, self._ik_dofs], jacr[:, self._ik_dofs]
            jp_pinv = jp.T @ np.linalg.solve(jp @ jp.T + cfg.ik_damping ** 2 * eye3, eye3)
            dq = jp_pinv @ position_error
            null = eye4 - jp_pinv @ jp
            jr_null = jr @ null
            dq += cfg.orientation_weight * null @ (
                jr_null.T @ np.linalg.solve(jr_null @ jr_null.T + 0.05 ** 2 * eye3, axis_error - jr @ dq)
            )
            updated = np.clip(q + np.clip(dq, -0.12, 0.12), self._ik_range[:, 0], self._ik_range[:, 1])
            converged = float(np.max(np.abs(updated - q))) < IK_CONVERGED_RAD
            q = updated
            # 목표가 한 step(≤8 mm) 거리라 보통 3회 안에 수렴한다. 이후 반복은 같은 해를 다시 계산할 뿐.
            if converged:
                break
        return q, error_norm

    def aligned_roll(self, cube_yaw: float) -> float:
        """wrist_roll that puts the jaw-closing axis on a cube face normal.

        정책 제어에는 쓰지 않는다 (커리큘럼 시작 자세 생성·scripted 검증용).

        큐브는 90도마다 같아 보이므로 정렬되는 roll이 여러 개 있다. 그중 닫힘축이
        가장 수평인 것(팔 평면에 수직인 좌우 방향)을 고른다. 접근축이 기울어져 있어
        닫힘축이 팔 평면 안(앞뒤)에 놓이면 fixed jaw 끝이 grasp point보다 ~24 mm 아래로
        내려가, 큐브 중심 높이까지 내려가기 전에 큐브 윗면·작업면에 먼저 닿는다.
        """
        s = self.scene
        to_base = s.base_rotation().T
        rotation = s.data.site_xmat[s.eef_site].reshape(3, 3)
        closing = to_base @ (rotation @ self._closing_local)
        axis = to_base @ s.data.xaxis[s.joint_ids[WRIST_ROLL]]
        axis /= np.linalg.norm(axis)
        current = float(s.data.qpos[s.qpos_addr[WRIST_ROLL]])

        # 닫힘축을 roll 축 기준으로 회전시켜 (Rodrigues) 관절 범위 전체를 표본화
        rolls = np.linspace(self._roll_range[0], self._roll_range[1], ROLL_SAMPLES)
        delta = (rolls - current)[:, None]
        closings = (closing * np.cos(delta) + np.cross(axis, closing) * np.sin(delta)
                    + axis * float(axis @ closing) * (1.0 - np.cos(delta)))
        heading = np.arctan2(closings[:, 1], closings[:, 0])
        error = np.mod(cube_yaw - heading + 0.25 * np.pi, QUARTER_TURN) - 0.25 * np.pi

        # 정렬 오차의 영점 (±45° 경계에서 생기는 불연속 점프는 제외)
        crossing = np.flatnonzero((np.sign(error[:-1]) != np.sign(error[1:]))
                                  & (np.abs(error[:-1] - error[1:]) < 0.25 * np.pi))
        horizontal = np.hypot(closings[crossing, 0], closings[crossing, 1])
        crossing, horizontal = crossing[horizontal >= 0.2], horizontal[horizontal >= 0.2]
        if crossing.size == 0:
            return self.roll_target
        fraction = error[crossing] / (error[crossing] - error[crossing + 1])
        roots = rolls[crossing] + fraction * (rolls[crossing + 1] - rolls[crossing])
        # 가장 수평인 해, 비슷하면 현재 각도에 가까운 해 (매 step 해가 바뀌어 떨리는 것 방지)
        score = horizontal - ROLL_DISTANCE_PENALTY * np.abs(roots - current)
        return float(roots[int(np.argmax(score))])
