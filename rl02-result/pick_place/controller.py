"""Action -> grasp-point target -> IK -> joint/gripper commands.

이 모듈은 MuJoCo 모델을 '기구학 계산기'로만 사용하므로 실물 로봇에서도
같은 코드로 관절 목표를 계산할 수 있다 (관절 읽기값을 data.qpos에 넣고 apply 호출).

Action (4D, [-1, 1]):
    [0:3]  grasp point XYZ 이동 요청 (base_link, action_scale_m 배)
    [3]    > 0 이면 그리퍼 닫기, <= 0 이면 열기

정책이 다루지 않는 자유도는 규칙으로 정한다.
    wrist_flex : IK의 2순위 목표(null-space)로 접근축 기울기를 target_tilt_deg에 맞춤
    wrist_roll : 그리퍼가 열려 있는 동안 관측된 큐브 yaw에 jaw 방향을 정렬, 닫히면 고정
                 (정렬 해 중 닫힘축이 가장 수평인 것 — _aligned_roll 참고)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .scene import ELBOW, GRIPPER, LIFT, PAN, WRIST_FLEX, WRIST_ROLL, Scene

IK_JOINTS = (PAN, LIFT, ELBOW, WRIST_FLEX)
QUARTER_TURN = 0.5 * np.pi
ROLL_SAMPLES = 1200             # wrist_roll 정렬 해 탐색 격자 (~0.27°)
ROLL_DISTANCE_PENALTY = 0.02    # 수평도 대비 현재 각도와의 거리 가중치 (1/rad)
IK_CONVERGED_RAD = 1.0e-5       # solve_ik 조기 종료: 관절 갱신량이 이보다 작으면 수렴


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
    grasp_detect_force: float
    grasp_confirm_steps: int
    grasp_release_force: float
    roll_tracking: bool = True
    # 처짐 보정 (실물용, 0이면 끔 = 시뮬레이션·학습과 같음).
    # 실물 서보는 중력·데드밴드 때문에 목표에 1~3° 못 미친 채 멈춘다. 정책은 측정 위치 + 몇 mm를
    # 목표로 주므로 이 오차보다 작은 이동은 일어나지 않는다. 관절(pan·lift·elbow·wrist_flex)마다
    # (직전 IK 목표 - 측정값)을 sag_comp_gain 비율로 적분해 다음 명령에 더한다.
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
            grasp_detect_force=float(gripper["grasp_detect_force"]),
            grasp_confirm_steps=int(gripper["grasp_confirm_steps"]),
            grasp_release_force=float(gripper["grasp_release_force"]),
            roll_tracking=bool(control.get("roll_tracking", True)),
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
        self._joint_bias = np.zeros(len(IK_JOINTS))
        self._last_ik_target: np.ndarray | None = None
        self._closing_sign = float(np.sign(config.gripper_closed_rad - config.gripper_open_rad))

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
        d = data if data is not None else self.scene.data
        rotation = d.site_xmat[self.scene.eef_site].reshape(3, 3)
        world = d.site_xpos[self.scene.eef_site] + rotation @ self.cfg.grasp_center_offset
        return self.scene.to_base(world)

    def approach_axis(self) -> np.ndarray:
        rotation = self.scene.data.site_xmat[self.scene.eef_site].reshape(3, 3)
        return self.scene.base_rotation().T @ (rotation @ self._approach_local)

    def jaw_heading(self, data: mujoco.MjData | None = None) -> float:
        """Gripper closing direction in base XY for joint checks and calibration."""
        d = data if data is not None else self.scene.data
        rotation = d.site_xmat[self.scene.eef_site].reshape(3, 3)
        closing = self.scene.base_rotation().T @ (rotation @ self._closing_local)
        return float(np.arctan2(closing[1], closing[0]))

    def gripper_opening(self) -> float:
        """0 = closed command angle, 1 = open command angle."""
        q = float(self.scene.data.qpos[self.scene.qpos_addr[GRIPPER]])
        lo, hi = self.cfg.gripper_closed_rad, self.cfg.gripper_open_rad
        return float(np.clip((q - lo) / (hi - lo), 0.0, 1.0))

    def gripper_fully_open(self, tolerance_rad: float = 0.05) -> bool:
        q = float(self.scene.data.qpos[self.scene.qpos_addr[GRIPPER]])
        return (not self.close_command) and q >= self.cfg.gripper_open_rad - tolerance_rad

    def gripper_load(self) -> float:
        """그리퍼 서보가 닫는 방향으로 내는 힘 (N·m). 실물에서는 STS3215 present load 읽기값."""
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
    def reset(self, qpos: np.ndarray) -> None:
        self.gripper_ctrl = float(qpos[GRIPPER])
        self.roll_target = float(qpos[WRIST_ROLL])
        self.close_command = False
        self._grasp_steps = 0
        self._grasped = False
        self._joint_bias[:] = 0.0
        self._last_ik_target = None

    def apply(self, action: np.ndarray, cube_yaw: float, *,
              hold_arm: bool = False, lock_roll: bool = False,
              tilt_mode: str = "full") -> ControlInfo:
        """Write actuator targets into scene.data.ctrl for one control step."""
        cfg, s = self.cfg, self.scene
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        info = ControlInfo()

        # Gripper: binary command, rate-limited servo target.
        self.close_command = bool(action[3] > 0.0)
        info.gripper_close_command = self.close_command
        goal = cfg.gripper_closed_rad if self.close_command else cfg.gripper_open_rad
        self.gripper_ctrl += float(np.clip(goal - self.gripper_ctrl,
                                           -cfg.gripper_max_delta_rad, cfg.gripper_max_delta_rad))

        # Wrist roll: track cube yaw only while the gripper is open.
        if hold_arm:
            # Hold the previous servo targets, including roll. Pause sag integration.
            s.data.ctrl[s.actuator_ids[GRIPPER]] = self.gripper_ctrl
            self._last_ik_target = None
            return info
        if cfg.roll_tracking and not self.close_command and not lock_roll:
            desired = self._aligned_roll(cube_yaw)
            self.roll_target += float(np.clip(desired - self.roll_target,
                                              -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad))

        # Position: reduce the Cartesian step if the IK solver rejects the target.
        current = self.grasp_point()
        target = np.clip(current + action[:3] * cfg.action_scale_m, cfg.workspace_low, cfg.workspace_high)
        info.target_xyz = target
        joints_now = s.data.qpos[self._ik_qpos].copy()
        if cfg.sag_comp_gain > 0.0 and self._last_ik_target is not None:
            self._joint_bias = np.clip(self._joint_bias + cfg.sag_comp_gain * (self._last_ik_target - joints_now),
                                       -cfg.sag_comp_max_rad, cfg.sag_comp_max_rad)
        accepted = joints_now
        info.ik_rejected, info.ik_error = True, float("inf")
        for scale in (1.0, 0.5, 0.25, 0.125):
            solution, error = self.solve_ik(current + scale * (target - current), self.roll_target,
                                            tilt_mode=tilt_mode)
            info.ik_error = min(info.ik_error, error)
            if error <= cfg.max_accepted_ik_error_m:
                accepted = np.clip(solution, joints_now - cfg.max_joint_delta_rad,
                                   joints_now + cfg.max_joint_delta_rad)
                info.ik_rejected, info.ik_error = False, error
                break

        if cfg.sag_comp_gain > 0.0:
            self._last_ik_target = accepted.copy()
            info.joint_bias = self._joint_bias.copy()
            command = np.clip(accepted + self._joint_bias, self._ik_range[:, 0], self._ik_range[:, 1])
        else:
            command = accepted
        s.data.ctrl[s.actuator_ids[list(IK_JOINTS)]] = command
        s.data.ctrl[s.actuator_ids[WRIST_ROLL]] = self.roll_target
        s.data.ctrl[s.actuator_ids[GRIPPER]] = self.gripper_ctrl
        return info

    # ------------------------------------------------------------- IK
    def solve_ik(self, target_base: np.ndarray, roll: float,
                 seed_qpos: np.ndarray | None = None, *, tilt_mode: str = "full") -> tuple[np.ndarray, float]:
        """Position first; approach-axis tilt as a null-space secondary goal.

        Returns (pan, lift, elbow, wrist_flex) and the position error in meters.
        """
        m, s, d, cfg = self.scene.model, self.scene, self._ik, self.cfg
        d.qpos[:] = s.data.qpos if seed_qpos is None else seed_qpos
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
        for iteration in range(cfg.ik_iterations):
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
            axis_error = np.cross(rotation @ self._approach_local, desired_axis)

            mujoco.mj_jac(m, d, jacp, jacr, point, self._eef_body)
            jp, jr = jacp[:, self._ik_dofs], jacr[:, self._ik_dofs]
            jp_pinv = jp.T @ np.linalg.solve(jp @ jp.T + cfg.ik_damping ** 2 * eye3, eye3)
            dq = jp_pinv @ position_error
            # At long reach, repeated tilt correction can disturb height tracking.
            # Transport uses one damped correction. Withdrawal uses only XYZ.
            if tilt_mode == "full" or (tilt_mode == "damped" and iteration == 0):
                null = eye4 - jp_pinv @ jp
                jr_null = jr @ null
                dq += (.3 if tilt_mode == "damped" else 1.) * cfg.orientation_weight * null @ (
                    jr_null.T @ np.linalg.solve(jr_null @ jr_null.T + 0.05 ** 2 * eye3, axis_error - jr @ dq)
                )
            updated = np.clip(q + np.clip(dq, -0.12, 0.12), self._ik_range[:, 0], self._ik_range[:, 1])
            converged = float(np.max(np.abs(updated - q))) < IK_CONVERGED_RAD
            q = updated
            # 목표가 한 step(≤8 mm) 거리라 보통 3회 안에 수렴한다. 이후 반복은 같은 해를 다시 계산할 뿐.
            if converged:
                break
        return q, error_norm

    def _aligned_roll(self, cube_yaw: float) -> float:
        """wrist_roll that puts the jaw-closing axis on a cube face normal.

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
