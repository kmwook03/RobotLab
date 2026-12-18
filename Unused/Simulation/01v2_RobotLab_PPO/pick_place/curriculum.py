"""Training start states (reverse curriculum; Florensa et al., 2017).

학습 회차의 일부를 작업 중간 상태에서 시작한다. 평가는 항상 full(공식 시작 조건)이다.

    retreat 목표 안에 놓인 큐브 둘레에서 jaw를 연 직후 (남은 일: 건드리지 않고 올라가 유지)
    release 쥔 채 목표 안 작업면 바로 위 / place 쥔 채 목표 위 / carry 쥔 채 집기 영역에서 들어 올림
    close jaw가 큐브 양옆 / descend 큐브 위 10-20 mm / grasp 큐브 위 20-45 mm / full 준비 자세

시작 상태는 환경 초기화일 뿐이다. 회차 안의 모든 행동은 정책이 낸다. 단계를 차례로 여는 대신 config의
training.start_states 비율로 처음부터 섞고, 학습이 진행되면 full 비율을 높인다.
쥔 상태는 만드는 데 오래 걸리므로 StartStatePool에 모아 두고 다시 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import mujoco
import numpy as np

from .controller import IK_JOINTS
from .scene import GRIPPER, WRIST_ROLL

if TYPE_CHECKING:
    from .env import PickPlaceEnv

STAGES = ("retreat", "release", "place", "carry", "close", "descend", "grasp", "full")
HELD_STAGES = ("release", "place", "carry")
OPEN_STAGES = ("retreat", "close", "descend", "grasp")
MAX_START_IK_ERROR_M = 0.002
MAX_START_FLOOR_DEPTH_M = 0.0005   # 시작 자세에서 jaw가 작업면에 들어간 깊이 한도 (단단한 작업면이 튕겨냄)
FOOTPRINT_MARGIN_M = 0.002      # release·place 시작 시 큐브 밑면과 목표 경계 사이 최소 여유


@dataclass
class StartState:
    stage: str
    held: bool
    lifted: bool
    carried: bool


class StartStateGenerator:
    def __init__(self, env: "PickPlaceEnv") -> None:
        self.env = env
        self.cfg = env.task_config["curriculum"]
        self.last_attempt = 0       # 마지막 generate()가 성공한 시도 번호 (1부터, 실패면 0)

    # ------------------------------------------------------------- helpers
    def _arm_pose(self, target: np.ndarray, cube_yaw: float, roll_error: float,
                  rng: np.random.Generator) -> Optional[np.ndarray]:
        """Joint vector (6,) putting the grasp point at target with jaws aligned to cube_yaw."""
        env, s, c = self.env, self.env.scene, self.env.controller
        q = env._ready_qpos.copy()
        for _ in range(3):
            s.set_robot(q)
            mujoco.mj_forward(s.model, s.data)
            c.roll_target = float(q[WRIST_ROLL])
            roll = c.aligned_roll(cube_yaw)
            joints, error = c.solve_ik(target, roll, seed_qpos=s.data.qpos.copy())
            q[list(IK_JOINTS)] = joints
            q[WRIST_ROLL] = roll
        q[WRIST_ROLL] = float(np.clip(q[WRIST_ROLL] + roll_error, *s.joint_range[WRIST_ROLL]))
        joints, error = c.solve_ik(target, q[WRIST_ROLL], seed_qpos=s.data.qpos.copy())
        q[list(IK_JOINTS)] = joints
        if error > MAX_START_IK_ERROR_M:
            return None
        return q

    def _goal_offset_limit(self, yaw: float) -> float:
        half_extent = self.env.scene.cube_half[0] * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
        return max(self.env.judge.cfg.goal_half_size - half_extent - FOOTPRINT_MARGIN_M, 0.0)

    def _settle_closed(self) -> None:
        """Close the gripper with gravity off, then restore gravity and hold for a moment."""
        env, s, c = self.env, self.env.scene, self.env.controller
        gravity = s.model.opt.gravity.copy()
        close = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        steps = max(6, int(round(float(self.cfg["settle_s"]) / env.control_dt)))
        try:
            s.model.opt.gravity[:] = 0.0
            for _ in range(steps):
                c.measure(s.joint_positions())
                c.apply(close)
                for _ in range(env._frame_skip):
                    mujoco.mj_step(s.model, s.data)
                c.update_grasp_estimate()
        finally:
            s.model.opt.gravity[:] = gravity
        for _ in range(4):
            c.measure(s.joint_positions())
            c.apply(close)
            for _ in range(env._frame_skip):
                mujoco.mj_step(s.model, s.data)
            c.update_grasp_estimate()
        mujoco.mj_forward(s.model, s.data)

    # ------------------------------------------------------------- stages
    def _held(self, stage: str, rng: np.random.Generator) -> Optional[StartState]:
        env, s, c = self.env, self.env.scene, self.env.controller
        cfg = self.cfg[stage]
        over_goal = stage in ("release", "place")
        yaw = float(rng.uniform(-np.pi, np.pi))
        if over_goal:
            # 큐브 밑면 전체가 목표 안에 FOOTPRINT_MARGIN_M 이상 여유를 두고 들어오는 범위로 제한한다.
            # (in_goal은 네 꼭짓점 모두가 ±25 mm 안이어야 하므로 45° yaw에서는 중심 허용 범위가 ±7.3 mm뿐이다.
            #  ±10 mm로 뽑았을 때는 시작 상태의 절반이 이미 목표 밖이었다.)
            offset = min(float(cfg["xy_offset_m"]), self._goal_offset_limit(yaw))
            xy = env._goal_xyz[:2] + rng.uniform(-offset, offset, 2)
        else:
            xy = rng.uniform(env._spawn_low[:2], env._spawn_high[:2])
        bottom = float(rng.uniform(*cfg["bottom_height_m"]))
        center = np.array([xy[0], xy[1], s.surface_z + s.cube_half[2] + bottom])
        grasp_height = float(rng.uniform(*self.cfg["held_grasp_height_m"]))

        mujoco.mj_resetData(s.model, s.data)
        q = self._arm_pose(center + np.array([0.0, 0.0, grasp_height]), yaw, 0.0, rng)
        if q is None:
            return None
        q[GRIPPER] = c.cfg.gripper_open_rad
        s.set_robot(q)
        s.place_cube(xy, yaw, lift=bottom)
        mujoco.mj_forward(s.model, s.data)
        if s.cube_has_invalid_contact() or s.contacts().robot_floor_depth > MAX_START_FLOOR_DEPTH_M:
            return None
        c.reset(q)
        self._settle_closed()

        contacts = s.contacts()
        bottom_now = float(s.cube_corners()[:, 2].min() - s.surface_z)
        # release는 작업면 바로 위에서 시작한다 (이미 들어 올려 운반했다고 래치를 미리 켬).
        # 나머지는 판정의 '들어 올림' 높이 이상이어야 한다.
        # release에서는 jaw 끝이 작업면에 닿는 것을 허용한다 (35° 접근에서는 큐브를 작업면 근처에서 쥐면 생기는
        # 접촉이고, 공식 회차의 집기·내려놓기에서도 나타난다).
        release = stage == "release"
        minimum = 0.0002 if release else env.judge.cfg.lift_height
        if not (contacts.cube_pinched and not contacts.cube_floor and (release or not contacts.robot_floor)
                and c.grasp_estimate() and bottom_now >= minimum):
            return None
        corners = s.cube_corners()
        carried = over_goal and env.judge.center_over_goal(corners)
        # 그리퍼를 닫는 동안 큐브가 집게 여유(4 mm)만큼 밀리므로, 쥔 뒤의 밑면으로 다시 확인한다.
        if over_goal and not (carried and env.judge.inside_goal(env.judge.bottom_corners(corners)[:, :2])):
            return None
        s.data.qvel[:] = 0.0
        return StartState(stage, held=True, lifted=True, carried=carried)

    def _open(self, stage: str, rng: np.random.Generator) -> Optional[StartState]:
        """그리퍼를 연 채 큐브 위에서 시작 (close·descend·grasp). 단계마다 높이·xy·yaw 오차만 다르다.

        hover_height_m은 grasp point(두 jaw 사이 큐브 중심 목표점)와 큐브 중심의 높이 차이다.
        0이면 jaw가 이미 큐브 양옆에 있다.
        """
        env, s, c = self.env, self.env.scene, self.env.controller
        cfg = self.cfg[stage]
        yaw = float(rng.uniform(-np.pi, np.pi))
        placed = stage == "retreat"
        if placed:
            limit = self._goal_offset_limit(yaw)
            xy = env._goal_xyz[:2] + rng.uniform(-limit, limit, 2)
        else:
            xy = rng.uniform(env._spawn_low[:2], env._spawn_high[:2])
        mujoco.mj_resetData(s.model, s.data)
        s.set_robot(env._ready_qpos)
        s.place_cube(xy, yaw)
        mujoco.mj_forward(s.model, s.data)
        offset = float(cfg["xy_offset_m"])
        target = np.array([*(xy + rng.uniform(-offset, offset, 2)),
                           s.surface_z + s.cube_half[2] + rng.uniform(*cfg["hover_height_m"])])
        roll_error = float(rng.uniform(-1.0, 1.0) * cfg["roll_error_rad"])
        q = self._arm_pose(target, yaw, roll_error, rng)
        if q is None:
            return None
        q[GRIPPER] = c.cfg.gripper_open_rad
        s.set_robot(q)
        s.place_cube(xy, yaw)
        mujoco.mj_forward(s.model, s.data)
        if s.cube_has_invalid_contact() or s.contacts().robot_floor:
            return None
        c.reset(q)
        return StartState(stage, held=False, lifted=placed, carried=placed)

    def generate(self, stage: str, rng: np.random.Generator) -> Optional[StartState]:
        if stage not in STAGES or stage == "full":
            raise ValueError(f"curriculum stage must be one of {STAGES[:-1]}, got {stage!r}")
        self.last_attempt = 0
        for attempt in range(1, int(self.cfg["max_attempts"]) + 1):
            state = self._open(stage, rng) if stage in OPEN_STAGES else self._held(stage, rng)
            if state is not None:
                self.last_attempt = attempt
                return state
        return None


class StartStatePool:
    """생성한 시작 상태를 저장해 재사용한다 (단계마다 capacity개, refresh 확률로 새로 만들어 교체)."""

    def __init__(self, env: "PickPlaceEnv", capacity: int = 96, refresh: float = 0.04) -> None:
        self.env, self.capacity, self.refresh = env, int(capacity), float(refresh)
        self.generator = StartStateGenerator(env)
        self.entries: dict[str, list] = {s: [] for s in STAGES}

    def share(self, other: "StartStatePool") -> None:
        """같은 프로세스의 다른 환경과 저장소를 함께 쓴다 (vec_env.py). 쥔 상태 하나를 만드는 데 60~190 ms가 든다."""
        self.entries = other.entries

    def sample(self, stage: str, rng: np.random.Generator) -> Optional[StartState]:
        pool, s, c = self.entries[stage], self.env.scene, self.env.controller
        if len(pool) < self.capacity or rng.random() < self.refresh:
            state = self.generator.generate(stage, rng)
            if state is None:
                return None
            entry = (state, s.data.qpos.copy(), s.data.ctrl.copy(), s.data.qacc_warmstart.copy(), c.snapshot())
            if len(pool) < self.capacity:
                pool.append(entry)
            else:
                pool[int(rng.integers(self.capacity))] = entry
        else:
            entry = pool[int(rng.integers(len(pool)))]
        state, qpos, ctrl, warmstart, control = entry
        mujoco.mj_resetData(s.model, s.data)
        s.data.qpos[:], s.data.ctrl[:], s.data.qacc_warmstart[:] = qpos, ctrl, warmstart
        mujoco.mj_forward(s.model, s.data)
        c.restore(control, self.env.sag_offset()[list(IK_JOINTS)] if state.held else np.zeros(len(IK_JOINTS)))
        return state
