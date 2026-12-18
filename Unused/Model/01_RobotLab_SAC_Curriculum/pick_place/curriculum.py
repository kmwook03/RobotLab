"""Curriculum start states (training only) and the stage scheduler.

목표에 가까운 상태부터 연습한다 (reverse curriculum):

    release 큐브를 쥔 채 목표 안 작업면 바로 위 -> 열고 물러나기·2초 유지
    place  큐브를 쥔 채 목표 위            -> 내리기·놓기·2초 유지
    carry   큐브를 쥔 채 집기 영역에서 들어 올림 -> 운반부터
    close   그리퍼를 연 채 jaw가 이미 큐브 양옆   -> 닫고 들어 올리기부터
    descend 그리퍼를 연 채 큐브 위 10–20 mm      -> 내려가 jaw 맞추기부터
    grasp   그리퍼를 연 채 큐브 위 2–4.5 cm      -> 집기부터 (jaw 정렬 오차 포함)
    full    공식 시작 조건 (준비 자세)

close·descend는 teacher_s13에서 carry -> grasp 간극을 넘지 못해 추가했다. grasp 단계는 180만 step 동안
성공 0.05%였고, 학습된 정책은 큐브에서 멀어져 작업 공간 천장에 머물렀다 (시도 실패가 도망보다 손해였음).

시작 상태는 환경 초기화일 뿐, 정책의 행동을 대신 정하지 않는다. 회차가 시작되면 모든 행동은 정책이 낸다.
'쥔 상태'는 무중력에서 그리퍼를 닫아 만든 뒤 중력을 되돌려 실제로 쥐었는지(두 jaw 접촉, 서보 부하
파지 추정) 확인한다. 실패하면 None을 돌려주고 환경은 full로 대체한다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import mujoco
import numpy as np

from .controller import IK_JOINTS
from .scene import GRIPPER, WRIST_ROLL

if TYPE_CHECKING:
    from .env import PickPlaceEnv

STAGES = ("release", "place", "carry", "close", "descend", "grasp", "full")
HELD_STAGES = ("release", "place", "carry")
OPEN_STAGES = ("close", "descend", "grasp")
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

    def _settle_closed(self) -> None:
        """Close the gripper with gravity off, then restore gravity and hold for a moment."""
        env, s, c = self.env, self.env.scene, self.env.controller
        gravity = s.model.opt.gravity.copy()
        close = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        steps = max(6, int(round(float(self.cfg["settle_s"]) / env.control_dt)))
        try:
            s.model.opt.gravity[:] = 0.0
            for _ in range(steps):
                c.apply(close)
                for _ in range(env._frame_skip):
                    mujoco.mj_step(s.model, s.data)
                c.update_grasp_estimate()
        finally:
            s.model.opt.gravity[:] = gravity
        for _ in range(4):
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
            half_extent = s.cube_half[0] * (abs(np.cos(yaw)) + abs(np.sin(yaw)))
            allowed = env.judge.cfg.goal_half_size - half_extent - FOOTPRINT_MARGIN_M
            offset = min(float(cfg["xy_offset_m"]), max(allowed, 0.0))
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
        xy = rng.uniform(env._spawn_low[:2], env._spawn_high[:2])
        yaw = float(rng.uniform(-np.pi, np.pi))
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
        return StartState(stage, held=False, lifted=False, carried=False)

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


class CurriculumScheduler:
    """Opens the next stage when the frontier stage's recent success rate is high enough.

    frontier 단계에 frontier_probability, 나머지는 이전 단계에 균등 배분 (망각 방지).
    마지막 단계(full)에 도달하면 그 비율을 유지한다.
    """

    def __init__(self, stages: list[str], advance_success_rate: float, window_episodes: int,
                 frontier_probability: float, start_index: int = 0) -> None:
        unknown = set(stages) - set(STAGES)
        if unknown or not stages or stages[-1] != "full":
            raise ValueError(f"stages must be drawn from {STAGES} and end with 'full', got {stages}")
        self.stages = list(stages)
        self.threshold = float(advance_success_rate)
        self.window = int(window_episodes)
        self.frontier_probability = float(frontier_probability)
        self.index = int(start_index)
        self.results: dict[str, deque] = {s: deque(maxlen=self.window) for s in self.stages}

    @property
    def frontier(self) -> str:
        return self.stages[self.index]

    def probabilities(self) -> dict[str, float]:
        if self.index == 0:
            return {self.stages[0]: 1.0}
        earlier = self.stages[:self.index]
        rest = (1.0 - self.frontier_probability) / len(earlier)
        return {**{s: rest for s in earlier}, self.frontier: self.frontier_probability}

    def success_rate(self, stage: str) -> Optional[float]:
        results = self.results[stage]
        return sum(results) / len(results) if results else None

    def record(self, stage: str, success: bool) -> bool:
        """Record one finished episode; returns True if the frontier advanced."""
        if stage not in self.results:
            return False
        self.results[stage].append(bool(success))
        frontier = self.results[self.frontier]
        if (self.index < len(self.stages) - 1 and len(frontier) >= self.window
                and sum(frontier) / len(frontier) >= self.threshold):
            self.index += 1
            return True
        return False
