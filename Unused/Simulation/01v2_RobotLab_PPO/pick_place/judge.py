"""단일 큐브 성공·실패 판정 상태기계.

성공 = 큐브 파지 -> 밑면을 작업면에서 들어 올림 -> 목표 영역으로 운반 (목표 위에서 밑면 carry_height 이상)
      -> 그리퍼 완전 해제 -> 큐브 밑면 전체가 50x50 mm 목표 안에 놓인 상태로 2초 이상 유지,
      전부 물리 시간 30초 안에.

운반 인정 전에 로봇이 큐브에 닿은 채 밑면이 carry_height보다 낮은 상태로 큐브가 수평으로 max_low_travel보다
많이 움직이면 실패(cube_dragged)다. 끌거나 바닥 바로 위로 낮게 옮기기를 막는다 (teacher_s13_v3: 쥔 뒤 이동의
절반을 밑면 2 mm 미만으로 끌고 목표 위에서만 5 mm를 넘김).

판정은 MuJoCo에 의존하지 않는 JudgeSnapshot만 입력으로 받으므로 단위 테스트가 쉽다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class Stage(IntEnum):
    """도달한 가장 높은 단계 (부분 수행 기록·보고서용)."""
    START = 0
    GRASPED = 1
    LIFTED = 2
    CARRIED_TO_GOAL = 3
    RELEASED_IN_GOAL = 4
    SUCCESS = 5


class Reason:
    SUCCESS = "success"
    TIMEOUT = "timeout"
    CUBE_OUT_OF_WORKSPACE = "cube_out_of_workspace"
    CUBE_FELL = "cube_fell_off_surface"
    CUBE_DRAGGED = "cube_dragged"
    RUNNING = ""


@dataclass
class JudgeConfig:
    surface_z: float
    goal_center_xy: np.ndarray
    goal_half_size: float
    lift_height: float          # 밑면 최저점이 작업면 위로 이만큼 올라가면 '들어 올림'
    carry_height: float         # 목표 위에서 밑면이 이 이상이어야 '운반'으로 인정
    max_low_travel: float       # 운반 인정 전, 로봇 접촉 + 밑면 carry_height 미만인 동안의 수평 이동 허용량
    hold_time: float            # 2.0 s
    time_limit: float           # 30.0 s
    rest_height_tolerance: float
    rest_speed: float
    upright_cosine: float       # 큐브 한 축이 수직과 이루는 cos 하한 (면으로 놓였는지)
    workspace_low_xy: np.ndarray
    workspace_high_xy: np.ndarray
    fall_depth: float           # 작업면 아래로 이만큼 내려가면 낙하

    @classmethod
    def from_config(cls, task: dict) -> "JudgeConfig":
        judge, goal, workspace = task["judge"], task["goal"], task["workspace"]
        return cls(
            surface_z=float(task["surface_z_m"]),
            goal_center_xy=np.asarray(goal["center_xy"], dtype=np.float64),
            goal_half_size=float(goal["half_size_m"]),
            lift_height=float(judge["lift_height_m"]),
            carry_height=float(judge["carry_height_m"]),
            max_low_travel=float(judge["max_low_travel_m"]),
            hold_time=float(judge["hold_time_s"]),
            time_limit=float(judge["time_limit_s"]),
            rest_height_tolerance=float(judge["rest_height_tolerance_m"]),
            rest_speed=float(judge["rest_speed_mps"]),
            upright_cosine=float(judge["upright_cosine"]),
            workspace_low_xy=np.asarray([workspace["cube_x"][0], workspace["cube_y"][0]]),
            workspace_high_xy=np.asarray([workspace["cube_x"][1], workspace["cube_y"][1]]),
            fall_depth=float(judge["fall_depth_m"]),
        )


@dataclass
class JudgeSnapshot:
    time: float                     # 물리 시간 (s)
    cube_corners: np.ndarray        # (8, 3) base_link
    cube_rotation: np.ndarray       # (3, 3) base_link
    cube_speed: float               # m/s
    cube_pinched: bool              # 두 jaw가 모두 큐브와 접촉 (시뮬레이션 판정용)
    robot_cube_contact: bool        # 로봇 어느 부분이든 큐브와 접촉
    gripper_fully_open: bool        # 열기 명령 + 관절이 열림 각도에 도달


@dataclass
class JudgeResult:
    success: bool = False
    failure: bool = False
    timeout: bool = False
    reason: str = Reason.RUNNING
    stage: int = Stage.START
    grasped: bool = False
    lifted: bool = False            # 이번 회차에 '잡은 채로 들어 올림'이 있었는가 (래치)
    carried: bool = False           # 들어 올린 채로 목표 위까지 운반했는가 (래치)
    in_goal: bool = False           # 밑면 4꼭짓점이 모두 목표 정사각형 안
    goal_overrun_mm: float = 0.0
    first_goal_exit_s: float | None = None
    released: bool = False
    resting: bool = False
    hold_time: float = 0.0
    bottom_height: float = 0.0      # 큐브 최저점의 작업면 위 높이 (m)
    low_travel_mm: float = 0.0      # 운반 인정 전 낮은 높이에서 로봇과 닿은 채 움직인 수평 거리 (누적)

    def as_dict(self) -> dict:
        return dict(vars(self))


class PickPlaceJudge:
    def __init__(self, config: JudgeConfig) -> None:
        self.cfg = config
        self.drag_limit_scale = 1.0     # 학습 초기에만 키운다 (train.py). 평가는 항상 1
        self.reset()

    def reset(self, time_limit: float | None = None, hold_time: float | None = None) -> None:
        """time_limit, hold_time: 커리큘럼 회차의 짧은 제한·유지 시간 (None이면 공식 30 s, 2 s)."""
        self._lifted = False
        self._carried = False
        self._stage = Stage.START
        self._hold_started: float | None = None
        self._low_travel = 0.0
        self._previous_center_xy: np.ndarray | None = None
        self._done = False
        self._time_limit = self.cfg.time_limit if time_limit is None else float(time_limit)
        self._hold_time = self.cfg.hold_time if hold_time is None else float(hold_time)
        self.result = JudgeResult()

    def preset(self, *, lifted: bool, carried: bool) -> None:
        """커리큘럼 시작 상태 전용: 이미 집어 들었거나(lifted) 목표 위까지 운반한(carried) 회차.

        공식 평가는 이 함수를 쓰지 않는다. 성공 판정 조건 자체는 바꾸지 않는다.
        """
        if carried and not lifted:
            raise ValueError("carried requires lifted")
        self._lifted = bool(lifted)
        self._carried = bool(carried)
        self._stage = Stage.CARRIED_TO_GOAL if carried else (Stage.LIFTED if lifted else Stage.START)

    # ------------------------------------------------------------- geometry
    def bottom_corners(self, corners: np.ndarray) -> np.ndarray:
        return corners[np.argsort(corners[:, 2])[:4]]

    def inside_goal(self, points_xy: np.ndarray) -> bool:
        offset = np.abs(np.asarray(points_xy)[:, :2] - self.cfg.goal_center_xy)
        return bool(np.all(offset <= self.cfg.goal_half_size))

    def center_over_goal(self, corners: np.ndarray) -> bool:
        center = corners.mean(axis=0)[None, :2]
        return self.inside_goal(center)

    # ------------------------------------------------------------- update
    def update(self, snap: JudgeSnapshot) -> JudgeResult:
        if self._done:
            return self.result
        cfg = self.cfg
        corners = np.asarray(snap.cube_corners)
        bottom_height = float(corners[:, 2].min() - cfg.surface_z)
        center_xy = corners.mean(axis=0)[:2]

        grasped = bool(snap.cube_pinched)
        if (self._previous_center_xy is not None and not self._carried and snap.robot_cube_contact
                and bottom_height < cfg.carry_height):
            self._low_travel += float(np.linalg.norm(center_xy - self._previous_center_xy))
        self._previous_center_xy = center_xy.copy()
        if grasped and bottom_height >= cfg.lift_height:
            self._lifted = True
        if self._lifted and grasped and bottom_height >= cfg.carry_height and self.center_over_goal(corners):
            self._carried = True

        footprint = self.bottom_corners(corners)[:, :2]
        edge_offset = float(np.max(np.abs(footprint - cfg.goal_center_xy)))
        in_goal = edge_offset <= cfg.goal_half_size
        goal_overrun_mm = 1000 * max(0., edge_offset - cfg.goal_half_size)
        first_exit = self.result.first_goal_exit_s
        if first_exit is None and self.result.in_goal and not in_goal:
            first_exit = float(snap.time)
        released = bool(snap.gripper_fully_open and not snap.robot_cube_contact)
        upright = float(np.max(np.abs(np.asarray(snap.cube_rotation)[2, :]))) >= cfg.upright_cosine
        resting = bool(bottom_height <= cfg.rest_height_tolerance
                       and snap.cube_speed <= cfg.rest_speed and upright)

        holding = self._lifted and self._carried and in_goal and released and resting
        if holding:
            if self._hold_started is None:
                self._hold_started = snap.time
            hold_time = snap.time - self._hold_started
        else:
            self._hold_started = None
            hold_time = 0.0

        stage = Stage.START
        if grasped or self._lifted:
            stage = Stage.GRASPED
        if self._lifted:
            stage = Stage.LIFTED
        if self._carried:
            stage = Stage.CARRIED_TO_GOAL
        if holding:
            stage = Stage.RELEASED_IN_GOAL
        self._stage = Stage(max(self._stage, stage))

        success = holding and hold_time >= self._hold_time - 1.0e-9
        failure, reason = False, Reason.RUNNING
        if success:
            reason = Reason.SUCCESS
            self._stage = Stage.SUCCESS
        elif np.any(center_xy < cfg.workspace_low_xy) or np.any(center_xy > cfg.workspace_high_xy):
            failure, reason = True, Reason.CUBE_OUT_OF_WORKSPACE
        elif bottom_height < -cfg.fall_depth:
            failure, reason = True, Reason.CUBE_FELL
        elif self._low_travel > cfg.max_low_travel * self.drag_limit_scale:
            failure, reason = True, Reason.CUBE_DRAGGED
        timeout = (not success and not failure) and snap.time >= self._time_limit - 1.0e-9
        if timeout:
            reason = Reason.TIMEOUT

        self._done = success or failure or timeout
        self.result = JudgeResult(
            success=success, failure=failure, timeout=timeout, reason=reason,
            stage=int(self._stage), grasped=grasped, lifted=self._lifted, carried=self._carried,
            goal_overrun_mm=goal_overrun_mm, first_goal_exit_s=first_exit,
            in_goal=in_goal, released=released, resting=resting,
            hold_time=float(hold_time), bottom_height=bottom_height, low_travel_mm=1000 * self._low_travel,
        )
        return self.result
