"""Policy observation vectors.

actor (배포되는 정책의 입력): 실물에서도 얻는 값만 넣는다. 최근 history개 관측을 이어 붙인다 (오래된 것 -> 최신).
    관절각, grasp point·jaw 방향(측정 관절각 + 기구학), 그리퍼 열림, 큐브 xyz·yaw 추정(탑 카메라 + 높이 규칙),
    마지막 검출 후 시간, 파지 추정, 직전 행동
    01에 없던 값: 서보 추종 오차(마지막 명령 - 측정 관절각)와 그리퍼 부하. 01 학생은 쥔 상태의 좋고 나쁨을 알 수 없어
    끌기 실패가 남았다 (01 실험 기록 14절). 둘 다 실물에서 읽을 수 있고 접촉·처짐에 따라 바뀐다.

critic (학습 전용): actor 관측 뒤에 시뮬레이션 실제 상태와 그 회차의 무작위화 값을 붙인다 (Pinto et al., 2018).
    critic은 실물에 올리지 않으므로 배포에 영향이 없다.
"""

from __future__ import annotations

from collections import deque

from gymnasium import spaces
import numpy as np


ACTION_SIZE = 5

ACTOR_GROUP_SIZES = {
    "joint_positions": 6,           # pan, lift, elbow, wrist_flex, wrist_roll, gripper
    "joint_tracking_error": 6,      # 마지막 명령 - 측정값
    "grasp_point_xyz": 3,
    "gripper_opening": 1,
    "gripper_load": 1,
    "cube_xyz": 3,
    "cube_yaw_sin_cos_4x": 2,       # 90도 대칭이므로 4*yaw
    "cube_yaw_relative_sin_cos_4x": 2,   # 4*(큐브 yaw - jaw 닫힘축 방향)
    "cube_minus_grasp_point": 3,
    "goal_minus_cube_xy": 2,
    "cube_estimate_age": 1,
    "grasp_estimate": 1,
    "previous_action": ACTION_SIZE,
}
PRIVILEGED_GROUP_SIZES = {
    "true_cube_xyz": 3,
    "true_cube_minus_grasp_point": 3,
    "true_cube_yaw_relative_sin_cos_4x": 2,
    "true_cube_velocity": 3,
    "contact_flags": 2,             # 두 jaw 접촉(파지), 큐브-작업면 접촉
    "judge_latches": 2,             # 들어 올림, 운반
    "cube_bottom_height": 1,
    "hold_progress": 1,
    "low_travel": 1,                # 끌기 실패까지 남은 정도
    "dynamics": 13,                 # 회차 무작위화 값: 질량, 마찰, 게인, 처짐, 지연, 관절 영점 오차 6, 카메라 편향 xy
}
ACTOR_SIZE = sum(ACTOR_GROUP_SIZES.values())
PRIVILEGED_SIZE = sum(PRIVILEGED_GROUP_SIZES.values())
OBSERVATION_MODES = ("actor", "asymmetric")     # asymmetric = [actor 이력 | 특권 정보]

RELATIVE_SCALE_M = 0.10
FINE_SCALE_M = 0.03         # 특권 상대 위치: mm 단위 차이가 보이게
GOAL_SCALE_M = 0.20
VELOCITY_SCALE_MPS = 0.20
HEIGHT_SCALE_M = 0.05
TRACKING_SCALE_RAD = 0.15
LOAD_SCALE_NM = 3.35        # 그리퍼 서보 힘 한계


def _sin_cos_4x(angle: float) -> list[float]:
    return [float(np.sin(4.0 * angle)), float(np.cos(4.0 * angle))]


class ObservationHistory:
    """최근 length개의 actor 관측을 이어 붙인 벡터 (오래된 것 -> 최신)."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        if self.length < 1:
            raise ValueError(f"history must be >= 1, got {length}")
        self._frames: deque = deque(maxlen=self.length)

    def reset(self, observation: np.ndarray) -> np.ndarray:
        self._frames.clear()
        self._frames.extend([np.asarray(observation, dtype=np.float32)] * self.length)
        return self.vector()

    def push(self, observation: np.ndarray) -> np.ndarray:
        if not self._frames:
            return self.reset(observation)
        self._frames.append(np.asarray(observation, dtype=np.float32))
        return self.vector()

    def vector(self) -> np.ndarray:
        return np.concatenate(self._frames)


class ObservationBuilder:
    def __init__(self, joint_ranges: np.ndarray, workspace: dict, goal_center_xy: np.ndarray,
                 age_scale_s: float = 1.0) -> None:
        self.age_scale_s = float(age_scale_s)
        self.joint_ranges = np.asarray(joint_ranges, dtype=np.float64)
        self.point_low = np.asarray([workspace[a][0] for a in ("eef_x", "eef_y", "eef_z")])
        self.point_high = np.asarray([workspace[a][1] for a in ("eef_x", "eef_y", "eef_z")])
        self.goal_center_xy = np.asarray(goal_center_xy, dtype=np.float64)

    @staticmethod
    def space(mode: str, history: int) -> spaces.Box:
        if mode not in OBSERVATION_MODES:
            raise ValueError(f"observation mode must be one of {OBSERVATION_MODES}, got {mode!r}")
        size = ACTOR_SIZE * int(history) + (PRIVILEGED_SIZE if mode == "asymmetric" else 0)
        return spaces.Box(low=-1.0, high=1.0, shape=(size,), dtype=np.float32)

    @staticmethod
    def _normalize(value, low, high) -> np.ndarray:
        return 2.0 * (np.asarray(value) - low) / np.maximum(high - low, 1.0e-9) - 1.0

    @staticmethod
    def _finish(vector: np.ndarray, size: int) -> np.ndarray:
        if vector.shape != (size,):
            raise RuntimeError(f"unexpected observation shape {vector.shape}, expected ({size},)")
        if not np.all(np.isfinite(vector)):
            raise RuntimeError("observation contains NaN or infinity")
        return np.clip(vector, -1.0, 1.0).astype(np.float32)

    def build_actor(self, *, joint_qpos, joint_command, grasp_point, jaw_heading: float, gripper_opening: float,
                    gripper_load: float, cube_xyz, cube_yaw: float, cube_estimate_age: float,
                    grasp_estimate: bool, previous_action) -> np.ndarray:
        cube_xyz = np.asarray(cube_xyz, dtype=np.float64)
        grasp_point = np.asarray(grasp_point, dtype=np.float64)
        joint_qpos = np.asarray(joint_qpos, dtype=np.float64)
        return self._finish(np.concatenate((
            self._normalize(joint_qpos, self.joint_ranges[:, 0], self.joint_ranges[:, 1]),
            (np.asarray(joint_command) - joint_qpos) / TRACKING_SCALE_RAD,
            self._normalize(grasp_point, self.point_low, self.point_high),
            [2.0 * gripper_opening - 1.0, gripper_load / LOAD_SCALE_NM],
            self._normalize(cube_xyz, self.point_low, self.point_high),
            _sin_cos_4x(cube_yaw),
            _sin_cos_4x(cube_yaw - jaw_heading),
            (cube_xyz - grasp_point) / RELATIVE_SCALE_M,
            (self.goal_center_xy - cube_xyz[:2]) / GOAL_SCALE_M,
            [2.0 * min(max(cube_estimate_age, 0.0) / self.age_scale_s, 1.0) - 1.0],
            [1.0 if grasp_estimate else -1.0],
            np.asarray(previous_action, dtype=np.float64),
        )), ACTOR_SIZE)

    def build_privileged(self, *, grasp_point, jaw_heading: float, cube_xyz, cube_yaw: float, cube_velocity,
                         cube_pinched: bool, cube_on_floor: bool, lifted: bool, carried: bool,
                         bottom_height: float, hold_progress: float, low_travel: float, dynamics) -> np.ndarray:
        cube_xyz = np.asarray(cube_xyz, dtype=np.float64)
        flags = [1.0 if v else -1.0 for v in (cube_pinched, cube_on_floor, lifted, carried)]
        return self._finish(np.concatenate((
            self._normalize(cube_xyz, self.point_low, self.point_high),
            (cube_xyz - np.asarray(grasp_point, dtype=np.float64)) / FINE_SCALE_M,
            _sin_cos_4x(cube_yaw - jaw_heading),
            np.asarray(cube_velocity, dtype=np.float64) / VELOCITY_SCALE_MPS,
            flags,
            [2.0 * float(bottom_height) / HEIGHT_SCALE_M - 1.0, 2.0 * hold_progress - 1.0, 2.0 * low_travel - 1.0],
            np.asarray(dynamics, dtype=np.float64),
        )), PRIVILEGED_SIZE)
