"""Policy observation vectors.

student (실물 배포용): 실물에서도 얻을 수 있는 값만 넣는다. 시뮬레이션의 실제 상태는 쓰지 않는다.
    - 관절각·그리퍼각     : 서보 읽기값
    - grasp point 위치    : 관절각 + 기구학 (controller.grasp_point)
    - jaw 방향            : 관절각 + 기구학 (controller.jaw_heading)
    - 큐브 xyz·yaw        : perception.CubeTracker 추정값 (탑 카메라 검출 + 높이 규칙)
    - 마지막 검출 후 시간 : 추정값이 얼마나 오래됐는지 (가려짐·검출 실패 동안 증가)
    - 파지 추정           : 그리퍼 서보 부하 (controller.grasp_estimate)

teacher (시뮬레이션 학습 전용): student 관측 뒤에 특권 정보를 덧붙인다.
    실제 큐브 위치·yaw·속도, 두 jaw 접촉(파지), 큐브-작업면 접촉, 판정 래치(들어 올림·운반), 밑면 높이.
    teacher는 실물에 올리지 않는다. 학생은 DAgger로 teacher 행동을 배운 뒤 student 관측만으로 SAC 미세조정한다.

학생 관측 이력 (history)
    학생 정책은 최근 history개의 학생 관측을 이어 붙여 볼 수 있다 (오래된 것 -> 최신, 회차 시작 때 첫 관측으로 채움).
    history=1이면 기존 29차원과 같다. 정책 파일에 student_history로 저장되고 평가·실물 실행이 그 값을 따른다.
    도입 이유 (2026-12-09): 학생은 선생이 보는 jaw 접촉·판정 래치 대신 3 step 늦게 바뀌는 서보 부하 파지 추정만
    보고, DAgger·미세조정 모두 약 45%에서 정체했다. 몇 step의 그리퍼 열림·관절 변화로 파지 여부를 더 빨리
    추정할 수 있게 한다.
"""

from __future__ import annotations

from collections import deque

from gymnasium import spaces
import numpy as np


ACTION_SIZE = 5

STUDENT_GROUP_SIZES = {
    "joint_positions": 6,           # pan, lift, elbow, wrist_flex, wrist_roll, gripper
    "grasp_point_xyz": 3,
    "gripper_opening": 1,
    "cube_xyz": 3,
    "cube_yaw_sin_cos_4x": 2,       # 90도 대칭이므로 4*yaw
    "cube_yaw_relative_sin_cos_4x": 2,   # 4*(큐브 yaw - jaw 닫힘축 방향): jaw 정렬 오차
    "cube_minus_grasp_point": 3,
    "goal_minus_cube_xy": 2,
    "cube_estimate_age": 1,         # 마지막 검출 후 경과 시간 (0 -> -1, age_scale 이상 -> 1)
    "grasp_estimate": 1,
    "previous_action": ACTION_SIZE,
}
PRIVILEGED_GROUP_SIZES = {
    "true_cube_xyz": 3,
    "true_cube_minus_grasp_point": 3,
    "true_cube_yaw_relative_sin_cos_4x": 2,
    "true_cube_velocity": 3,
    "cube_pinched": 1,
    "cube_on_floor": 1,
    "judge_lifted": 1,
    "judge_carried": 1,
    "cube_bottom_height": 1,
}
STUDENT_SIZE = sum(STUDENT_GROUP_SIZES.values())
PRIVILEGED_SIZE = sum(PRIVILEGED_GROUP_SIZES.values())
TEACHER_SIZE = STUDENT_SIZE + PRIVILEGED_SIZE
# asymmetric: [학생 관측 history개 | 특권 정보] — 비대칭 actor-critic 학습 전용 (asymmetric.py)
OBSERVATION_MODES = ("student", "teacher", "asymmetric")

RELATIVE_SCALE_M = 0.10     # 상대 위치 정규화 (10 cm -> 1.0)
GOAL_SCALE_M = 0.20
VELOCITY_SCALE_MPS = 0.20
HEIGHT_SCALE_M = 0.05


def _sin_cos_4x(angle: float) -> list[float]:
    return [float(np.sin(4.0 * angle)), float(np.cos(4.0 * angle))]


def check_history(history: int) -> int:
    history = int(history)
    if history < 1:
        raise ValueError(f"student history must be >= 1, got {history}")
    return history


class StudentHistory:
    """최근 length개의 학생 관측을 이어 붙인 벡터 (오래된 것 -> 최신)."""

    def __init__(self, length: int = 1) -> None:
        self.length = check_history(length)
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
        return np.concatenate(self._frames).astype(np.float32)


class ObservationBuilder:
    def __init__(self, joint_ranges: np.ndarray, workspace: dict, goal_center_xy: np.ndarray,
                 age_scale_s: float = 1.0) -> None:
        self.age_scale_s = float(age_scale_s)
        self.joint_ranges = np.asarray(joint_ranges, dtype=np.float64)
        self.point_low = np.asarray([workspace[a][0] for a in ("eef_x", "eef_y", "eef_z")])
        self.point_high = np.asarray([workspace[a][1] for a in ("eef_x", "eef_y", "eef_z")])
        self.goal_center_xy = np.asarray(goal_center_xy, dtype=np.float64)

    @staticmethod
    def space(mode: str, history: int = 1) -> spaces.Box:
        if mode not in OBSERVATION_MODES:
            raise ValueError(f"observation mode must be one of {OBSERVATION_MODES}, got {mode!r}")
        if mode == "teacher":
            size = TEACHER_SIZE
        else:
            size = STUDENT_SIZE * check_history(history) + (PRIVILEGED_SIZE if mode == "asymmetric" else 0)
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

    def build_student(
        self,
        *,
        joint_qpos: np.ndarray,
        grasp_point: np.ndarray,
        jaw_heading: float,
        gripper_opening: float,
        cube_xyz: np.ndarray,
        cube_yaw: float,
        cube_estimate_age: float,
        grasp_estimate: bool,
        previous_action: np.ndarray,
    ) -> np.ndarray:
        cube_xyz = np.asarray(cube_xyz, dtype=np.float64)
        grasp_point = np.asarray(grasp_point, dtype=np.float64)
        vector = np.concatenate((
            self._normalize(joint_qpos, self.joint_ranges[:, 0], self.joint_ranges[:, 1]),
            self._normalize(grasp_point, self.point_low, self.point_high),
            [2.0 * gripper_opening - 1.0],
            self._normalize(cube_xyz, self.point_low, self.point_high),
            _sin_cos_4x(cube_yaw),
            _sin_cos_4x(cube_yaw - jaw_heading),
            (cube_xyz - grasp_point) / RELATIVE_SCALE_M,
            (self.goal_center_xy - cube_xyz[:2]) / GOAL_SCALE_M,
            [2.0 * min(max(cube_estimate_age, 0.0) / self.age_scale_s, 1.0) - 1.0],
            [1.0 if grasp_estimate else -1.0],
            np.asarray(previous_action, dtype=np.float64),
        ))
        return self._finish(vector, STUDENT_SIZE)

    def build_privileged(
        self,
        *,
        grasp_point: np.ndarray,
        jaw_heading: float,
        true_cube_xyz: np.ndarray,
        true_cube_yaw: float,
        true_cube_velocity: np.ndarray,
        cube_pinched: bool,
        cube_on_floor: bool,
        lifted: bool,
        carried: bool,
        bottom_height: float,
    ) -> np.ndarray:
        true_cube_xyz = np.asarray(true_cube_xyz, dtype=np.float64)
        flag = lambda value: 1.0 if value else -1.0
        vector = np.concatenate((
            self._normalize(true_cube_xyz, self.point_low, self.point_high),
            (true_cube_xyz - np.asarray(grasp_point, dtype=np.float64)) / RELATIVE_SCALE_M,
            _sin_cos_4x(true_cube_yaw - jaw_heading),
            np.asarray(true_cube_velocity, dtype=np.float64) / VELOCITY_SCALE_MPS,
            [flag(cube_pinched), flag(cube_on_floor), flag(lifted), flag(carried)],
            [2.0 * float(bottom_height) / HEIGHT_SCALE_M - 1.0],
        ))
        return self._finish(vector, PRIVILEGED_SIZE)
