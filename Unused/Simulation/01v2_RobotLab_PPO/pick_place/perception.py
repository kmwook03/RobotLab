"""Cube perception: what the policy is allowed to know about the cube.

정책은 큐브의 실제 상태를 보지 않는다 (판정·보상만 실제 상태를 쓴다). 큐브 관측은 두 단계를 거친다.

    detector     센서 -> CubeDetection (base_link xy, yaw) 또는 None (검출 실패·가려짐)
                   - 시뮬레이션: SimTopCameraDetector (실제 상태 + 촬영 주기·지연·노이즈·가려짐)
                   - 실물: 탑 카메라 YOLO-OBB + 작업면 homography를 같은 detect(now) 형식으로 구현
    CubeTracker  검출 + 파지 추정 + grasp point -> 정책용 큐브 추정 CubeEstimate
                   시뮬레이션과 실물이 같은 코드를 쓴다.

높이 규칙 — 위에서 찍는 카메라로는 큐브 높이를 알 수 없으므로:
    - 잡고 있지 않으면 큐브는 작업면 위에 놓여 있다고 본다 (z = 작업면 + 반폭)
    - 잡고 있으면 잡는 순간의 손-큐브 오프셋을 유지한 채 grasp point를 따라간다
    - 놓으면 그 자리 작업면 위로 내려놓였다고 보고, 다음 검출이 오면 검출값으로 바꾼다
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import mujoco
import numpy as np

from .scene import Scene, object_id


@dataclass(frozen=True)
class CubeDetection:
    time: float             # 촬영 시각 (s). 지연이 있으면 받은 시각보다 이르다.
    xy: np.ndarray          # base_link (m)
    yaw: float              # rad, 90도 대칭이라 값 자체보다 4*yaw가 의미 있음


class CubeDetector(Protocol):
    def detect(self, now: float) -> Optional[CubeDetection]:
        """이번 제어 step에 새로 도착한 검출 (없으면 None)."""


@dataclass
class CubeEstimate:
    xyz: np.ndarray         # base_link (m)
    yaw: float
    visible: bool           # 이번 step에 새 검출이 도착했는가
    held: bool              # 파지 추정 (그리퍼 부하)
    age: float              # 마지막 검출의 촬영 시각 이후 경과 시간 (s)

    def as_dict(self) -> dict:
        return {"xyz": self.xyz.copy(), "yaw": float(self.yaw), "visible": bool(self.visible),
                "held": bool(self.held), "age": float(self.age)}


@dataclass
class PerceptionConfig:
    mode: str                   # "realistic" | "ideal" (ideal = 실제 상태를 그대로, 디버깅용)
    camera: str
    period_s: float
    latency_s: float
    xy_noise_m: float
    yaw_noise_rad: float
    xy_bias_m: float
    dropout: float
    occlusion_grid: int                         # 큐브 윗면을 n x n 격자 점으로 나눠 광선을 쏜다
    min_visible_fraction: float                 # 보이는 격자 점 비율이 이보다 작으면 가려짐 (회차마다 env가 바꾼다)
    age_scale_s: float
    camera_position_m: Optional[np.ndarray] = None   # 가림 광선의 시작점 (base_link). None이면 장면의 camera 위치
    # 그리퍼가 큐브 바로 옆·위에 낮게 있으면 기하적으로 보여도 추가로 놓칠 확률 (실물 색상 분할·YOLO 실패)
    near_gripper_dropout: float = 0.0
    near_gripper_radius_m: float = 0.02            # grasp point와 큐브 중심의 수평 거리
    near_gripper_height_m: float = 0.03            # grasp point가 큐브 중심보다 이만큼 높은 곳 아래

    @classmethod
    def from_config(cls, task: dict) -> "PerceptionConfig":
        p = task["perception"]
        mode = str(p["mode"])
        if mode not in ("realistic", "ideal"):
            raise ValueError(f"perception.mode must be 'realistic' or 'ideal', got {mode!r}")
        return cls(
            mode=mode,
            camera=str(p["camera"]),
            period_s=float(p["period_s"]),
            latency_s=float(p["latency_s"]),
            xy_noise_m=float(p["xy_noise_m"]),
            yaw_noise_rad=float(p["yaw_noise_rad"]),
            xy_bias_m=float(p["xy_bias_m"]),
            dropout=float(p["dropout"]),
            occlusion_grid=int(p["occlusion_grid"]),
            min_visible_fraction=float(p["min_visible_fraction"]),
            age_scale_s=float(p["age_scale_s"]),
            camera_position_m=(None if p.get("camera_position_m") is None
                               else np.asarray(p["camera_position_m"], dtype=np.float64)),
            near_gripper_dropout=float(p.get("near_gripper_dropout", 0.0)),
            near_gripper_radius_m=float(p.get("near_gripper_radius_m", 0.02)),
            near_gripper_height_m=float(p.get("near_gripper_height_m", 0.03)),
        )


@dataclass
class _Frame:
    time: float
    detection: Optional[CubeDetection]


class SimTopCameraDetector:
    """Top camera model: periodic capture, latency, noise, per-episode bias, dropout, occlusion.

    가려짐은 카메라 위치에서 큐브 윗면의 n x n 격자 점(각 칸의 중심)으로 광선을 쏘아, 큐브에 먼저 닿는
    점의 비율이 min_visible_fraction보다 작으면 검출 실패로 본다. 실물 검출기는 YOLO Box 안의 큐브 색이
    일정 넓이 이상 보여야 하므로, 그리퍼가 윗면 일부만 덮어도 놓친다 (2026-12-18 실물 bag 재생: 예전 규칙인
    '5점 중 3점'은 실물이 놓친 상태의 96%를 보인다고 판정했다). 광선 시작점은 camera_position_m (회차마다
    env가 무작위로 바꾼다)이고, 없으면 장면의 카메라 위치다.

    기하적으로 보여도 grasp point가 큐브 가까이 낮게 있으면 near_gripper_dropout 확률로 더 놓친다 (같은 bag에서
    그 영역의 실물 검출률 0.60, 나머지 0.92~1.0). grasp_point는 env가 controller.grasp_point를 넣는다.
    """

    def __init__(self, scene: Scene, config: PerceptionConfig) -> None:
        self.scene = scene
        self.cfg = config
        self.camera = object_id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, config.camera)
        self._geom_hit = np.zeros(1, dtype=np.int32)
        self._pending: deque[_Frame] = deque()
        self._rng = np.random.default_rng(0)
        self._bias = np.zeros(2)
        self._next_capture = 0.0
        self.grasp_point: Optional[Callable[[], np.ndarray]] = None

    def reset(self, rng: np.random.Generator) -> CubeDetection:
        """Start an episode; returns the first (noisy) detection, assumed available at t=0."""
        self._rng = rng
        self._bias = rng.normal(0.0, self.cfg.xy_bias_m, 2) if self.cfg.xy_bias_m > 0 else np.zeros(2)
        self._pending.clear()
        now = float(self.scene.data.time)
        self._next_capture = now + self.cfg.period_s
        return self._noisy(now)

    def camera_origin(self) -> np.ndarray:
        """가림 광선의 시작점 (world)."""
        if self.cfg.camera_position_m is None:
            return self.scene.data.cam_xpos[self.camera].copy()
        return self.scene.to_world(self.cfg.camera_position_m)

    def _top_grid(self) -> list[np.ndarray]:
        """큐브 윗면 n x n 격자 점 (base_link). 가운데 점부터 바깥쪽 순서 (일찍 끝낼 때 대표성이 있도록)."""
        corners = self.scene.cube_corners()
        top = corners[np.argsort(corners[:, 2])[-4:]]
        center = top.mean(axis=0)
        top = top[np.argsort(np.arctan2(top[:, 1] - center[1], top[:, 0] - center[0]))]
        e1, e2 = top[1] - top[0], top[3] - top[0]
        n = self.cfg.occlusion_grid
        uv = [((i + 0.5) / n, (j + 0.5) / n) for i in range(n) for j in range(n)]
        uv.sort(key=lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2)
        return [top[0] + u * e1 + v * e2 for u, v in uv]

    def _ray_hits_cube(self, origin: np.ndarray, point_base: np.ndarray) -> bool:
        s = self.scene
        target = s.to_world(point_base)
        distance = mujoco.mj_ray(s.model, s.data, origin, target - origin, None, 1, -1, self._geom_hit)
        return distance >= 0 and int(self._geom_hit[0]) == s.cube_geom

    def _gripper_near_cube(self) -> bool:
        if self.grasp_point is None:
            return False
        grasp, cube = np.asarray(self.grasp_point()), self.scene.cube_position()
        return bool(np.linalg.norm(grasp[:2] - cube[:2]) < self.cfg.near_gripper_radius_m
                    and grasp[2] - cube[2] < self.cfg.near_gripper_height_m)

    def visible_fraction(self) -> float:
        """카메라에서 보이는 윗면 격자 점의 비율 (0~1)."""
        origin = self.camera_origin()
        points = self._top_grid()
        return sum(self._ray_hits_cube(origin, p) for p in points) / len(points)

    def is_visible(self) -> bool:
        """visible_fraction() >= min_visible_fraction. 결과가 정해지면 광선 쏘기를 멈춘다."""
        origin = self.camera_origin()
        points = self._top_grid()
        need = int(np.ceil(self.cfg.min_visible_fraction * len(points) - 1.0e-9))
        seen = missed = 0
        for point in points:
            if self._ray_hits_cube(origin, point):
                seen += 1
                if seen >= need:
                    return True
            else:
                missed += 1
                if missed > len(points) - need:
                    return False
        return seen >= need

    def _noisy(self, now: float) -> CubeDetection:
        xy = self.scene.cube_position()[:2] + self._bias
        yaw = self.scene.cube_yaw()
        if self.cfg.xy_noise_m > 0:
            xy = xy + self._rng.normal(0.0, self.cfg.xy_noise_m, 2)
        if self.cfg.yaw_noise_rad > 0:
            yaw = yaw + float(self._rng.normal(0.0, self.cfg.yaw_noise_rad))
        return CubeDetection(time=now, xy=xy, yaw=float(yaw))

    def _capture(self, now: float) -> Optional[CubeDetection]:
        # 난수는 결과와 상관없이 매 촬영마다 같은 순서로 뽑는다 (seed 재현성).
        detection = self._noisy(now)
        dropped = self._rng.random() < self.cfg.dropout
        near_draw = self._rng.random()
        if not dropped and near_draw < self.cfg.near_gripper_dropout and self._gripper_near_cube():
            dropped = True
        if dropped or not self.is_visible():
            return None
        return detection

    def detect(self, now: float) -> Optional[CubeDetection]:
        while now + 1.0e-9 >= self._next_capture:
            self._pending.append(_Frame(time=now, detection=self._capture(now)))
            self._next_capture += self.cfg.period_s
        latest = None
        while self._pending and self._pending[0].time + self.cfg.latency_s <= now + 1.0e-9:
            frame = self._pending.popleft()
            if frame.detection is not None:
                latest = frame.detection
        return latest


class CubeTracker:
    """Fuses camera detections, the grasp estimate and the grasp point (sim and real alike)."""

    def __init__(self, surface_z: float, half_size: float) -> None:
        self.rest_z = float(surface_z + half_size)
        self.reset(CubeDetection(time=0.0, xy=np.zeros(2), yaw=0.0))

    def reset(self, detection: CubeDetection) -> CubeEstimate:
        self._xyz = np.asarray([detection.xy[0], detection.xy[1], self.rest_z], dtype=np.float64)
        self._yaw = float(detection.yaw)
        self._held = False
        self._offset = np.zeros(3)
        self._last_detection_time = float(detection.time)
        self.estimate = CubeEstimate(self._xyz.copy(), self._yaw, True, False, 0.0)
        return self.estimate

    def reset_held(self, xyz: np.ndarray, yaw: float, grasp_point: np.ndarray, time: float) -> CubeEstimate:
        """커리큘럼 전용: 이미 쥔 채 시작하는 회차. xyz는 '잡을 때 추정했던' 큐브 위치
        (실제 위치 + 인식 오차)로 넘긴다. 이후에는 일반 회차와 같이 grasp point를 따라간다."""
        self._xyz = np.asarray(xyz, dtype=np.float64).copy()
        self._yaw = float(yaw)
        self._held = True
        self._offset = self._xyz - np.asarray(grasp_point, dtype=np.float64)
        self._last_detection_time = float(time)
        self.estimate = CubeEstimate(self._xyz.copy(), self._yaw, False, True, 0.0)
        return self.estimate

    def update(self, now: float, detection: Optional[CubeDetection], held: bool,
               grasp_point: np.ndarray) -> CubeEstimate:
        grasp_point = np.asarray(grasp_point, dtype=np.float64)
        if held and not self._held:
            self._offset = self._xyz - grasp_point          # 잡는 순간의 손-큐브 오프셋
        if held:
            self._xyz = grasp_point + self._offset
        else:
            if self._held:                                   # 방금 놓음: 그 자리 작업면 위
                self._xyz = np.asarray([self._xyz[0], self._xyz[1], self.rest_z])
            if detection is not None:
                self._xyz = np.asarray([detection.xy[0], detection.xy[1], self.rest_z], dtype=np.float64)
                self._yaw = float(detection.yaw)
        if detection is not None:
            self._last_detection_time = max(self._last_detection_time, float(detection.time))
        self._held = bool(held)
        self.estimate = CubeEstimate(
            xyz=self._xyz.copy(), yaw=self._yaw, visible=detection is not None, held=self._held,
            age=max(0.0, float(now) - self._last_detection_time),
        )
        return self.estimate
