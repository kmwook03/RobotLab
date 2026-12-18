"""Run the deployed sensor fusion and SAC policy on time-stamped lab measurements."""
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
import yaml

from .fused_tracker import FusedCubeTracker
from .observation import ObservationBuilder
from .perception import CubeDetection, CubeTracker
from .sensor_history import HistoryActor


def checked_vector(value, size, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite measurements")
    return vector


def check_detection(detection):
    if detection is None or not np.isfinite(detection.time) or not np.isfinite(detection.yaw):
        raise ValueError("A finite, time-stamped cube detection is required")
    checked_vector(detection.xy, 2, "cube XY")


class FieldPolicy:
    def __init__(self, policy_path, *, surface_z_m, planar_calibration=None):
        self.planar_calibration = planar_calibration
        self.pick_x_mm = 0.0
        package = Path(__file__).resolve().parents[1]
        task = yaml.safe_load((package / "config/config.yaml").read_text(encoding="utf-8"))["task"]
        spec = json.loads((package / "config/observation.json").read_text())
        self.model = SAC.load(policy_path, device="cpu")
        self.actor = HistoryActor(self.model)
        settings = getattr(self.model, "observer_settings", None)
        if not np.isfinite(surface_z_m):
            raise ValueError("The calibrated surface height must be finite")
        geometry = (float(surface_z_m), spec["cube_half_height_m"])
        self.tracker = CubeTracker(*geometry) if settings is None else FusedCubeTracker(*geometry, **settings)
        self.builder = ObservationBuilder(
            np.asarray(spec["joint_ranges_rad"]), task["workspace"],
            task["goal"]["center_xy"], task["perception"]["age_scale_s"],
        )
        self.last_capture = None
        self.last_control = None

    def reset(self, first_detection: CubeDetection):
        self.picked = False
        check_detection(first_detection)
        if self.planar_calibration is not None:
            first_detection = self.planar_calibration.detection(first_detection)
        self.tracker.reset(first_detection)
        self.actor.reset()
        self.last_capture = first_detection.time
        self.last_control = None

    def infer(self, *, time_s, detection, joint_rad, grasp_point_m, opening, held, previous_action):
        if self.last_capture is None:
            raise RuntimeError("Call reset with a calibrated detection before the trial")
        if not np.isfinite(time_s) or time_s < self.last_capture or (
            self.last_control is not None and time_s <= self.last_control
        ):
            raise ValueError("Control times and camera exposure times must share a monotonic clock")
        joint_rad = checked_vector(joint_rad, 6, "joint_rad")
        grasp_point_m = checked_vector(grasp_point_m, 3, "grasp_point_m")
        previous_action = checked_vector(previous_action, 4, "previous_action")
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("Gripper opening must be between zero and one")
        if not isinstance(held, (bool, np.bool_)):
            raise ValueError("held must be a measured boolean grasp estimate")
        if detection is not None:
            check_detection(detection)
            if detection.time > time_s:
                raise ValueError("Invalid camera exposure time")
            if detection.time <= self.last_capture:
                detection = None
            else:
                if self.planar_calibration is not None:
                    detection = self.planar_calibration.detection(detection)
                self.last_capture = detection.time
        estimate = self.tracker.update(time_s, detection, held, grasp_point_m)
        # Experimental pre-grasp bias only. Preserve tracker and judge coordinates.
        self.picked |= bool(held)
        xyz = estimate.xyz.copy()
        if not self.picked:
            xyz[0] += self.pick_x_mm / 1000.
        observation = self.builder.build(
            joint_qpos=joint_rad,
            grasp_point=grasp_point_m,
            gripper_opening=opening,
            cube_xyz=xyz,
            cube_yaw=estimate.yaw,
            cube_estimate_age=estimate.age,
            grasp_estimate=held,
            previous_action=previous_action,
        )
        self.last_control = time_s
        return self.actor(observation)
