"""Check the field inference interface against the MuJoCo policy on the same sensor frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .env import PickPlaceEnv
from .evaluate import seeds_from_args
from .field_policy import FieldPolicy
from .planar_calibration import PlanarCalibration
from .fused_tracker import configure_observer
from .sensor_history import HistoryActor


class RecordedDetector:
    def __init__(self, detector):
        self.detector = detector
        self.last = None

    def reset(self, rng):
        self.last = self.detector.reset(rng)
        return self.last

    def detect(self, now):
        self.last = self.detector.detect(now)
        return self.last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calibrated-inputs", action="store_true",
                        help="Inject a known camera transform and recover it from independent board landmarks")
    args = parser.parse_args()
    seeds = seeds_from_args(args.seeds)
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    transform = correction = None
    if args.calibrated_inputs:
        transform = PlanarCalibration(np.deg2rad(1.5), (.006, -.002))
        board = np.array([[.270, -.060], [.270, .060], [.390, -.060], [.390, .060]])
        correction = PlanarCalibration.fit(transform.position(board), board)

    def observed(frame):
        return transform.detection(frame) if transform is not None and frame is not None else frame

    field = FieldPolicy(args.policy, surface_z_m=env.scene.surface_z, planar_calibration=correction)
    reference = HistoryActor(field.model)
    configure_observer(env, getattr(field.model, "observer_settings", None))
    camera = RecordedDetector(env.detector)
    env.detector = camera
    steps = wins = 0
    max_error = 0.
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            field.reset(observed(camera.last))
            reference.reset()
            previous = np.zeros(4)
            while True:
                action = field.infer(
                    time_s=float(env.scene.data.time), detection=observed(camera.last),
                    joint_rad=env.scene.joint_positions(), grasp_point_m=env.controller.grasp_point(),
                    opening=env.controller.gripper_opening(), held=env.controller.grasp_estimate(),
                    previous_action=previous,
                )
                expected = reference(observation)
                error = float(np.max(np.abs(action-expected)))
                max_error = max(error, max_error)
                if not np.isfinite(error) or error > (1e-6 if args.calibrated_inputs else 0.):
                    raise AssertionError(f"Sensor interface produced a different action at seed {seed}, step {steps}")
                previous = expected.copy()
                observation, _, done, timeout, info = env.step(expected)
                steps += 1
                if done or timeout:
                    wins += int(info["is_success"])
                    break
    finally:
        env.close()
    report = {"policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(), "seeds": seeds,
              "checked_steps": steps, "max_action_error": max_error, "successes": wins,
              "calibrated_inputs": args.calibrated_inputs, "physical_hardware": False}
    if max_error == 0.:
        report["steps_with_identical_actions"] = steps
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))
    print(f"Compared {steps} control steps. Maximum action error {max_error:.3g}. Simulation success {wins}/{len(seeds)}.")


if __name__ == "__main__":
    main()
