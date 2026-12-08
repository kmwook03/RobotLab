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
    args = parser.parse_args()
    seeds = seeds_from_args(args.seeds)
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    field = FieldPolicy(args.policy, surface_z_m=env.scene.surface_z)
    reference = HistoryActor(field.model)
    configure_observer(env, getattr(field.model, "observer_settings", None))
    camera = RecordedDetector(env.detector)
    env.detector = camera
    steps = wins = 0
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            field.reset(camera.last)
            reference.reset()
            previous = np.zeros(4)
            while True:
                action = field.infer(
                    time_s=float(env.scene.data.time), detection=camera.last,
                    joint_rad=env.scene.joint_positions(), grasp_point_m=env.controller.grasp_point(),
                    opening=env.controller.gripper_opening(), held=env.controller.grasp_estimate(),
                    previous_action=previous,
                )
                if not np.array_equal(action, reference(observation)):
                    raise AssertionError(f"Sensor interface produced a different action at seed {seed}, step {steps}")
                previous = action.copy()
                observation, _, done, timeout, info = env.step(action)
                steps += 1
                if done or timeout:
                    wins += int(info["is_success"])
                    break
    finally:
        env.close()
    report = {"policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(), "seeds": seeds,
              "steps_with_identical_actions": steps, "successes": wins, "physical_hardware": False}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2))
    print(f"Identical actions at {steps} control steps. Simulation success {wins}/{len(seeds)}.")


if __name__ == "__main__":
    main()
