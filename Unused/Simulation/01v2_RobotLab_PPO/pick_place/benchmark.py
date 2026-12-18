"""Evaluate a frozen policy with simultaneous camera, mass and friction perturbations."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import mkdtemp

import mujoco as mj
import numpy as np
import torch
from .env import PickPlaceEnv
from .evaluate import run_episode, load_policy
from .perception import SimTopCameraDetector, CubeDetection

class Sensor:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 700000)
        self.bias = self.rng.uniform(-.003, .003, size=2)

    def position(self, xyz):
        xyz[:2] += self.bias + self.rng.normal(0., .001, size=2)
        return xyz

    def yaw(self, yaw):
        return yaw + self.rng.normal(0., np.deg2rad(3.))


class CombinedPhysics:
    def __init__(self, model, data, body):
        self.model = model
        self.data = data
        self.body = body
        self.mass = model.body_mass[body]
        self.inertia = model.body_inertia[body].copy()
        self.friction = model.geom_friction[:, 0].copy()

    def apply(self, seed):
        rng = np.random.default_rng(seed + 800000)
        mass = rng.uniform(.7, 1.3)
        friction = rng.uniform(.65, .90)
        self.model.body_mass[self.body] = self.mass * mass
        self.model.body_inertia[self.body] = self.inertia * mass
        self.model.geom_friction[:, 0] = self.friction * friction
        mj.mj_setConst(self.model, self.data)
        return mass, friction


class CombinedDetector(SimTopCameraDetector):
    def _noisy(self, now):
        detection = super()._noisy(now)
        return CubeDetection(now, self.sensor.position(detection.xy.copy()), self.sensor.yaw(detection.yaw))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=320, help="number of seeds (default: 320, quick check: 10)")
    parser.add_argument("--start-seed", type=int, default=1700000)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--sag", type=float, default=0.0)
    parser.add_argument("--delay", type=int, default=0)
    args = parser.parse_args()
    if args.trials < 1 or args.start_seed < 0:
        parser.error("--trials must be positive and --start-seed nonnegative")
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    detector = CombinedDetector(env.scene, env.perception_config)
    env.detector = detector
    if env.perception_config.mode != "realistic":
        parser.error("combined benchmark requires realistic perception")
    args.scripted = False
    env.set_fixed_dynamics(sag_rad_per_nm=args.sag, command_delay_steps=args.delay)
    policy, _, _ = load_policy(args, env)
    physics = CombinedPhysics(env.scene.model, env.scene.data, env.scene.cube_body)
    root = Path("outputs/combined")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run_", dir=root))
    print(f"Policy: {args.policy.resolve()} | CSV: {output / 'trials.csv'}", flush=True)
    wins = 0
    with (output / "trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["seed", "mass_factor", "friction_factor", "success", "reason"])
        writer.writeheader()
        for index in range(args.trials):
            seed = args.start_seed + index
            mass, friction = physics.apply(seed)
            detector.sensor = Sensor(seed)
            row = run_episode(env, policy, seed)
            reason = row["termination_reason"]
            wins += int(row["success"])
            done = index + 1
            writer.writerow(dict(seed=seed, mass_factor=mass, friction_factor=friction,
                                 success=row["success"], reason=reason))
            stream.flush()
            print(f"[{done}/{args.trials}] seed={seed} {reason} | 성공 {wins}/{done} ({wins/done:.1%})", flush=True)
    print(f"복합 시험 최종 성공 {wins}/{args.trials} ({wins/args.trials:.1%})", flush=True)
    env.close()


if __name__ == "__main__":
    main()
