"""Compare policies with a fixed camera-to-base calibration error during each simulated trial."""
import argparse
import csv
import gzip
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .benchmark import CombinedDetector, CombinedPhysics, Sensor
from .env import PickPlaceEnv
from .evaluate import run_episode
from .fused_tracker import configure_observer
from .sensor_history import HistoryActor
from .planar_calibration import PlanarCalibration


class MiscalibratedSensor(Sensor):
    def __init__(self, seed, offset_mm, rotation_deg, setup_seed=None):
        super().__init__(seed)
        rng = np.random.default_rng((seed if setup_seed is None else setup_seed) + 14507)
        angle = rng.uniform(-np.pi, np.pi)
        self.shift = offset_mm / 1000 * np.array([np.cos(angle), np.sin(angle)])
        self.angle = np.deg2rad(rotation_deg) * rng.choice([-1, 1])
        c, s = np.cos(self.angle), np.sin(self.angle)
        self.rotation = np.array([[c, -s], [s, c]])
        self.anchor = np.array([0.270, 0.0])
        self.calibration = None

    def use_measured_landmarks(self, seed):
        # Known board marks are independent observations taken before the pick trial.
        # The same setup transform affects the marks and cube. Detector noise is separate.
        marks = np.array([[.270,-.060],[.270,.060],[.390,-.060],[.390,.060],[.33,0.],[.36,.03]])
        rng = np.random.default_rng(seed + 817002)
        projected = self.anchor + (marks-self.anchor) @ self.rotation.T + self.shift
        observed = projected + rng.normal(0., .001, size=marks.shape)
        self.calibration = PlanarCalibration.fit(observed[:4], marks[:4])
        return 1000*np.linalg.norm(self.calibration.position(observed[4:])-marks[4:],axis=1).mean()

    def position(self, xy):
        noisy = super().position(xy)
        measured = self.anchor + self.rotation @ (noisy - self.anchor) + self.shift
        return measured if self.calibration is None else self.calibration.position(measured)

    def yaw(self, yaw):
        angle = super().yaw(yaw) + self.angle
        return angle if self.calibration is None else angle + self.calibration.angle_rad


def run_batch(args):
    policy, offset, angle, seeds, landmarks, setup_seed = args
    env = PickPlaceEnv()
    try:
        model = SAC.load(policy, device="cpu")
        configure_observer(env, getattr(model, "observer_settings", None))
        actor = HistoryActor(model)
        env.detector = CombinedDetector(env.scene, env.perception_config)
        physics = CombinedPhysics(env.scene.model, env.scene.data, env.scene.cube_body)
        rows = []
        installation_cal = None
        check_error = None
        if landmarks and setup_seed is not None:
            installation = MiscalibratedSensor(setup_seed, offset, angle, setup_seed)
            check_error = installation.use_measured_landmarks(setup_seed)
            installation_cal = installation.calibration
        for seed in seeds:
            mass, friction = physics.apply(seed)
            sensor = MiscalibratedSensor(seed, offset, angle, setup_seed)
            if setup_seed is None and landmarks:
                check_error = sensor.use_measured_landmarks(seed)
            elif installation_cal is not None:
                sensor.calibration = installation_cal
            env.detector.sensor = sensor
            row = run_episode(env, actor, seed, on_reset=actor.reset)
            row.update(mass_factor=mass, friction_factor=friction, extra_x_m=sensor.shift[0],
                       extra_y_m=sensor.shift[1], extra_yaw_rad=sensor.angle)
            if setup_seed is not None:
                row['installation_seed'] = setup_seed
            if landmarks:
                row['mean_check_landmark_error_mm'] = check_error
            rows.append(row)
        return rows
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=1483000000)
    parser.add_argument("--trials", type=int, default=320)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--landmark-check", action="store_true",
                        help="Test the current policy with four noisy calibration marks and two held-out marks")
    parser.add_argument("--installation-check", action="store_true",
                        help="Compare one fixed calibration per installation across 40 cube placements")
    args = parser.parse_args()
    if args.landmark_check and args.installation_check:
        parser.error("Choose one landmark evaluation protocol")
    if min(args.workers, args.trials) < 1 or args.start_seed < 0:
        parser.error("Positive worker and trial counts and a nonnegative seed are required")
    args.out.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.start_seed, args.start_seed + args.trials))
    torch.set_num_threads(1)
    summary = {}
    with get_context("fork").Pool(args.workers) as pool:
        profiles = ((6., 1.5),) if args.landmark_check or args.installation_check else ((0., 0.), (6., 1.5))
        for mm, degrees in profiles:
            profile = "reference" if mm == 0. else "miscalibrated"
            policies = (("calibrated", args.candidate),) if args.landmark_check else (
                ("prior", args.baseline), ("current", args.candidate))
            if args.installation_check:
                policies = (("raw",args.candidate), ("calibrated",args.candidate))
            for label, policy in policies:
                chunk = 40 if args.installation_check else 32
                jobs = [(policy, mm, degrees, seeds[i:i + chunk], label == "calibrated",
                         args.start_seed + i if args.installation_check else None)
                        for i in range(0, len(seeds), chunk)]
                rows = sorted((r for group in pool.imap_unordered(run_batch, jobs) for r in group),
                              key=lambda r: r["seed"])
                if [r["seed"] for r in rows] != seeds:
                    raise RuntimeError("The returned seeds do not match the requested trials")
                name = profile + "_" + label
                with gzip.open(args.out / (name + ".csv.gz"), "wt", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
                wins = sum(row["success"] for row in rows)
                summary[name] = dict(successes=wins, trials=len(seeds), offset_mm=mm,
                                     rotation_deg=degrees, first_seed=seeds[0],
                                     policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest())
                print(f"{name}: {wins}/{len(seeds)} ({wins/len(seeds):.1%})", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
