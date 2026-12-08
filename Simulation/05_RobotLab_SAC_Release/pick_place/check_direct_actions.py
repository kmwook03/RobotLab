"""Replay the same seeds with either pose or gripper output disabled in simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .env import PickPlaceEnv
from .evaluate import load_policy, run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    env = PickPlaceEnv()
    counts = {}
    settings = argparse.Namespace(policy=args.policy, scripted=False)
    try:
        actor, _, reset = load_policy(settings, env)
        with (args.out / "trials.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "condition", "seed", "success", "stage_reached", "termination_reason", "sim_time_s"
            ])
            writer.writeheader()
            for condition in ("full_policy", "zero_xyz", "gripper_always_open"):
                def action(obs):
                    command = actor(obs).copy()
                    if condition == "zero_xyz":
                        command[:3] = 0.0
                    elif condition == "gripper_always_open":
                        command[3] = -1.0
                    return command

                wins = 0
                for seed in range(10):
                    row = run_episode(env, action, seed, on_reset=reset)
                    writer.writerow({key: condition if key == "condition" else row[key]
                                     for key in writer.fieldnames})
                    wins += int(row["success"])
                counts[condition] = [wins, 10]
                stream.flush()
    finally:
        env.close()
    report = {"policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
              "seeds": list(range(10)), "results": counts}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    main()
