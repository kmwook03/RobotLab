"""Re-evaluate archived layouts or fine-tune using separate development seeds."""

import argparse
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import torch
import search
from metrics import load_model, play, seedset, summary

GROUPS = {
    "basic": (0, 10, 0),
    "combined": (410000000, 320, 1),
    "stress": (420000000, 96, 2),
    "normal": (430000000, 320, 0),
}


def main(folder, key):
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["train", *GROUPS])
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--trials", type=int)
    args = parser.parse_args()
    if min(args.generations, args.workers, args.trials or 1) < 1 or args.trials == 0:
        parser.error("counts must be positive")
    root = folder.parents[1]
    policy = args.policy or root / "Model" / folder.name / "policies/policy_best.zip"
    digest = search.digest(policy)
    if (
        not args.policy
        and digest != search.read(root / "Doc" / folder.name / "results.json")["sha256"]
    ):
        parser.error("배포 정책 SHA-256 불일치")
    out = folder / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output", out, flush=True)
    torch.set_num_threads(1)
    if args.task == "train":
        if args.trials is not None:
            parser.error("--trials applies to evaluation only")
        search.setup(policy, out)
        family = key.split("_")[0]
        with get_context("fork").Pool(args.workers) as pool:
            for _ in range(args.generations):
                search.search(pool, family, {"G24": 1, "G25": 2}[family])
        return
    start, count, case = GROUPS[args.task]
    if args.trials and args.trials > count:
        parser.error("too many trials for selected group")
    jobs = seedset(start, args.trials or count, case)
    model, env = load_model(policy)
    rows = []
    try:
        for job in jobs:
            row = play(env, model, job)
            rows.append(row)
            print(
                row["seed"],
                row["reason"],
                sum(r["win"] for r in rows),
                "/",
                len(rows),
                flush=True,
            )
    finally:
        env.close()
    result = summary(rows)
    search.put(out / "evaluation.json", dict(sha256=digest, rows=rows, summary=result))
    print(result)
