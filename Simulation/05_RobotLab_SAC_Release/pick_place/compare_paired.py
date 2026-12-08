"""Compare two frozen checkpoints on identical seed/physics pairs."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import statistics


def read_results(directory, label):
    path = directory / (label + ".csv")
    opener = path.open
    if not path.is_file():
        path = path.with_suffix(".csv.gz")
        opener = lambda *args, **kwargs: gzip.open(path, *args, **kwargs)
    with opener("rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_seed = {int(r["seed"]): r for r in rows}
    if len(rows) != len(by_seed) or not rows:
        raise ValueError("Missing or duplicate seeds")
    return by_seed


def passed(row):
    if row["success"] not in ("True", "False", "1", "0"):
        raise ValueError("Unknown success value")
    return row["success"] in ("True", "1")


def compare(base, new):
    if base.keys() != new.keys():
        raise ValueError("The seed sets must match")
    for seed in base:
        for field in ("mass_factor", "friction_factor", "start_x_m", "start_y_m", "start_yaw_deg"):
            if field in base[seed] and base[seed][field] != new[seed][field]:
                raise ValueError(f"Different {field} for seed {seed}")
    pairs = Counter((passed(base[s]), passed(new[s])) for s in base)
    gain = pairs[False, True]
    loss = pairs[True, False]
    n = len(base)
    mean = (gain - loss) / n
    # Each paired change is -1, 0, or +1. This interval treats seeds as independent.
    se = math.sqrt(max(0., (gain + loss - n * mean**2) / (n * (n - 1)))) if n > 1 else 0.
    discordant = gain + loss
    p = min(1., 2. * sum(math.comb(discordant, i) for i in range(min(gain, loss) + 1)) / (1 << discordant)) if discordant <= 950 else None
    if p is None:
        # Log probabilities avoid overflow for large cohorts.
        logs = [math.lgamma(discordant+1)-math.lgamma(i+1)-math.lgamma(discordant-i+1)-discordant*math.log(2.) for i in range(min(gain,loss)+1)]
        peak = max(logs)
        p = min(1., 2 * math.exp(peak) * math.fsum(math.exp(x - peak) for x in logs))
    def describe(rr):
        success = [r for r in rr if passed(r)]
        return {"wins": len(success), "floor_contact_episodes": sum(int(r["robot_floor_contact_steps"])>0 for r in rr),
                "floor_contact_steps": sum(int(r["robot_floor_contact_steps"]) for r in rr),
                "median_success_seconds": statistics.median(float(r["sim_time_s"]) for r in success) if success else None,
                "end_reasons": dict(Counter(r["termination_reason"] for r in rr))}
    return {"trials": n, "first_seed":min(base), "last_seed":max(base), "baseline":describe(list(base.values())),
            "candidate":describe(list(new.values())), "gains":gain, "regressions":loss, "delta_pp":100*mean,
            "paired_normal_95ci_pp":[100*(mean-1.96*se),100*(mean+1.96*se)], "mcnemar_exact_p":p}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--label",default="combined")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report=compare(read_results(args.baseline,args.label),read_results(args.candidate,args.label))
    args.out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
