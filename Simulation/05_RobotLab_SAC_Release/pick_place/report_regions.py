"""Summarize matched independent trials across fixed start-pose and physics ranges."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics

from .compare_paired import read_results, passed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    base=read_results(a.baseline,"combined")
    new=read_results(a.candidate,"combined")
    if base.keys()!=new.keys():raise ValueError("Seed sets differ")
    groups=defaultdict(list)
    for seed,b in base.items():
        c=new[seed]
        if any(b[k]!=c[k] for k in ("mass_factor","friction_factor","start_x_m","start_y_m","start_yaw_deg")):
            raise ValueError(f"Mismatched physics for seed {seed}")
        mx="0.70-1.00" if float(b["mass_factor"])<1 else "1.00-1.30"
        fr="0.650-0.775" if float(b["friction_factor"])<.775 else "0.775-0.900"
        xx="0.270-0.300" if float(b["start_x_m"])<.3 else "0.300-0.330"
        yy="-0.060-0.000" if float(b["start_y_m"])<0 else "0.000-0.060"
        for axis,cell in (("mass_and_friction",mx+" / "+fr),("initial_xy_m",xx+" / "+yy),("all","all")):
            groups[axis,cell].append((b,c))
    with a.out.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["group","range","trials","baseline_successes","candidate_successes","gain_pp",
                    "rescued","regressed","both_succeeded","median_paired_time_change_s"])
        for (axis,cell),pair in sorted(groups.items()):
            old=sum(passed(b) for b,c in pair);better=sum(passed(c) for b,c in pair)
            times=[float(c["sim_time_s"])-float(b["sim_time_s"]) for b,c in pair if passed(b) and passed(c)]
            w.writerow([axis,cell,len(pair),old,better,round(100*(better-old)/len(pair),3),
                        sum(not passed(b) and passed(c) for b,c in pair),sum(passed(b) and not passed(c) for b,c in pair),
                        len(times),round(statistics.median(times),3) if times else ""])


if __name__=="__main__":main()
