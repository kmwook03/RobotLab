"""Fit direct-action parameters by comparing rewards on disjoint rollout sets."""
import argparse
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import shutil

import numpy as np
import torch
from stable_baselines3 import SAC

from .assess_million import worker
from .direct_actor import PHASES
from .landing_regression import fit
from .paced_policy import PacedPolicy


def initialize(source, samples):
    model = SAC.load(source, device="cpu")
    original = model.policy
    model.policy_class = PacedPolicy
    model.policy = PacedPolicy(model.observation_space, model.action_space, model.lr_schedule, **model.policy_kwargs)
    missing, extra = model.policy.load_state_dict(original.state_dict(), strict=False)
    if extra or any(not k.startswith(("actor.landing_", "actor.late_", "actor.speed_limit")) for k in missing):
        raise ValueError((missing, extra))
    model._create_aliases()
    with np.load(samples) as data:
        center, spread, coeff, _ = fit(data["sensor"], data["error_mm"], data["seed"] % 5 != 0)
    return model, (center, spread, coeff)


def save_candidate(model, basis, params, path):
    center, spread, coeff = basis
    speed = np.ones((len(PHASES), 3), dtype=np.float32)
    for phase, cap in params.get("caps", {}).items():
        speed[PHASES.index(phase)] = cap
    offsets = np.zeros_like(speed)
    for phase, shift in params.get("late", {}).items():
        offsets[PHASES.index(phase)] = shift
    weights = np.zeros((len(PHASES), len(coeff), 2), dtype=np.float32)
    for phase in ("carry", "lower"):
        weights[PHASES.index(phase)] = coeff * params.get("gain", 0.)
    with torch.no_grad():
        a = model.actor
        a.speed_limit.copy_(torch.from_numpy(speed))
        a.late_offset_mm.copy_(torch.from_numpy(offsets))
        a.late_start_step.fill_(params.get("onset", 120))
        a.landing_center.copy_(torch.from_numpy(center))
        a.landing_spread.copy_(torch.from_numpy(spread))
        a.landing_head.weight.copy_(torch.from_numpy(weights.transpose(0, 2, 1).reshape(-1, len(coeff))))
    rates = np.ones(len(PHASES),dtype=np.float32)
    for phase, rate in params.get("rates", {}).items():
        rates[PHASES.index(phase)] = rate
    model.memory_weights = dict(model.memory_weights, landing_center=center, landing_spread=spread,
                                landing_weights=weights, duration_rates=rates)
    model.observer_settings = params.get("observer")
    model.save(path)


def measurements(pool, paths, seeds, combined):
    jobs = [(p, combined, seeds[i:i+24]) for p in paths for i in range(0, len(seeds), 24)]
    batches = pool.imap(worker, jobs, chunksize=1)
    result = {p: [] for p in paths}
    for (p, _, _), rows in zip(jobs, batches):
        result[p].extend(rows)
        done = len(result[p])
        wins = sum(row["success"] for row in result[p])
        print(f"{p.name} | {done}/{len(seeds)} episodes | success {wins}/{done} ({wins/done:.1%})", flush=True)
    return result


def parameters():
    candidates = [{}]
    for phase in ("carry", "lower", "retreat", "lift", "descend", "release"):
        for cap in (.4, .68):
            candidates.append({"caps": {phase: [cap]*3}})
    for gain in ([.5,.5], [1.,1.], [1.5,1.5], [1.,0.], [0.,1.], [1.,1.8]):
        candidates.append({"gain":gain})
    for offset in ([3,0,0], [-3,0,0], [0,3,0], [0,-3,0], [0,0,2]):
        candidates.append({"late": {p:offset for p in ("carry","lower")}})
    return candidates


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=52000000)
    parser.add_argument("--candidates",type=Path,help="JSON list of direct actor parameters")
    parser.add_argument("--candidate-index", type=int,
                        help="Rebuild one already selected candidate from its indexed training recipe")
    args=parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    configs=json.loads(args.candidates.read_text()) if args.candidates else parameters()
    if args.candidate_index is not None and not 0 <= args.candidate_index < len(configs):
        parser.error("--candidate-index is outside the candidate list")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    model,basis=initialize(args.initial,args.samples)
    if args.candidate_index is not None:
        index = args.candidate_index
        params = configs[index]
        path = args.out / "policy_best.zip"
        save_candidate(model, basis, params, path)
        (args.out / "winner.json").write_text(json.dumps({"source_index": index, "parameters": params}, indent=2))
        print("Rebuilt selected policy:", path, flush=True)
        return
    paths=[args.initial]
    for i,params in enumerate(configs):
        path=args.out/f"candidate_{i:03d}.zip"
        save_candidate(model,basis,params,path)
        paths.append(path)
    (args.out/"candidates.json").write_text(json.dumps(configs,indent=2))
    with get_context("fork").Pool(args.workers) as pool, (args.out/"scores.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["dataset","policy","wins","trials","total_floor_steps","mean_goal_overrun_mm"])
        def score(group, paths, start, n, combined=True):
            data=measurements(pool,paths,range(start,start+n),combined)
            result={}
            for path, rows in data.items():
                wins=sum(int(r["success"]) for r in rows)
                overrun=np.mean([min(40.,r["final_goal_overrun_mm"]) for r in rows])
                writer.writerow([group,path.name,wins,n,sum(r["robot_floor_contact_steps"] for r in rows),overrun])
                result[path]=(wins,-overrun)
            stream.flush()
            print(group, sorted([(v[0],p.name) for p,v in result.items()],reverse=True)[:6],flush=True)
            return result
        train=score("train",paths,args.seed,96)
        selected=[args.initial]+sorted(paths[1:],key=train.get,reverse=True)[:6]
        dev=score("development",selected,args.seed+10000,320)
        nominal=score("nominal",selected,args.seed+20000,64,False)
        eligible=[p for p in selected if nominal[p][0]>=nominal[args.initial][0]-2]
        winner=max(eligible,key=lambda p:(dev[p],nominal[p]))
        shutil.copyfile(winner,args.out/"policy_best.zip")
        (args.out/"winner.json").write_text(json.dumps({"source":winner.name,"parameters":configs[paths.index(winner)-1] if winner!=args.initial else None},indent=2))
        print("Selected",winner,flush=True)


if __name__=="__main__":main()
