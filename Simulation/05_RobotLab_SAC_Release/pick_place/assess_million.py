"""Evaluate a frozen 01-compatible actor with the unchanged task judge."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from datetime import datetime, timezone

import torch
from stable_baselines3 import SAC
from .benchmark import CombinedPhysics, CombinedDetector, Sensor
from .env import PickPlaceEnv
from .evaluate import sac_policy, run_episode


def worker(job):
    policy, combined, seeds = job
    env = PickPlaceEnv()
    if combined:
        physics = CombinedPhysics(env.scene.model, env.scene.data, env.scene.cube_body)
        detector = CombinedDetector(env.scene, env.perception_config)
        env.detector = detector
    model = SAC.load(policy, device='cpu')
    from .fused_tracker import configure_observer
    configure_observer(env,getattr(model,'observer_settings',None))
    if model.observation_space.shape != env.observation_space.shape:
        from .sensor_history import ObservationHistory
        env = ObservationHistory(env, model.observation_space.shape != (156,), getattr(model,"memory_weights",None))
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError('Unsupported observation shape')
    actor = sac_policy(model)
    rows = []
    for seed in seeds:
        if combined:
            mass, friction = physics.apply(seed)
            detector.sensor = Sensor(seed)
        row = run_episode(env, actor, seed)
        if combined:
            row.update(mass_factor=mass, friction_factor=friction)
        rows.append(row)
    env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--start-seed', default=1700000, type=int)
    parser.add_argument('--trials', default=320, type=int)
    parser.add_argument('--workers', default=12, type=int)
    args = parser.parse_args()
    if min(args.workers, args.trials) < 1:
        parser.error('workers and trials must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    digest = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    summary = {'policy_sha256': digest,'started_at_utc':datetime.now(timezone.utc).isoformat()}
    # On a shared WSL host other training jobs may already use most of the memory.
    from contextlib import nullcontext
    memory_info=Path('/proc/meminfo')
    workers=args.workers
    if memory_info.is_file():
        free_kib=next(int(line.split()[1]) for line in memory_info.read_text().splitlines() if line.startswith('MemAvailable:'))
        workers=min(workers,max(1,(free_kib-2*1024**2)//(1024**2)))
    with (get_context('fork').Pool(workers) if workers>1 else nullcontext()) as pool:
        groups=[('official',range(10)),('combined',range(args.start_seed,args.start_seed+args.trials))]
        if args.start_seed>=900000000:
            # Independent verification jobs reserve this range outside training and model selection.
            first=args.start_seed+100000000
            groups.append(('fresh_nominal',range(first,first+32)))
        for label, seeds in groups:
            chunks = [seeds[i::workers] for i in range(min(len(seeds),workers))]
            jobs=[(args.policy,label=='combined',c) for c in chunks]
            batches=pool.map(worker,jobs) if pool else map(worker,jobs)
            rows = sorted((row for batch in batches for row in batch), key=lambda r:r['seed'])
            assert [r['seed'] for r in rows] == list(seeds)
            with (args.out / (label+'.csv')).open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            wins = sum(r['success'] for r in rows)
            summary[label] = {'successes':wins,'episodes':len(rows),'rate':wins/len(rows),'start_seed':seeds.start,
                              'reasons': dict(Counter(r['termination_reason'] for r in rows)),
                              'stages':dict(Counter(r['stage_reached'] for r in rows))}
            print(label,wins,'/',len(rows),flush=True)
    assert digest == hashlib.sha256(args.policy.read_bytes()).hexdigest()
    summary['finished_at_utc']=datetime.now(timezone.utc).isoformat()
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
