"""Paired generalization checks at a delayed camera and at the slippery/heavy boundary."""
import argparse
from dataclasses import replace
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco
import torch
from stable_baselines3 import SAC

from .benchmark import CombinedDetector,CombinedPhysics,Sensor
from .env import PickPlaceEnv
from .evaluate import run_episode
from .fused_tracker import configure_observer
from .sensor_history import HistoryActor


def worker(job):
    policy,profile,seeds=job
    env=PickPlaceEnv()
    model=SAC.load(policy,device="cpu")
    actor=HistoryActor(model)
    configure_observer(env,getattr(model,"observer_settings",None))
    camera=env.perception_config
    if profile in ("delayed_camera","delayed_heavy_slippery"):
        camera=replace(camera,latency_s=.20,dropout=.15)
    detector=CombinedDetector(env.scene,camera)
    env.detector=detector
    physics=CombinedPhysics(env.scene.model,env.scene.data,env.scene.cube_body)
    rows=[]
    try:
        for seed in seeds:
            if profile in ("heavy_slippery","delayed_heavy_slippery"):
                mass,friction=1.3,.65
                physics.model.body_mass[physics.body]=physics.mass*mass
                physics.model.body_inertia[physics.body]=physics.inertia*mass
                physics.model.geom_friction[:,0]=physics.friction*friction
                mujoco.mj_setConst(physics.model,physics.data)
            else:
                mass,friction=physics.apply(seed)
            detector.sensor=Sensor(seed)
            row=run_episode(env,actor,seed,on_reset=actor.reset)
            row.update(profile=profile,latency_s=camera.latency_s,dropout=camera.dropout,
                       mass_factor=mass,friction_factor=friction)
            rows.append(row)
    finally:
        env.close()
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--trials",type=int,default=320)
    p.add_argument("--start-seed",type=int,default=1473000000)
    p.add_argument("--workers",type=int,default=5)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    report={"policy_sha256":hashlib.sha256(a.policy.read_bytes()).hexdigest(),"start_seed":a.start_seed}
    seeds=range(a.start_seed,a.start_seed+a.trials)
    with get_context('fork').Pool(a.workers) as pool:
        for profile in ("delayed_camera","heavy_slippery","delayed_heavy_slippery"):
            jobs=[(a.policy,profile,seeds[i:i+32]) for i in range(0,len(seeds),32)]
            rows=sorted((row for batch in pool.imap_unordered(worker,jobs) for row in batch),key=lambda r:r["seed"])
            if [r["seed"] for r in rows]!=list(seeds):raise ValueError("Incomplete seed set")
            with (a.out/(profile+".csv")).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            wins=sum(r["success"] for r in rows)
            report[profile]={"successes":wins,"episodes":len(rows)}
            print(profile,wins,"/",len(rows),flush=True)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":main()
