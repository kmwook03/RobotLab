"""Measure the landing error from sensor observations at the start of gripper opening."""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
import torch

from .benchmark import CombinedDetector,CombinedPhysics,Sensor
from .env import PickPlaceEnv
from .fused_tracker import configure_observer
from .sensor_history import HistoryActor


def measure(job):
    path,seeds=job
    model=SAC.load(path,device='cpu')
    actor=HistoryActor(model)
    e=PickPlaceEnv()
    configure_observer(e,getattr(model,'observer_settings',None))
    physics=CombinedPhysics(e.scene.model,e.scene.data,e.scene.cube_body)
    e.detector=CombinedDetector(e.scene,e.perception_config)
    trials=[]
    for seed in seeds:
        physics.apply(seed)
        e.detector.sensor=Sensor(seed)
        obs,info=e.reset(seed=seed)
        actor.reset()
        closed=False
        capture=None
        elapsed=0
        while True:
            action=actor(obs)
            if capture is None and closed and action[3]<=0 and info['judge']['carried']:
                capture=obs.copy()
            closed=action[3]>0
            obs,_,done,timeout,info=e.step(action)
            if capture is not None:
                elapsed+=1
                if elapsed==20 or done or timeout:
                    error=(np.asarray(info['cube_position'][:2])-e._goal_xyz[:2])*1000
                    trials.append((seed,capture,error))
                    break
            if done or timeout:break
    e.close()
    return trials


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trials',type=int,default=768)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--start-seed',type=int,default=39000000)
    args=p.parse_args()
    torch.set_num_threads(1)
    seeds=range(args.start_seed,args.start_seed+args.trials)
    with get_context('fork').Pool(args.workers) as pool:
        rows=sorted(sum(pool.map(measure,[(args.policy,seeds[i::args.workers]) for i in range(args.workers)]),[]),key=lambda r:r[0])
    np.savez(args.out,seed=[s for s,_,_ in rows],sensor=np.stack([o for _,o,_ in rows]),error_mm=np.stack([e for _,_,e in rows]))
    print('Recorded releases:',len(rows),'/',args.trials,flush=True)


if __name__=='__main__':main()
