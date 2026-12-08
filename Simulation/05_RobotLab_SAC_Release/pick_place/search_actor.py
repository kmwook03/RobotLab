"""Improve direct actor output biases from simulated returns on disjoint training seeds."""
import argparse
from multiprocessing import get_context
from pathlib import Path
import csv

import numpy as np
import torch
from stable_baselines3 import SAC
from .benchmark import CombinedDetector, CombinedPhysics, Sensor
from .direct_actor import MixtureActor, PoseActor
from .env import PickPlaceEnv
from .evaluate import run_episode, sac_policy
from .judge import Stage
from .sensor_history import ObservationHistory, HISTORY_SIZE


def layers(actor):
    parameters=[(actor.mu.bias, .18)]
    if isinstance(actor,MixtureActor):
        parameters.extend([(actor.heads.bias,.20),(actor.router[-1].bias,.35)])
    if isinstance(actor,PoseActor):
        parameters.append((actor.pose_bias.bias,.015))
    return parameters


def initialize(path):
    global MODEL, ORIGINAL, ENV, PHYSICS, DETECTOR, POLICY
    torch.set_num_threads(1)
    MODEL=SAC.load(path,device='cpu')
    ORIGINAL=[p.detach().clone() for p,_ in layers(MODEL.actor)]
    env=PickPlaceEnv()
    from .fused_tracker import configure_observer
    configure_observer(env,getattr(MODEL,'observer_settings',None))
    PHYSICS=CombinedPhysics(env.scene.model,env.scene.data,env.scene.cube_body)
    DETECTOR=CombinedDetector(env.scene,env.perception_config)
    env.detector=DETECTOR
    ENV=env if MODEL.observation_space.shape==(26,) else ObservationHistory(env,MODEL.observation_space.shape!=(HISTORY_SIZE,),getattr(MODEL,'memory_weights',None))
    POLICY=sac_policy(MODEL)


def install(vector):
    offset=0
    with torch.no_grad():
        for (p,scale),init in zip(layers(MODEL.actor),ORIGINAL):
            n=p.numel()
            p.copy_(init+torch.as_tensor(vector[offset:offset+n],dtype=p.dtype).view_as(p)*scale)
            offset+=n
    assert offset==len(vector)


def trial(job):
    vector,seeds=job
    install(vector)
    rows=[]
    for seed in seeds:
        PHYSICS.apply(seed)
        DETECTOR.sensor=Sensor(seed)
        rows.append(run_episode(ENV,POLICY,seed))
    wins=sum(r['success'] for r in rows)
    score=np.mean([float(Stage[r['stage_reached']])/5 - .15*min(1.,r['final_goal_overrun_mm']/40) for r in rows])
    return wins,float(score)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=800)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--iterations',type=int,default=8)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(args.seed)
    initialize(args.initial)
    width=sum(p.numel() for p,_ in layers(MODEL.actor))
    center=np.zeros(width); scale=np.ones(width)
    validation=range(760000,760024)
    best=trial((center,validation))
    MODEL.save(args.out/'policy_best.zip')
    with get_context('fork').Pool(args.workers,initializer=initialize,initargs=(args.initial,)) as pool, (args.out/'search.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['iteration','train_successes','train_trials','validation_successes','validation_trials','best_validation_successes'])
        for generation in range(args.iterations):
            proposals=np.vstack((center,center+rng.normal(size=(15,width))*scale))
            seeds=range(3500000+args.seed*1000+generation*12,3500000+args.seed*1000+(generation+1)*12)
            scores=pool.map(trial,[(v,seeds) for v in proposals])
            order=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)
            top=proposals[order[:4]]
            center=.25*center+.75*top.mean(axis=0)
            scale=np.maximum(.15,.65*scale+.35*top.std(axis=0))
            finalists=(center,top[0])
            vs=pool.map(trial,[(v,validation) for v in finalists])
            idx=max(range(2),key=lambda i:vs[i])
            if vs[idx]>best:
                best=vs[idx];install(finalists[idx]);MODEL.save(args.out/'policy_best.zip')
            w.writerow([generation+1,scores[order[0]][0],len(seeds),vs[idx][0],len(validation),best[0]]);f.flush()
            print(generation+1,'best validation',best[0],'/24',flush=True)
    ENV.close()
    score_checkpoint(args.out)


def score_checkpoint(folder):
    from .evaluate import evaluate
    model=SAC.load(folder/'policy_best.zip',device='cpu')
    env=PickPlaceEnv()
    from .fused_tracker import configure_observer
    configure_observer(env,getattr(model,'observer_settings',None))
    if model.observation_space.shape!=(26,):
        env=ObservationHistory(env, model.observation_space.shape!=(HISTORY_SIZE,),getattr(model,'memory_weights',None))
    summary,rows=evaluate(env,sac_policy(model),list(range(802000,802016)))
    env.close()
    with (folder/'history.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['validation_successes','validation_trials','mean_return'])
        w.writerow([summary['successes'],len(rows),np.mean([r['return'] for r in rows])])


if __name__=='__main__':main()
