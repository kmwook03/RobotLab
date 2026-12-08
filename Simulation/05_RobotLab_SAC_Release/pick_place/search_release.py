"""Reward-based policy search over learned direct-action pose-head weights."""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import shutil
from contextlib import nullcontext

import numpy as np
import torch
from stable_baselines3 import SAC

from .direct_actor import PHASES, JawPoseActor, TemporalJawActor, TemporalJawPolicy
from .search_actor import score_checkpoint
from .search_pose import evaluate_many


def candidate(initial, path, change_mm):
    model = SAC.load(initial, device='cpu')
    if not isinstance(model.actor, JawPoseActor):
        raise ValueError('Expected an actor with learned jaw-axis features')
    dx, dy, opening, grasp, dz = change_mm[:5]
    if len(change_mm)>=7 and not isinstance(model.actor,TemporalJawActor):
        previous=model.policy
        model.policy_class=TemporalJawPolicy
        model.policy=TemporalJawPolicy(model.observation_space,model.action_space,model.lr_schedule,**model.policy_kwargs)
        missing,unexpected=model.policy.load_state_dict(previous.state_dict(),strict=False)
        assert missing==['actor.grip_transient.weight'] and not unexpected
        model._create_aliases()
    affine = model.memory_weights['affine']
    scales = np.array([115., 120., 40.])
    with torch.no_grad():
        if len(change_mm)>=7:
            for phase,delta in zip(('close','release'),change_mm[5:7]):
                model.actor.grip_transient.weight[PHASES.index(phase),0]+=float(delta)
        if len(change_mm)==10:
            release=PHASES.index('release')
            for axis in (0,1):
                advance=change_mm[7]/scales[axis]
                model.actor.jaw_pose.weight[3*release+axis,axis]+=advance
                affine[release,6+axis,axis]+=advance
            for axis,mm in ((0,change_mm[8]),(2,change_mm[9])):
                model.actor.pose_bias.bias[3*release+axis]+=float(mm/scales[axis])
                affine[release,-1,axis]+=mm/scales[axis]
        for phase in ('hover', 'descend', 'carry', 'lower'):
            i = PHASES.index(phase)
            offset = np.zeros(3)
            if phase in ('carry','lower'):
                offset[:2] = [dx, dy]
                if phase == 'lower':
                    offset[2] = dz
            axis_gain = opening if phase in ('carry','lower') else grasp
            for axis in (0, 1):
                coeff = axis_gain/scales[axis]
                model.actor.jaw_pose.weight[3*i+axis, axis] += coeff
                affine[i, 6+axis, axis] += coeff
            offset /= scales
            model.actor.pose_bias.bias[3*i:3*i+3] += torch.as_tensor(offset, dtype=torch.float32)
            affine[i, -1] += offset
    model.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--release-motion',action='store_true',help='Also learn gripper timing and XYZ movement during opening')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    center = np.zeros(5)
    scale = np.array([2., 2., 2.5, 1., .7])
    if a.release_motion:
        center=np.zeros(10)
        scale=np.r_[scale,3.,3.,.7,.55,.65]
    bestfile = a.out/'policy_best.zip'
    shutil.copy2(a.initial, bestfile)
    dev = range(881000, 881096)
    class LocalMap:
        map=staticmethod(lambda fn,jobs:list(map(fn,jobs)))
    with (get_context('fork').Pool(a.workers) if a.workers>1 else nullcontext(LocalMap())) as pool, (a.out/'release_search.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['iteration','training_seed_start','training_successes','training_trials',
                         'development_successes','development_trials','best_change_mm'])
        best = evaluate_many(pool,[bestfile],dev,a.workers)[0]
        accepted = center.copy()
        for i in range(a.rounds):
            values = np.vstack((accepted, center, center+rng.normal(size=(8,len(center)))*scale))
            paths = [a.out/f'candidate_{j}.zip' for j in range(len(values))]
            for path, value in zip(paths, values):
                candidate(a.initial,path,value)
            start = 18000000+1000*a.seed+32*i
            scores = evaluate_many(pool,paths,range(start,start+32),2)
            top = sorted(range(len(paths)),key=lambda j:scores[j],reverse=True)[:3]
            center = .25*center+.75*values[top].mean(axis=0)
            scale = np.maximum(.25,.6*scale+.4*values[top].std(axis=0))
            tests = evaluate_many(pool,[paths[j] for j in top[:2]],dev,a.workers)
            for j,result in zip(top,tests):
                if result>best:
                    shutil.copy2(paths[j],bestfile)
                    best,accepted = result,values[j].copy()
            writer.writerow([i+1,start,scores[top[0]][0],32,best[0],len(dev),accepted.tolist()])
            f.flush()
            print(f'Iteration {i+1}: selected policy {best[0]}/{len(dev)}',flush=True)
    score_checkpoint(a.out)


if __name__=='__main__':
    main()
