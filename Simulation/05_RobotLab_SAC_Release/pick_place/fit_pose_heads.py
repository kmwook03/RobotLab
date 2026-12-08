"""Fit the direct pose/gripper heads to demonstrations before online SAC training."""
import argparse
from pathlib import Path
import csv

import numpy as np
import torch
from stable_baselines3 import SAC
from .env import PickPlaceEnv
from .sensor_history import ObservationHistory
from .direct_actor import PHASES,MemoryPosePolicy,JawPosePolicy
from .train_history_sac import make_model,load_data
from .evaluate import evaluate,sac_policy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--memory',type=Path,required=True)
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    with np.load(a.memory) as f: memory=dict(f)
    env=ObservationHistory(PickPlaceEnv(),True,memory)
    source=make_model(env,a.initial,'cpu',743,True,True)
    jaw='jaw_map' in memory
    model=SAC(JawPosePolicy if jaw else MemoryPosePolicy,env,seed=743,device='cpu',policy_kwargs=source.policy_kwargs,
              learning_rate=.00003,buffer_size=1000)
    model.policy.load_state_dict(source.policy.state_dict(),strict=not jaw)
    model.environment_version=source.environment_version
    model.memory_weights=memory
    x,action,_,labels,pos=load_data(a.data,'cpu',True,True,memory)
    cols=[x[:,6:9],x[:,10:13]]
    if jaw:
        model.actor.jaw_projection.copy_(torch.from_numpy(memory['jaw_projection']))
        model.actor.jaw_map.copy_(torch.from_numpy(memory['jaw_map']))
        cols.append(model.actor.projected_axis(x))
    coords=torch.cat((*cols,torch.ones(len(x),1)),dim=1)
    actor=model.actor
    with torch.no_grad():
        actor.pose_bias.weight.zero_()
        actor.mu.weight[3].zero_()
        actor.mu.bias[3].zero_()
        for param in actor.router.parameters():param.zero_()
        for i in range(len(PHASES)):
            sub=labels==i
            design=coords[sub].double()
            target=pos[sub].double()
            pen=torch.eye(coords.shape[1],dtype=torch.float64)*.015
            if 'robust_pose' in memory:
                coef=torch.from_numpy(memory['affine'][i])
            else:
                coef=torch.linalg.solve(design.T@design+pen,design.T@target).float()
            actor.pose_linear.weight[i*3:i*3+3].copy_(coef[:6].T)
            actor.pose_bias.bias[i*3:i*3+3].copy_(coef[-1])
            if jaw:actor.jaw_pose.weight[i*3:i*3+3].copy_(coef[6:8].T)
            if torch.any(sub):
                actor.heads.bias[i*4+3]=3*action[sub,3].median()
    model.save(a.out/'policy_best.zip')
    summary,rows=evaluate(env,sac_policy(model),list(range(802000,802016)))
    with (a.out/'history.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['validation_successes','validation_trials','mean_return'])
        w.writerow([summary['successes'],len(rows),np.mean([r['return'] for r in rows])])
    print(summary,flush=True)
    env.close()


if __name__=='__main__':main()
