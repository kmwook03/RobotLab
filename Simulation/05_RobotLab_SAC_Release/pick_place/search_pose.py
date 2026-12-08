"""Policy search over learned pose-head weights, scored by unmodified simulation returns."""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import shutil
import numpy as np
import torch
from stable_baselines3 import SAC

from .direct_actor import PHASES,PoseActor
from .assess_million import worker
from .search_actor import score_checkpoint
from .train_history_sac import load_data


def fit_basis(model, data):
    # Express three physically observable orientation signals in the actor's latent space.
    raw=load_data([data],'cpu',True,True,model.memory_weights)
    x,_,_,labels,_=raw
    selected=(labels==PHASES.index('lower'))|(labels==PHASES.index('carry'))
    x=x[selected][::3]
    with torch.no_grad(): h=model.actor.latent_pi(model.actor.extract_features(x,model.actor.features_extractor)).numpy()
    target=x[:,[4,13,14]].numpy()
    mean=h.mean(axis=0); hm=h-mean
    tmean=target.mean(axis=0)
    coef=np.linalg.solve(hm.T@hm+10*np.eye(h.shape[1]),hm.T@(target-tmean))
    return coef.astype(np.float32),(tmean-mean@coef).astype(np.float32)


def write_candidate(source,out,v,basis):
    m=SAC.load(source,device='cpu');a=m.actor
    # Candidate variables have units of millimeters, including coefficients per normalized input.
    place=v[:8].reshape(2,4)/np.array([[115.],[120.]])
    coef,intercept=basis
    adjust=place[:,1:]@coef.T
    shift=place[:,0]+place[:,1:]@intercept
    with torch.no_grad():
        for label in ('carry','lower'):
            j=3*PHASES.index(label)
            a.pose_bias.weight[j:j+2].add_(torch.as_tensor(adjust,dtype=torch.float32))
            a.pose_bias.bias[j:j+2].add_(torch.as_tensor(shift,dtype=torch.float32))
        for label in ('hover','descend'):
            j=3*PHASES.index(label)
            a.pose_bias.bias[j:j+2].add_(torch.as_tensor(v[8:10]/np.array([115.,120.]),dtype=torch.float32))
        j=3*PHASES.index('lower')+2
        a.pose_bias.bias[j]+=float(v[10]/40.)
    m.save(out)


def evaluate_many(pool,paths,seeds,workers):
    jobs=[(path,True,seeds[i::workers]) for path in paths for i in range(workers)]
    outcomes=pool.map(worker,jobs)
    scores=[]
    for idx in range(len(paths)):
        rows=sum(outcomes[idx*workers:(idx+1)*workers],[])
        scores.append((sum(r['success'] for r in rows),-np.mean([min(25,r['final_goal_overrun_mm']) for r in rows])))
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=319)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--train-trials',type=int,default=20)
    p.add_argument('--development-start',type=int,default=841000)
    p.add_argument('--development-trials',type=int,default=64)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    m=SAC.load(a.initial,device='cpu')
    assert isinstance(m.actor,PoseActor)
    basis=fit_basis(m,a.data)
    rng=np.random.default_rng(a.seed)
    center=np.zeros(11)
    scale=a.scale*np.array([2.5,2.5,2.0,2.0,2.5,2.5,2.0,2.0,1.0,1.0,1.0])
    bestfile=a.out/'policy_best.zip'
    shutil.copy2(a.initial,bestfile)
    with get_context('fork').Pool(8) as pool, (a.out/'search.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['round','train_wins','train_trials','best_development_wins','development_trials'])
        dev=range(a.development_start,a.development_start+a.development_trials)
        best=evaluate_many(pool,[bestfile],dev,8)[0]
        for k in range(a.rounds):
            variables=np.vstack((center,center+rng.normal(size=(11,len(center)))*scale))
            paths=[]
            for j,v in enumerate(variables):
                path=a.out/f'candidate_{j:02d}.zip'
                write_candidate(a.initial,path,v,basis);paths.append(path)
            seeds=range(4700000+a.seed*100+k*a.train_trials,4700000+a.seed*100+(k+1)*a.train_trials)
            results=evaluate_many(pool,paths,seeds,2)
            top=sorted(range(len(paths)),key=lambda i:results[i],reverse=True)[:4]
            center=.25*center+.75*variables[top].mean(axis=0)
            scale=np.maximum(.3,.65*scale+.35*variables[top].std(axis=0))
            path=a.out/'center.zip';write_candidate(a.initial,path,center,basis)
            finals=[paths[top[0]],path]
            scores=evaluate_many(pool,finals,dev,8)
            j=max(range(len(finals)),key=lambda i:scores[i])
            if scores[j]>best:
                shutil.copy2(finals[j],bestfile);best=scores[j]
            w.writerow([k+1,results[top[0]][0],len(seeds),best[0],len(dev)]);f.flush()
            print('Contextual pose search',k+1,best[0],'/',len(dev),flush=True)
    score_checkpoint(a.out)


if __name__=='__main__':main()
