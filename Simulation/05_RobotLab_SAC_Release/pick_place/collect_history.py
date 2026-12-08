"""Collect training-only expert trajectories and optional DAgger student roll-ins."""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from .train_million import TrainingEnv
from .placement_teacher import PlacementTeacher
from .sensor_history import ObservationHistory


def collect(job):
    batch, seed, episodes, out, student_path, mix, noise, sensor_only, approach, release, include_failures, jaw_bias, grasp_jaw, grasp_z = job
    rng=np.random.default_rng(seed)
    true_env=TrainingEnv(seed)

    teacher=PlacementTeacher(true_env,approach,release,1.,sensor_only,jaw_bias=jaw_bias,grasp_jaw=grasp_jaw,grasp_z=grasp_z)
    student=SAC.load(student_path,device='cpu') if student_path else None
    observations,actions,poses,phases,lengths=[],[],[],[],[]
    env=ObservationHistory(true_env, student is not None and student.observation_space.shape!=(156,), getattr(student,'memory_weights',None))
    from .fused_tracker import configure_observer
    configure_observer(true_env,getattr(student,'observer_settings',None))
    axes=[]
    wins=0
    for _ in range(episodes):
        obs,info=env.reset()
        teacher.reset()
        frames=[]
        remaining=0
        while True:
            stage=teacher.phase
            target=teacher(obs).astype(np.float32)
            behavior=target
            if student is not None and remaining==0 and rng.random()<mix/12:
                remaining=int(rng.integers(5,24))
            if remaining>0:
                remaining-=1
                behavior,_=student.predict(obs,deterministic=True)
            if noise:
                behavior=np.clip(behavior+rng.normal(0,[noise,noise,noise,noise*0.3]),-1,1)
            direction=None
            if jaw_bias or grasp_jaw:
                rot=true_env.scene.data.site_xmat[true_env.scene.eef_site].reshape(3,3)
                direction=(true_env.scene.base_rotation().T@rot@true_env.controller._closing_local)[:2].copy()
            frames.append((obs,target,teacher.target_xyz,stage,direction))
            obs,_,done,timeout,info=env.step(behavior)
            if done or timeout: break
        if info['is_success'] or student is not None or include_failures:
            wins+=int(info['is_success'])
            lengths.append(len(frames))
            for o,a,pose,s,direction in frames:
                if direction is not None:axes.append(direction)
                observations.append(o)
                actions.append(a)
                poses.append(pose)
                phases.append(s)
    env.close()
    if not observations: raise RuntimeError('No demonstration data')
    np.savez_compressed(out/f'batch_{batch:03d}.npz',observation=np.asarray(observations,dtype=np.float16),
                        action=np.asarray(actions,dtype=np.float16),pose=np.asarray(poses,dtype=np.float32),phase=np.asarray(phases),lengths=lengths,**({"opening_axis":np.array(axes,dtype=np.float32)} if axes else {}))
    return wins


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--student',type=Path)
    p.add_argument('--mix',type=float,default=0.)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--episodes-per-batch',type=int,default=32)
    p.add_argument('--batches',type=int,default=32)
    p.add_argument('--seed',type=int,default=9710)
    p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--sensor-teacher',action='store_true')
    p.add_argument('--include-failures',action='store_true')
    p.add_argument('--approach-x',type=float,default=0.)
    p.add_argument('--release-x',type=float,default=-.005)
    p.add_argument('--jaw-bias',type=float,default=0.)
    p.add_argument('--grasp-jaw',type=float,default=0.)
    p.add_argument('--grasp-z',type=float,default=0.)
    a=p.parse_args()
    if a.student:
        parent=SAC.load(a.student,device='cpu')
        if 'jaw_map' in (getattr(parent,'memory_weights',None) or {}) and not a.jaw_bias:
            a.jaw_bias=-.008
        del parent
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    jobs=[(i,a.seed+i,a.episodes_per_batch,a.out,a.student,a.mix,a.noise,a.sensor_teacher,a.approach_x,a.release_x,a.include_failures,a.jaw_bias,a.grasp_jaw,a.grasp_z) for i in range(a.batches)]
    with get_context('fork').Pool(a.workers) as pool:
        wins=sum(pool.imap_unordered(collect,jobs))
    print(f'Training roll-in successes {wins}/{a.episodes_per_batch*a.batches}',flush=True)


if __name__=='__main__':main()
