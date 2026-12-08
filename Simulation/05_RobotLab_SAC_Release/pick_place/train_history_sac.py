"""Initialize the 01 actor and critics with a sensor history and learn direct actions."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv
from .direct_actor import MixtureActor, MixturePolicy, PoseActor, PosePolicy, PHASES
from .learned_memory import teacher_features
from .fused_tracker import configure_observer
from .env import PickPlaceEnv
from .sensor_history import ObservationHistory, HISTORY_SIZE, TIME_SCALES, time_features
from .train_million import ProgressTrainingEnv
from .evaluate import evaluate,sac_policy,run_episode
from .benchmark import CombinedDetector,CombinedPhysics,Sensor
from time import monotonic
import csv
import json


def load_data(directories,device,clock,pose,memory):
    obs,actions,phases,poses=[],[],[],[]
    for root in directories:
        for f in sorted(root.glob('batch_*.npz')):
            with np.load(f) as data:
                if pose:
                    # Physical target in the same normalization as observation slots 6:9.
                    actual=data['pose']
                    poses.append((actual - np.array([.315,0.,.04],np.float32))/np.array([.115,.12,.04],np.float32))
                raw=data['observation'][:,:HISTORY_SIZE]
                if clock:
                    indices=np.concatenate([np.arange(n) for n in data['lengths']])
                    raw=np.concatenate((raw,time_features(indices).astype(raw.dtype)),axis=1)
                if memory is not None:
                    labs=np.array([PHASES.index(p) for p in data['phase']])
                    _,features=teacher_features(labs,data['lengths'])
                    raw=np.concatenate((raw,features.astype(raw.dtype)),axis=1)
                obs.append(raw)
                actions.append(data['action'])
                phases.append(data['phase'])
    if not obs: raise ValueError('No demonstration shards')
    phase=np.concatenate(phases)
    x=torch.from_numpy(np.concatenate(obs)).to(device=device,dtype=torch.float32)
    y=torch.from_numpy(np.concatenate(actions)).to(device=device,dtype=torch.float32)
    classes=[torch.from_numpy(np.flatnonzero(phase==s)).to(device) for s in np.unique(phase)]
    labels=torch.from_numpy(np.asarray([PHASES.index(s) for s in phase],dtype=np.int64)).to(device)
    positions=torch.from_numpy(np.concatenate(poses)).to(device) if poses else None
    return x,y,classes,labels,positions


def imitate(model,data,n_steps):
    x,y,groups,labels,positions=data
    for _ in range(n_steps):
        # Half uniform in time, half balanced across demonstrated manipulation phases.
        ids=[torch.randint(len(x),(256,),device=x.device)]
        for g in groups:
            ids.append(g[torch.randint(len(g),(256//len(groups),),device=x.device)])
        idx=torch.cat(ids)
        target=y[idx]
        auxiliary=0
        if isinstance(model.actor,MixtureActor):
            if isinstance(model.actor,PoseActor):
                _,logits,heads,poses=model.actor.pose_components(x[idx])
                target_pose=poses[torch.arange(len(idx),device=x.device),labels[idx]]
                auxiliary=torch.nn.functional.smooth_l1_loss((target_pose-positions[idx])/model.actor.step_to_normalized,torch.zeros_like(target_pose))
            else:
                _,logits,heads=model.actor.components(x[idx])
            mean=heads[torch.arange(len(idx),device=x.device),labels[idx]]
            auxiliary=auxiliary+torch.nn.functional.cross_entropy(logits,labels[idx])
        else:
            mean,_,_=model.actor.get_action_dist_params(x[idx])
        pred=mean.tanh()
        loss=torch.nn.functional.smooth_l1_loss(mean,torch.atanh(target.clamp(-.97,.97)))+((pred-target)**2).mean()+auxiliary
        model.actor.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.parameters(),5.)
        model.actor.optimizer.step()


def make_env(seed,clock,memory,settings=None,low_friction_fraction=0.):
    env=ProgressTrainingEnv(seed)
    env.low_friction_fraction=low_friction_fraction
    configure_observer(env,settings)
    return ObservationHistory(env,clock,memory)


def make_model(env,initial,device,seed,mixture,pose):
    source=SAC.load(initial,device='cpu')
    if source.observation_space.shape==env.observation_space.shape and (not mixture or isinstance(source.actor,MixtureActor)):
        return SAC.load(initial,env=env,device=device,seed=seed,custom_objects={'buffer_size':100000,
                    'learning_rate':0.00003,'train_freq':(25,'step'),'gradient_steps':6,'learning_starts':0})
    assert source.observation_space.shape in [(26,), env.observation_space.shape]
    m=SAC(PosePolicy if pose else MixturePolicy if mixture else 'MlpPolicy',env,device=device,seed=seed,policy_kwargs=source.policy_kwargs,buffer_size=100000,
            learning_rate=.00003,train_freq=(25,'step'),gradient_steps=6,learning_starts=0)
    weights=m.policy.state_dict()
    for k,w in source.policy.state_dict().items():
        dest=weights[k]
        if dest.shape==w.shape:
            dest.copy_(w)
        elif dest.ndim==2 and w.shape[1] in (26,30):
            dest.zero_()
            dest[:,:26].copy_(w[:,:26])
            if w.shape[1]==30: dest[:,-4:].copy_(w[:,-4:])
        else:
            raise ValueError(f'Unexpected layer {k}: {dest.shape} {w.shape}')
    m.policy.load_state_dict(weights)
    m.environment_version='pick_place_v1'
    return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--online',action='store_true')
    p.add_argument('--n-envs',type=int,default=8,help='Parallel environments for online training')
    p.add_argument('--development-trials',type=int,default=16,help='Per-condition trials for comparing proposed actor updates')
    p.add_argument('--low-friction-fraction',type=float,default=0.,help='Fraction of training resets reserved for the low-friction part of the original range')
    p.add_argument('--seed',type=int,default=715)
    p.add_argument('--device',default='cuda')
    p.add_argument('--bc-steps',type=int,default=2000,help='updates per offline checkpoint')
    p.add_argument('--anchor',type=int,default=6,help='demonstration minibatches per online SAC block')
    p.add_argument('--mixture',action='store_true')
    p.add_argument('--clock',action='store_true')
    p.add_argument('--pose',action='store_true')
    p.add_argument('--memory',type=Path)
    p.add_argument('--guarded',action=argparse.BooleanOptionalAction,default=None,
                   help='Constrain SAC head updates (default for fitted pose policies)')
    p.add_argument('--line-search',action=argparse.BooleanOptionalAction,default=True,
                   help='Try smaller SAC updates before reverting a candidate; disable to reproduce runs 804 and 806')
    p.add_argument('--placement-updates',action='store_true',help='Concentrate guarded actor gradients on transport and release')
    a=p.parse_args()
    if a.n_envs<1 or 50000%(25*a.n_envs):p.error('--n-envs must divide a 50,000-step checkpoint into full update blocks')
    if a.development_trials<1:p.error('--development-trials must be positive')
    if not 0<=a.low_friction_fraction<=1:p.error('--low-friction-fraction must be between 0 and 1')
    memory=None
    settings=None
    if a.memory:
        with np.load(a.memory) as weights: memory=dict(weights)
        a.clock=True
    if a.online:
        parent=SAC.load(a.initial,device='cpu')
        a.clock=parent.observation_space.shape!=(HISTORY_SIZE,)
        memory=getattr(parent,'memory_weights',None)
        settings=getattr(parent,'observer_settings',None)
        a.pose=isinstance(parent.actor,PoseActor)
        if memory is not None and 'jaw_map' in memory:
            for index,path in enumerate(a.data):
                matching=path.with_name('jaw_demonstrations')
                if path.name=='sensor_demonstrations' and (matching/'batch_039.npz').is_file():
                    a.data[index]=matching
        del parent
        if a.guarded is None:
            a.guarded=a.pose and memory is not None and 'affine' in memory
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/'training_settings.json').write_text(json.dumps({
        'initial':str(a.initial), 'demonstrations':[str(d) for d in a.data],
        'online':a.online, 'guarded':bool(a.guarded), 'seed':a.seed,
        'device':a.device, 'observer':settings, 'low_friction_fraction':a.low_friction_fraction,
        'parallel_environments':a.n_envs, 'line_search':a.line_search,'development_trials':a.development_trials,
        'placement_updates':a.placement_updates
    },indent=2))
    torch.set_num_threads(1)
    start=monotonic()
    val=ObservationHistory(PickPlaceEnv(),a.clock,memory)
    configure_observer(val,settings)
    train_env=SubprocVecEnv([partial(make_env,a.seed*100+i,a.clock,memory,settings,a.low_friction_fraction) for i in range(a.n_envs)],start_method='fork') if a.online else val
    model=make_model(train_env,a.initial,a.device,a.seed,a.mixture,a.pose)
    model.memory_weights=memory
    model.observer_settings=settings
    data=load_data(a.data,a.device,a.clock,a.pose,memory)
    if a.online:
        orig=model.train
        # Reinforcement updates remain online. Softly constrain drift away from a strong
        # demonstration initialization while the critic adapts to the terminal-aware reward.
        reference=None
        if memory is not None and 'affine' in memory:
            from copy import deepcopy
            reference=deepcopy(model.actor).eval().requires_grad_(False)
            with torch.no_grad():
                model.actor.log_std.weight.zero_()
                model.actor.log_std.bias.fill_(-2.4)
        if a.guarded:
            if not isinstance(model.actor,PoseActor):
                raise ValueError('Guarded updates require a learned pose actor')
            # The state encoder and the fitted observation-to-pose map stay fixed.
            # SAC trains the biases that directly set target XYZ, gripper and exploration.
            model.actor.requires_grad_(False)
            tuned=[model.actor.pose_bias.bias,model.actor.heads.bias,model.actor.log_std.bias]
            tune_jaw=a.placement_updates and hasattr(model.actor,'jaw_pose')
            if tune_jaw:tuned.append(model.actor.jaw_pose.weight)
            for param in tuned:param.requires_grad_(True)
            if a.placement_updates:
                phases=[PHASES.index(name) for name in ('carry','lower','release')]
                for param,stride in [(tuned[0],3),(tuned[1],4)]+([(tuned[3],3)] if tune_jaw else []):
                    mask=torch.zeros_like(param)
                    for phase in phases:mask[stride*phase:stride*(phase+1)]=1
                    param.register_hook(lambda grad,mask=mask:grad*mask)
            model.actor.optimizer=torch.optim.Adam(model.actor.parameters(),lr=.00003)
            with torch.no_grad():
                if model.log_ent_coef is not None:model.log_ent_coef.fill_(np.log(.003))
                model.actor.log_std.bias.fill_(-2.8)
            bases=[v.detach().clone() for v in tuned]
            bounds=[torch.tensor([.012,.012,.025],device=a.device).repeat(len(PHASES)),
                    torch.full_like(tuned[1],.5),torch.full_like(tuned[2],.6)]
            if tune_jaw:bounds.append(torch.full_like(tuned[3],.008))
        def update(gradient_steps,batch_size):
            orig(gradient_steps,batch_size)
            imitate(model,data,a.anchor if reference is None else max(1,a.anchor//3))
            if reference is not None:
                visited=model.replay_buffer.sample(batch_size,env=model._vec_normalize_env).observations
                with torch.no_grad():
                    target=reference(visited,deterministic=True)
                prediction=model.actor(visited,deterministic=True)
                penalty=torch.nn.functional.mse_loss(prediction,target)
                model.actor.optimizer.zero_grad()
                penalty.backward()
                model.actor.optimizer.step()
            if a.guarded:
                with torch.no_grad():
                    for param,base,limit in zip(tuned,bases,bounds):
                        param.copy_(base+torch.clamp(param-base,min=-limit,max=limit))
        model.train=update
        model.num_timesteps=model._n_updates=model._episode_num=0
    else:
        for g in model.actor.optimizer.param_groups:g['lr']=.00025
    best=None
    if a.online:
        complex_base=PickPlaceEnv()
        configure_observer(complex_base,settings)
        detector=CombinedDetector(complex_base.scene,complex_base.perception_config)
        complex_base.detector=detector
        physics=CombinedPhysics(complex_base.scene.model,complex_base.scene.data,complex_base.scene.cube_body)
        complex_env=ObservationHistory(complex_base,a.clock,memory)
    accepted_actor=None
    accepted_score=None
    def development_score(candidate):
        action=sac_policy(candidate)
        nominal,rows=evaluate(val,action,list(range(802000,802000+a.development_trials)))
        n=nominal['successes']
        mean_return=float(np.mean([r['return'] for r in rows]))
        if not a.online:
            return n,mean_return,None,(n,mean_return)
        wins=0
        for seed in range(860000,860000+a.development_trials):
            physics.apply(seed)
            detector.sensor=Sensor(seed)
            wins+=int(run_episode(complex_env,action,seed)['success'])
        return n,mean_return,wins,(min(n,wins),n+wins,mean_return)
    if a.online and a.guarded:
        # Keep the critic and replay data from all attempts. Only retain actor
        # changes that improve held-out development performance.
        accepted_actor=[p.detach().clone() for p in tuned]
        initial_cpu=SAC.load(a.initial,device='cpu')
        accepted_score=development_score(initial_cpu)[-1]
        del initial_cpu
    # All selection seeds are separate from the published benchmark and official tests.
    with (a.out/'history.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['step','online_env_steps','sac_updates','validation_successes','validation_trials','mean_return','elapsed_s','compound_dev_successes','compound_dev_trials'])
        for i in range(20 if a.online else 6):
            if a.online:
                model.learn(total_timesteps=50000,reset_num_timesteps=False)
                assert model.num_timesteps==(i+1)*50000
            else:
                imitate(model,data,a.bc_steps)
            # CPU inference avoids GPU transfer per simulation control step.
            eval_path=a.out/'policy_final.zip'
            model.save(eval_path,exclude=['train'])
            cpu=SAC.load(eval_path,device='cpu')
            n,mean_return,complex_wins,key=development_score(cpu)
            score=(n,mean_return)
            if accepted_actor is not None:
                fraction=1.
                full_key=key
                if key<accepted_score and a.line_search:
                    proposed=[p.detach().clone() for p in tuned]
                    cpu_tuned=[cpu.actor.pose_bias.bias,cpu.actor.heads.bias,cpu.actor.log_std.bias]
                    if tune_jaw:cpu_tuned.append(cpu.actor.jaw_pose.weight)
                    for fraction in (.25,.0625):
                        with torch.no_grad():
                            for param,cpu_param,old,new in zip(tuned,cpu_tuned,accepted_actor,proposed):
                                param.copy_(torch.lerp(old,new,fraction))
                                cpu_param.copy_(param.cpu())
                        n,mean_return,complex_wins,key=development_score(cpu)
                        score=(n,mean_return)
                        if key>=accepted_score:break
                accepted_update=key>=accepted_score
                if accepted_update:
                    accepted_actor=[p.detach().clone() for p in tuned]
                    accepted_score=key
                    if fraction<1:
                        model.actor.optimizer.state.clear()
                        model.save(eval_path,exclude=['train'])
                else:
                    with torch.no_grad():
                        for param,prior in zip(tuned,accepted_actor):
                            param.copy_(prior)
                    model.actor.optimizer.state.clear()
                    print('Rejected actor update on development seeds',key,'retained',accepted_score,flush=True)
                    model.save(eval_path,exclude=['train'])
                checkpoint_key=accepted_score
                with (a.out/'actor_selection.jsonl').open('a') as report:
                    print(json.dumps({'environment_steps':model.num_timesteps,
                                      'accepted':bool(accepted_update),
                                      'applied_fraction':fraction if accepted_update else 0.,'full_update':full_key,
                                      'candidate':key,'retained':accepted_score,
                                      'pose_head_max_change':float((tuned[0]-bases[0]).detach().abs().max()),
                                      'grip_head_max_change':float((tuned[1][3::4]-bases[1][3::4]).detach().abs().max())}),file=report)
            else:
                checkpoint_key=key
            if best is None or checkpoint_key>best:
                best=checkpoint_key
                model.save(a.out/'policy_best.zip',exclude=['train'])
            w.writerow([i+1,model.num_timesteps if a.online else 0,model._n_updates if a.online else 0,score[0],a.development_trials,score[1],round(monotonic()-start),complex_wins,a.development_trials if a.online else None])
            f.flush()
            if a.online:
                elapsed=monotonic()-start
                speed=model.num_timesteps/max(elapsed,.001)
                recent=list(model.ep_success_buffer)
                print('---------------------------------',flush=True)
                print(f'| time/total_timesteps | {model.num_timesteps:>9} |')
                print(f'| train/n_updates      | {model._n_updates:>9} |')
                for key in ('actor_loss','critic_loss','ent_coef'):
                    value=model.logger.name_to_value.get('train/'+key)
                    if value is not None: print(f'| train/{key:<14} | {value:>9.4g} |')
                print(f'| validation/compound  | {complex_wins:>6}/{a.development_trials} |')
                if recent:print(f'| rollout/success_rate | {np.mean(recent):>9.3f} |')
                print(f'| validation/success   | {score[0]:>6}/{a.development_trials} |')
                print(f'[{model.num_timesteps}/1000000] elapsed {elapsed/60:.1f} min, ETA {(1000000-model.num_timesteps)/speed/60:.1f} min',flush=True)
            else:
                print(f'Offline checkpoint {i+1}: validation {score[0]}/{a.development_trials}',flush=True)
    if a.online:complex_env.close()
    train_env.close()
    if train_env is not val:val.close()


if __name__=='__main__':main()
