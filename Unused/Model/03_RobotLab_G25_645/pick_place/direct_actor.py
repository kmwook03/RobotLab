"""Learned mixture of direct-action heads. Only sensor history enters the actor."""
import torch
from torch import nn
from stable_baselines3.sac.policies import Actor, SACPolicy, LOG_STD_MIN, LOG_STD_MAX

PHASES=('hover','descend','close','lift','carry','lower','release','retreat','recover')


class MixtureActor(Actor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width=self.mu.in_features
        self.router=nn.Sequential(nn.Linear(width,128), nn.ReLU(), nn.Linear(128,len(PHASES)))
        self.heads=nn.Linear(width,len(PHASES)*4)
        nn.init.zeros_(self.heads.weight)
        nn.init.zeros_(self.heads.bias)

    def components(self,obs):
        latent=self.latent_pi(self.extract_features(obs,self.features_extractor))
        logits=self.router(latent)
        heads=self.mu(latent).unsqueeze(1)+self.heads(latent).reshape(-1,len(PHASES),4)
        return latent,logits,heads

    def get_action_dist_params(self,obs):
        latent,logits,heads=self.components(obs)
        weights=(logits*2).softmax(dim=1)
        mean=(weights.unsqueeze(2)*heads).sum(dim=1)
        return mean,self.log_std(latent).clamp(LOG_STD_MIN,LOG_STD_MAX),{}


class MixturePolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return MixtureActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)

class PoseActor(MixtureActor):
    """Learn target positions in normalized base coordinates, then convert to a bounded displacement."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width=self.mu.in_features
        self.pose_bias=nn.Linear(width,len(PHASES)*3)
        self.pose_linear=nn.Linear(6,len(PHASES)*3,bias=False)
        nn.init.zeros_(self.pose_bias.weight)
        nn.init.zeros_(self.pose_bias.bias)
        nn.init.zeros_(self.pose_linear.weight)
        # Identity initialization means hold current position before demonstrations.
        with torch.no_grad():
            for i in range(len(PHASES)):
                self.pose_linear.weight[3*i:3*i+3,:3].copy_(torch.eye(3))
        self.register_buffer('step_to_normalized',torch.tensor([.008/.115,.008/.12,.006/.04]))

    def pose_components(self,obs):
        latent,logits,heads=super().components(obs)
        coordinates=torch.cat((obs[:,6:9],obs[:,10:13]),dim=1)
        poses=(self.pose_linear(coordinates)+self.pose_bias(latent)).reshape(-1,len(PHASES),3)
        delta=(poses-obs[:,None,6:9])/self.step_to_normalized
        actions=torch.cat((delta.clamp(-4,4),heads[:,:,3:]),dim=2)
        return latent,logits,actions,poses

    def components(self,obs):
        latent,logits,actions,_=self.pose_components(obs)
        return latent,logits,actions


class PosePolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return PoseActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)

class MemoryPoseActor(PoseActor):
    """Use the learned sensory memory as an initial gating prior for learned pose heads."""
    def pose_components(self,obs):
        latent,logits,heads,poses=super().pose_components(obs)
        logits=logits+6*obs[:,-12:-3]
        delta=(poses-obs[:,None,6:9])/self.step_to_normalized
        # Inverse squashing gives the deterministic policy the same bounded pose step as the servo.
        movement=torch.atanh(delta.clamp(-.995,.995))
        return latent,logits,torch.cat((movement,heads[:,:,3:]),dim=2),poses


class MemoryPosePolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return MemoryPoseActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)

class JawPoseActor(MemoryPoseActor):
    """Learn how measured joint angles affect the target pose of each direct-action head."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer('jaw_projection',torch.zeros(5,32))
        self.register_buffer('jaw_map',torch.zeros(70,2))
        self.jaw_pose=nn.Linear(2,len(PHASES)*3,bias=False)
        nn.init.zeros_(self.jaw_pose.weight)

    def projected_axis(self,obs):
        q=obs[:,:5]
        z=q@self.jaw_projection
        b=torch.cat((q,z.cos(),z.sin(),torch.ones_like(q[:,:1])),dim=1)
        return b@self.jaw_map

    def pose_components(self,obs):
        latent,logits,heads,poses=super().pose_components(obs)
        poses=poses+self.jaw_pose(self.projected_axis(obs)).reshape(-1,len(PHASES),3)
        movement=torch.atanh(((poses-obs[:,None,6:9])/self.step_to_normalized).clamp(-.995,.995))
        return latent,logits,torch.cat((movement,heads[:,:,3:]),dim=2),poses


class JawPosePolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return JawPoseActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)


class TemporalJawActor(JawPoseActor):
    """Learn gripper logits from the elapsed time in the inferred sensor state."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.grip_transient=nn.Linear(1,len(PHASES),bias=False)
        nn.init.zeros_(self.grip_transient.weight)

    def pose_components(self,obs):
        latent,logits,actions,poses=super().pose_components(obs)
        age=(obs[:,-3:-2]+1)*5.
        transient=self.grip_transient(torch.exp(-age/4.)).unsqueeze(-1)
        return latent,logits,torch.cat((actions[:,:,:3],actions[:,:,3:]+transient),dim=2),poses


class TemporalJawPolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return TemporalJawActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)


class LandingPoseActor(TemporalJawActor):
    """Learn pose targets as functions of measured grasp geometry and cube orientation."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        from .learned_memory import LANDING_SENSORS
        n=len(LANDING_SENSORS)
        self.register_buffer('landing_columns',torch.tensor(LANDING_SENSORS))
        self.register_buffer('landing_pairs',torch.triu_indices(n,n))
        self.register_buffer('landing_center',torch.zeros(n))
        self.register_buffer('landing_spread',torch.ones(n))
        self.landing_head=nn.Linear(1+n+n*(n+1)//2,2*len(PHASES),bias=False)
        nn.init.zeros_(self.landing_head.weight)

    def pose_components(self,obs):
        latent,logits,heads,poses=super().pose_components(obs)
        z=((obs[:,self.landing_columns]-self.landing_center)/self.landing_spread).clamp(-3,3)
        i,j=self.landing_pairs
        basis=torch.cat((torch.ones_like(z[:,:1]),z,z[:,i]*z[:,j]),dim=1)
        correction=self.landing_head(basis).reshape(-1,len(PHASES),2).clamp(-5,5)
        xy=poses[:,:,:2]+(correction/8.)*self.step_to_normalized[:2]
        poses=torch.cat((xy,poses[:,:,2:]),dim=2)
        movement=torch.atanh(((poses-obs[:,None,6:9])/self.step_to_normalized).clamp(-.995,.995))
        return latent,logits,torch.cat((movement,heads[:,:,3:]),dim=2),poses


class LandingPosePolicy(SACPolicy):
    def make_actor(self,features_extractor=None):
        return LandingPoseActor(**self._update_features_extractor(self.actor_kwargs,features_extractor)).to(self.device)
