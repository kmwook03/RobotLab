"""Direct-action SAC actor with learned motion limits and time-dependent pose adjustments."""
import torch
from torch import nn
from stable_baselines3.sac.policies import SACPolicy

from .direct_actor import LandingPoseActor, PHASES
from .sensor_history import HISTORY_SIZE


class PacedActor(LandingPoseActor):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.speed_limit = nn.Parameter(torch.ones(len(PHASES), 3))
        self.late_offset_mm = nn.Parameter(torch.zeros(len(PHASES), 3))
        self.register_buffer("late_start_step", torch.tensor(120.0))

    def pose_components(self, obs):
        latent, logits, actions, poses = super().pose_components(obs)
        elapsed = (obs[:, HISTORY_SIZE + 2] + 1.0) * 300.0
        fraction = ((elapsed - self.late_start_step) / 12.0).clamp(0, 1)
        offset = self.late_offset_mm * self.step_to_normalized / obs.new_tensor([8., 8., 6.])
        poses = poses + fraction[:, None, None] * offset
        delta = (poses - obs[:, None, 6:9]) / self.step_to_normalized
        limit = self.speed_limit.clamp(0.10, 0.995)
        motion = torch.atanh(torch.maximum(torch.minimum(delta, limit), -limit))
        return latent, logits, torch.cat((motion, actions[:, :, 3:]), dim=2), poses


class PacedPolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        return PacedActor(**self._update_features_extractor(self.actor_kwargs, features_extractor)).to(self.device)
