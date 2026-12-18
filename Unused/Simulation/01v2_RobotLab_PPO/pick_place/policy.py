"""Asymmetric actor-critic policy for SB3 PPO, and the exported actor-only policy used for evaluation and the robot.

학습 모델 관측 = [actor 관측 이력 | 특권 정보]. actor 망은 앞부분만, critic 망은 전부 본다.
학습 모델은 ppo_*.zip, 배포 정책은 policy_*.zip (actor 관측만 입력, 특권 정보 없음).
"""

from __future__ import annotations

from pathlib import Path

import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor
from torch import nn

from . import ENVIRONMENT_VERSION


class ActorSlice(BaseFeaturesExtractor):
    """actor 입력: 관측 앞의 actor 관측 부분."""

    def __init__(self, observation_space, actor_size: int) -> None:
        super().__init__(observation_space, features_dim=int(actor_size))
        self.actor_size = int(actor_size)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return observations[:, :self.actor_size]


class _AsymmetricExtractor(nn.Module):
    """SB3 MlpExtractor와 같은 인터페이스. 입력 크기가 다른 actor·critic 망."""

    def __init__(self, actor_in: int, critic_in: int, actor_net: list[int], critic_net: list[int]) -> None:
        super().__init__()

        def build(size: int, layers: list[int]) -> nn.Sequential:
            modules: list[nn.Module] = []
            for width in layers:
                modules += [nn.Linear(size, width), nn.ELU()]
                size = width
            return nn.Sequential(*modules)

        self.policy_net, self.value_net = build(actor_in, actor_net), build(critic_in, critic_net)
        self.latent_dim_pi, self.latent_dim_vf = actor_net[-1], critic_net[-1]

    def forward(self, features):
        actor, critic = features if isinstance(features, tuple) else (features, features)
        return self.policy_net(actor), self.value_net(critic)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class AsymmetricPolicy(ActorCriticPolicy):
    """actor_size가 관측 전체 길이와 같으면 actor·critic이 같은 입력을 본다 (배포용 내보내기)."""

    def __init__(self, observation_space, action_space, lr_schedule, *args, actor_size: int,
                 actor_network: list[int], critic_network: list[int], **kwargs) -> None:
        self._actor_size = int(actor_size)
        self._networks = (list(actor_network), list(critic_network))
        kwargs.update(share_features_extractor=False, features_extractor_class=FlattenExtractor)
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.pi_features_extractor = ActorSlice(self.observation_space, self._actor_size)
        self.features_extractor = self.pi_features_extractor
        self.mlp_extractor = _AsymmetricExtractor(self._actor_size, self.observation_space.shape[0],
                                                  *self._networks).to(self.device)

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(actor_size=self._actor_size, actor_network=self._networks[0], critic_network=self._networks[1])
        for name in ("net_arch", "features_extractor_class", "features_extractor_kwargs"):
            data.pop(name, None)
        return data


def export_actor(model: PPO, env_factory) -> PPO:
    """actor 가중치만 가진 정책. env_factory()는 observation_mode="actor" 환경을 만든다. critic은 작은 빈 망이다."""
    env = env_factory()
    actor_network = model.policy._networks[0]
    exported = PPO(AsymmetricPolicy, env, device="cpu", n_steps=8, batch_size=8, policy_kwargs={
        "actor_size": env.observation_space.shape[0], "actor_network": actor_network, "critic_network": [8]})
    exported.policy.mlp_extractor.policy_net.load_state_dict(
        {k: v.cpu() for k, v in model.policy.mlp_extractor.policy_net.state_dict().items()})
    exported.policy.action_net.load_state_dict({k: v.cpu() for k, v in model.policy.action_net.state_dict().items()})
    with th.no_grad():
        exported.policy.log_std.copy_(model.policy.log_std.cpu())
    exported.environment_version = ENVIRONMENT_VERSION
    exported.observation_mode = "actor"
    exported.num_timesteps = model.num_timesteps
    return exported


def load_actor(path: str | Path) -> PPO:
    """policy_*.zip을 읽고 이 환경용 배포 정책인지 확인한다."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Policy not found: {path}")
    model = PPO.load(str(path), device="cpu")
    if getattr(model, "environment_version", None) != ENVIRONMENT_VERSION:
        raise ValueError(f"{path.name}: trained on {getattr(model, 'environment_version', None)}, "
                         f"this package is {ENVIRONMENT_VERSION}")
    if getattr(model, "observation_mode", None) != "actor":
        raise ValueError(f"{path.name} is a training model; use the exported policy_*.zip")
    return model
