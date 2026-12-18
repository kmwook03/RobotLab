"""SAC with a behaviour-cloning anchor to a frozen copy of the initial (distilled) actor.

학생 미세조정 전용. student_s13_v2 (BC 항 없음, critic 예열 2만 step)는 actor 고정이 풀린 직후
학습 중 full 성공률이 28%에서 0%로 무너졌다. 아직 부정확한 critic이 증류된 actor를 끌고 갔기 때문으로 본다.

actor 손실에 TD3+BC (Fujimoto & Gu, 2021) 형태의 항을 더한다:

    actor_loss = mean(alpha * log_pi - Q)  +  bc_weight * mean|Q|.detach() * MSE(tanh(mu(s)), tanh(mu_0(s)))

mu_0는 학습 시작 시 actor를 복사해 고정한 것이다 (DAgger로 선생 행동을 모방한 정책).
mean|Q|를 곱해 Q 크기와 무관하게 두 항의 비율이 bc_weight로 정해진다.
TD3+BC의 alpha=2.5가 bc_weight=0.4에 해당한다.
"""

from __future__ import annotations

import copy

import numpy as np
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update
from torch.nn import functional as F


class AnchoredSAC(SAC):
    def __init__(self, *args, bc_weight: float = 0.0, **kwargs) -> None:
        self.bc_weight = float(bc_weight)
        self.anchor_actor = None
        super().__init__(*args, **kwargs)

    def set_anchor(self, actor=None) -> None:
        """Freeze the BC target: a copy of the current actor (call after loading the distilled weights),
        or the given actor-like module (asymmetric: 선생 actor, asymmetric.teacher_anchor)."""
        self.anchor_actor = copy.deepcopy(self.actor) if actor is None else actor
        self.anchor_actor.set_training_mode(False)
        for parameter in self.anchor_actor.parameters():
            parameter.requires_grad_(False)

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "anchor_actor"]

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """stable_baselines3 2.x SAC.train과 같고, actor 손실에 BC anchor 항만 더했다."""
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses, bc_losses = [], [], []
        use_bc = self.bc_weight > 0.0 and self.anchor_actor is not None

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            if use_bc:
                mean_actions, _, _ = self.actor.get_action_dist_params(replay_data.observations)
                with th.no_grad():
                    anchor_mean, _, _ = self.anchor_actor.get_action_dist_params(replay_data.observations)
                bc_loss = F.mse_loss(th.tanh(mean_actions), th.tanh(anchor_mean))
                actor_loss = actor_loss + self.bc_weight * min_qf_pi.abs().mean().detach() * bc_loss
                bc_losses.append(bc_loss.item())
            actor_losses.append(actor_loss.item())
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if bc_losses:
            self.logger.record("train/bc_loss", np.mean(bc_losses))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
