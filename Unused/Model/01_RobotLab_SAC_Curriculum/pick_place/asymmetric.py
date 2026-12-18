"""Asymmetric actor-critic for the student: the actor sees only real-robot observations, the critic also
sees privileged simulation state (Pinto et al., 2018).

    python -m pick_place.train --role asymmetric \\
        --init-policy outputs/<distill_run>/policy_best.zip --teacher outputs/<teacher_run>/policy_final.zip

관측 (env observation_mode="asymmetric", 길이 = 29 x history + 16)

    [ 학생 관측 history개 (오래된 것 -> 최신) | 특권 정보 16 ]
                              └──── 최신 학생 관측 29 + 특권 16 = 선생 관측 45 (연속 구간)

    actor  : 앞의 학생 관측 부분만 본다 (StudentSlice). 증류된 학생 actor와 입력이 같아 가중치를 그대로 쓴다.
    critic : 전부 보되 순서를 [선생 관측 45 | 이전 학생 관측]으로 바꾼다 (CriticView). 선생 critic을 이식하고
             이전 학생 관측에 대한 첫 층 가중치는 0으로 둔다 -> 시작할 때 Q가 선생 Q와 같고, 학습하며 이력을 쓴다.
             critic이 상태만 보면 부분관측에서 정책 경사가 편향될 수 있어 (Baisero & Amato, 2022) 이력도 준다.

학습이 끝난 actor는 학생 전용 SAC 정책(입력 29 x history)으로 내보낸다 (export_student). 평가·runtime·ROS 노드는
기존 학생 정책과 똑같이 쓴다. critic은 학습에만 쓰이므로 실물 배포에 영향이 없다.

도입 이유 (2026-12-09): 학생은 DAgger·SAC 미세조정 모두 45–56%에서 정체했다. 미세조정의 critic도 학생 관측만 보아
파지·접촉 여부를 몰라 Q가 부정확했고, student_s13_v2는 그 critic에 끌려 붕괴했다.
"""

from __future__ import annotations

import copy
from typing import Optional

import gymnasium as gym
import torch as th
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import SACPolicy

from .observation import PRIVILEGED_SIZE, STUDENT_SIZE, TEACHER_SIZE


def asymmetric_size(history: int) -> int:
    return STUDENT_SIZE * int(history) + PRIVILEGED_SIZE


class StudentSlice(BaseFeaturesExtractor):
    """actor 입력: 관측 앞의 학생 관측 부분 (student_size)."""

    def __init__(self, observation_space: gym.spaces.Box, student_size: int, frame_size: int = STUDENT_SIZE) -> None:
        super().__init__(observation_space, features_dim=int(student_size))
        self.student_size = int(student_size)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return observations[:, :self.student_size]


class TeacherSlice(BaseFeaturesExtractor):
    """선생 actor 입력: 최신 학생 관측 + 특권 정보 (관측 끝의 TEACHER_SIZE 구간)."""

    def __init__(self, observation_space: gym.spaces.Box, student_size: int, frame_size: int = STUDENT_SIZE) -> None:
        super().__init__(observation_space, features_dim=TEACHER_SIZE)
        self.start = int(student_size) - int(frame_size)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return observations[:, self.start:]


class CriticView(BaseFeaturesExtractor):
    """critic 입력: [선생 관측 45 | 이전 학생 관측]. 길이는 관측과 같고 순서만 바뀐다."""

    def __init__(self, observation_space: gym.spaces.Box, student_size: int, frame_size: int = STUDENT_SIZE) -> None:
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))
        self.start = int(student_size) - int(frame_size)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return th.cat((observations[:, self.start:], observations[:, :self.start]), dim=1)


class AsymmetricSACPolicy(SACPolicy):
    """SACPolicy with a student-only actor and a privileged critic.

    features_extractor_class=CriticView, features_extractor_kwargs={"student_size": ...}로 만든다.
    critic(과 target)은 기본 extractor(CriticView)를, actor는 StudentSlice를 쓴다. 두 extractor 모두
    매개변수가 없으므로 actor의 state_dict는 학생 전용 SAC actor와 키·모양이 같다.
    """

    def make_actor(self, features_extractor: Optional[BaseFeaturesExtractor] = None):
        extractor = StudentSlice(self.observation_space, **self.features_extractor_kwargs)
        return super().make_actor(extractor)


def policy_kwargs(history: int, net_arch: list[int]) -> dict:
    return {
        "net_arch": list(net_arch),
        "features_extractor_class": CriticView,
        "features_extractor_kwargs": {"student_size": STUDENT_SIZE * int(history), "frame_size": STUDENT_SIZE},
        "share_features_extractor": False,
    }


@th.no_grad()
def transplant_teacher_critic(model: SAC, teacher: SAC) -> None:
    """선생 critic(입력 = 선생 관측 45 + 행동)을 비대칭 critic(입력 = CriticView 출력 + 행동)에 옮긴다.

    첫 층: 선생 관측 열은 그대로, 이전 학생 관측 열은 0, 행동 열은 그대로. 나머지 층은 그대로 복사.
    그래서 이식 직후 Q(관측, 행동)는 선생 Q(선생 관측, 행동)와 같다.
    """
    critic, source = model.policy.critic, teacher.policy.critic
    if len(critic.q_networks) != len(source.q_networks):
        raise ValueError("critic count differs from the teacher")
    features = critic.features_extractor.features_dim
    for q_net, q_source in zip(critic.q_networks, source.q_networks):
        first, first_source = q_net[0], q_source[0]
        actions = first_source.in_features - TEACHER_SIZE
        if first.in_features != features + actions or first.out_features != first_source.out_features:
            raise ValueError(f"cannot transplant critic: {first} <- {first_source}")
        first.weight.zero_()
        first.weight[:, :TEACHER_SIZE] = first_source.weight[:, :TEACHER_SIZE].to(first.weight.device)
        first.weight[:, features:] = first_source.weight[:, TEACHER_SIZE:].to(first.weight.device)
        first.bias.copy_(first_source.bias.to(first.bias.device))
        rest = {k: v.to(first.weight.device) for k, v in q_source.state_dict().items() if not k.startswith("0.")}
        q_net.load_state_dict({**{k: v for k, v in q_net.state_dict().items() if k.startswith("0.")}, **rest})
    model.policy.critic_target.load_state_dict(critic.state_dict())


def teacher_anchor(model: SAC, teacher: SAC):
    """선생 actor를 비대칭 관측에서 바로 쓰도록 extractor만 바꾼 고정 사본 (BC 대상)."""
    anchor = copy.deepcopy(teacher.policy.actor)
    anchor.features_extractor = TeacherSlice(model.observation_space,
                                             **model.policy.features_extractor_kwargs)
    anchor.observation_space = model.observation_space
    return anchor.to(model.device)


def export_student(model: SAC, history: int, environment_version: str) -> SAC:
    """actor만 가진 학생 전용 SAC 정책 (입력 = 학생 관측 history개). 평가·runtime·ROS 노드가 그대로 읽는다."""
    from .env import PickPlaceEnv          # 순환 import 방지

    env = PickPlaceEnv(observation_mode="student", student_history=history)
    try:
        student = SAC("MlpPolicy", env, buffer_size=1, learning_starts=0, device="cpu",
                      policy_kwargs={"net_arch": model.policy.net_arch})
    finally:
        env.close()
    student.policy.actor.load_state_dict({k: v.cpu() for k, v in model.policy.actor.state_dict().items()})
    student.environment_version = environment_version
    student.observation_mode = "student"
    student.student_history = int(history)
    student.trained_as = "asymmetric"
    return student
