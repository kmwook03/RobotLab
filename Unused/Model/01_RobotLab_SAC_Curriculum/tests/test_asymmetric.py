"""Asymmetric actor-critic: the actor ignores privileged state, the critic starts as the teacher's critic,
and the exported student policy behaves exactly like the trained actor."""

import numpy as np
import pytest
import torch as th
from stable_baselines3 import SAC

from pick_place import ENVIRONMENT_VERSION
from pick_place.anchored_sac import AnchoredSAC
from pick_place import asymmetric
from pick_place.env import PickPlaceEnv
from pick_place.observation import PRIVILEGED_SIZE, STUDENT_SIZE, TEACHER_SIZE

HISTORY = 4
STUDENT = STUDENT_SIZE * HISTORY


@pytest.fixture(scope="module")
def asym_env():
    environment = PickPlaceEnv(observation_mode="asymmetric", student_history=HISTORY)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def teacher():
    environment = PickPlaceEnv(observation_mode="teacher")
    model = SAC("MlpPolicy", environment, buffer_size=1, seed=1, device="cpu",
                policy_kwargs={"net_arch": [64, 64]})
    model.observation_mode, model.environment_version = "teacher", ENVIRONMENT_VERSION
    return model


@pytest.fixture(scope="module")
def model(asym_env, teacher):
    agent = AnchoredSAC(asymmetric.AsymmetricSACPolicy, asym_env, buffer_size=1, seed=0, device="cpu",
                        bc_weight=0.4, policy_kwargs=asymmetric.policy_kwargs(HISTORY, [64, 64]))
    asymmetric.transplant_teacher_critic(agent, teacher)
    agent.set_anchor(asymmetric.teacher_anchor(agent, teacher))
    return agent


def test_layout_ends_with_the_teacher_observation(asym_env):
    obs, _ = asym_env.reset(seed=0)
    for _ in range(3):
        obs, *_ = asym_env.step(np.array([0.3, -0.2, -0.5, 0.1, -1.0]))
    assert obs.shape == (asymmetric.asymmetric_size(HISTORY),) == (STUDENT + PRIVILEGED_SIZE,)
    views = asym_env.last_observations()
    assert np.array_equal(obs[:STUDENT], views["student"])
    assert np.array_equal(obs[-TEACHER_SIZE:], views["teacher"])


def test_actor_ignores_privileged_state(model, asym_env):
    obs, _ = asym_env.reset(seed=1)
    changed = obs.copy()
    changed[STUDENT:] = -changed[STUDENT:]
    a, _ = model.predict(obs, deterministic=True)
    b, _ = model.predict(changed, deterministic=True)
    assert np.array_equal(a, b)
    q = lambda o: th.cat(model.critic(th.as_tensor(o[None]), th.as_tensor(a[None])), 1)
    assert not th.allclose(q(obs), q(changed))                         # critic은 특권 정보를 본다


def test_transplanted_critic_equals_the_teacher_critic(model, teacher, asym_env):
    obs, _ = asym_env.reset(seed=2)
    obs[:STUDENT - STUDENT_SIZE] = np.random.default_rng(0).uniform(-1, 1, STUDENT - STUDENT_SIZE)   # 이전 관측은 무시
    action = th.as_tensor(np.random.default_rng(1).uniform(-1, 1, (1, 5)), dtype=th.float32)
    with th.no_grad():
        ours = th.cat(model.critic(th.as_tensor(obs[None]), action), 1)
        target = th.cat(model.critic_target(th.as_tensor(obs[None]), action), 1)
        theirs = th.cat(teacher.critic(th.as_tensor(obs[None, -TEACHER_SIZE:]), action), 1)
    assert th.allclose(ours, theirs, atol=1e-5) and th.allclose(target, theirs, atol=1e-5)


def test_teacher_anchor_acts_like_the_teacher(model, teacher, asym_env):
    obs, _ = asym_env.reset(seed=3)
    with th.no_grad():
        anchor, _, _ = model.anchor_actor.get_action_dist_params(th.as_tensor(obs[None]))
        original, _, _ = teacher.actor.get_action_dist_params(th.as_tensor(obs[None, -TEACHER_SIZE:]))
    assert th.allclose(anchor, original)


def test_exported_student_matches_the_actor_and_loads_for_evaluation(model, asym_env, tmp_path):
    from pick_place.evaluate import load_policy
    student = asymmetric.export_student(model, HISTORY, ENVIRONMENT_VERSION)
    path = tmp_path / "policy_best.zip"
    student.save(str(path))
    env = PickPlaceEnv()

    class Args:
        scripted, policy, run, model = False, str(path), None, None
    policy, _, _ = load_policy(Args, env)
    assert env.observation_mode == "student" and env.student_history == HISTORY
    obs, _ = asym_env.reset(seed=4)
    for _ in range(5):
        expected, _ = model.predict(obs, deterministic=True)
        assert np.allclose(policy(obs[:STUDENT]), expected, atol=1e-6)
        obs, *_ = asym_env.step(expected)


def test_a_few_gradient_steps_run(asym_env, teacher):
    agent = AnchoredSAC(asymmetric.AsymmetricSACPolicy, asym_env, buffer_size=500, learning_starts=50, batch_size=32,
                        seed=0, device="cpu", bc_weight=0.4, policy_kwargs=asymmetric.policy_kwargs(HISTORY, [64, 64]))
    asymmetric.transplant_teacher_critic(agent, teacher)
    agent.set_anchor(asymmetric.teacher_anchor(agent, teacher))
    agent.learn(total_timesteps=120)
    assert agent._n_updates > 0
