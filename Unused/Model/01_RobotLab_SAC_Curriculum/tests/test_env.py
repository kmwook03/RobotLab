"""Environment contract tests: spawn ranges, determinism, spaces, time limit."""

import numpy as np
import pytest

from pick_place.env import PickPlaceEnv


@pytest.fixture(scope="module")
def env():
    environment = PickPlaceEnv()
    yield environment
    environment.close()


def test_spawn_matches_common_start_condition(env):
    for seed in range(50):
        _, info = env.reset(seed=seed)
        x, y, yaw = info["start_pose"]
        assert 0.270 <= x <= 0.330 and -0.060 <= y <= 0.060 and -np.pi <= yaw <= np.pi
        cube = info["cube_position"]
        assert np.allclose(cube[:2], (x, y), atol=1e-6)
        assert not info["judge"]["grasped"]


def test_same_seed_same_episode(env):
    def rollout(seed):
        obs, _ = env.reset(seed=seed)
        trajectory = [obs]
        rng = np.random.default_rng(0)
        for _ in range(40):
            obs, *_ = env.step(rng.uniform(-1, 1, 5))
            trajectory.append(obs)
        return np.array(trajectory)
    assert np.array_equal(rollout(3), rollout(3))


def test_spaces(env):
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert env.action_space.shape == (5,)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert {"is_success", "termination_reason", "stage", "sim_time"} <= set(info)


def test_thirty_second_physical_time_limit(env):
    env.reset(seed=0)
    steps, truncated, terminated = 0, False, False
    while not (truncated or terminated):
        _, _, terminated, truncated, info = env.step(np.zeros(5))
        steps += 1
    assert truncated and info["termination_reason"] == "timeout"
    assert info["sim_time"] == pytest.approx(30.0, abs=1e-6)
    assert steps == round(30.0 / env.control_dt)
