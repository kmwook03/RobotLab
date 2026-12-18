"""Replay simulated servo and camera messages through the four-action lab adapter."""
from pathlib import Path

import numpy as np
import pytest

from pick_place.check_field_replay import RecordedDetector
from pick_place.env import PickPlaceEnv
from pick_place.fused_tracker import configure_observer
from pick_place.runtime import PolicyRuntime
from pick_place.sensor_history import HistoryActor


@pytest.mark.parametrize("seed", [0, 6])
def test_measured_feedback_produces_reference_actions_and_joint_targets(seed):
    policy = Path(__file__).resolve().parents[1] / "policies/policy_best.zip"
    runtime = PolicyRuntime(policy)
    env = PickPlaceEnv()
    try:
        configure_observer(env, runtime.field.model.observer_settings)
        camera = RecordedDetector(env.detector)
        env.detector = camera
        actor = HistoryActor(runtime.field.model)
        observation, _ = env.reset(seed=seed)
        actor.reset()
        runtime.reset(env.scene.data.time, env.scene.joint_positions(), camera.last)
        for _ in range(600):
            out = runtime.step(env.scene.data.time, env.scene.joint_positions(),
                               env.controller.gripper_load(), camera.last)
            if out.status != "running":
                assert out.status == "success"
                break
            expected = actor(observation)
            np.testing.assert_allclose(out.action, expected, rtol=0, atol=1e-6)
            observation, _, done, timeout, _ = env.step(expected)
            np.testing.assert_allclose(out.joint_targets, env.scene.data.ctrl[env.scene.actuator_ids], atol=1e-7)
            if done or timeout:
                break
    finally:
        env.close()
