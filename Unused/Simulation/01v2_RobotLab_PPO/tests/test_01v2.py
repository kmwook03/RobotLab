"""01v2 환경·보상·정책의 계약 시험."""

import numpy as np
import pytest

from pick_place.curriculum import STAGES
from pick_place.env import PickPlaceEnv, load_config
from pick_place.observation import ACTOR_SIZE, PRIVILEGED_SIZE
from pick_place.reward import MAX_STAGE, REWARD_SCALE, StagedReward, stage_value
from pick_place.scene import WRIST_ROLL

GOAL = np.array([0.39, 0.0])


def make_step(**changes):
    judge = dict(success=False, grasped=False, carried=False, in_goal=False, released=False, resting=False,
                 hold_time=0.0, bottom_height=0.0)
    judge.update(changes.pop("judge", {}))
    step = dict(grasp_xyz=np.array([0.30, 0.0, 0.0125]), previous_grasp_xyz=np.array([0.30, 0.0, 0.0125]),
                cube_xyz=np.array([0.30, 0.0, 0.0077]), goal_xy=GOAL, hold_time_s=2.0, cube_yaw=0.0, jaw_heading=0.0,
                jaw_closing_z=0.0, gripper_opening=0.0, cube_speed=0.0, joint_velocity=np.zeros(6),
                action=np.zeros(5), previous_action=np.zeros(5), cube_floor_force=0.0, robot_floor_force=0.0,
                ik_rejected=False, judge=judge)
    step.update(changes)
    return step


def test_stage_values_increase_along_the_task():
    over_goal = np.array([0.39, 0.0, 0.03])
    sequence = [
        make_step(grasp_xyz=np.array([0.24, 0.0, 0.06])),
        make_step(),                                                                       # jaw 사이에 큐브
        make_step(judge=dict(grasped=True)),
        make_step(judge=dict(grasped=True, bottom_height=0.02)),
        make_step(cube_xyz=over_goal, judge=dict(grasped=True, bottom_height=0.014)),
        make_step(cube_xyz=over_goal, judge=dict(grasped=True, carried=True, in_goal=True, bottom_height=0.02)),
        make_step(cube_xyz=over_goal, judge=dict(grasped=True, carried=True, in_goal=True, bottom_height=0.005)),
        make_step(cube_xyz=over_goal, judge=dict(grasped=True, carried=True, in_goal=True, bottom_height=0.0)),
        make_step(cube_xyz=over_goal, gripper_opening=1.0, judge=dict(carried=True, in_goal=True)),
        make_step(cube_xyz=over_goal, judge=dict(carried=True, in_goal=True, released=True, resting=True)),
        make_step(cube_xyz=over_goal, judge=dict(carried=True, in_goal=True, released=True, resting=True, hold_time=1.9)),
        make_step(judge=dict(success=True)),
    ]
    values = [stage_value(s)[0] for s in sequence]
    assert values == sorted(values) and len(set(values)) == len(values), values
    assert values[-1] == MAX_STAGE


def test_finishing_beats_hovering_forever():
    """성공 보상 = 최댓값을 영원히 받는 가치. 어느 단계에서 버텨도 이보다 작다."""
    gamma = 0.99
    reward = StagedReward(gamma)
    success, _ = reward(make_step(judge=dict(success=True)))
    hover, _ = reward(make_step(cube_xyz=np.array([0.39, 0, 0.03]),
                                judge=dict(grasped=True, carried=True, in_goal=True, bottom_height=0.002)))
    assert success == pytest.approx(REWARD_SCALE / (1 - gamma))
    assert hover / (1 - gamma) < 0.75 * success


def test_dragging_does_not_earn_goal_reward():
    near_goal = make_step(cube_xyz=np.array([0.38, 0, 0.0077]), judge=dict(grasped=True, bottom_height=0.0))
    at_start = make_step(judge=dict(grasped=True, bottom_height=0.0))
    assert stage_value(near_goal)[0] == stage_value(at_start)[0]


def test_official_start_matches_seed_and_observation_sizes():
    env = PickPlaceEnv(observation_mode="asymmetric")
    history = load_config()["training"]["observation_history"]
    observation, info = env.reset(seed=3)
    assert observation.shape == (ACTOR_SIZE * history + PRIVILEGED_SIZE,)
    np.testing.assert_allclose(info["start_pose"][:2], [0.275, -0.032], atol=1e-3)      # 01의 seed 3과 같은 배치
    actor_env = PickPlaceEnv()
    actor, _ = actor_env.reset(seed=3)
    np.testing.assert_array_equal(actor, observation[:actor.size])


@pytest.mark.parametrize("stage", [s for s in STAGES if s != "full"])
def test_start_states_survive_sag(stage):
    """처짐을 넣어도 시작 상태가 바로 무너지지 않는다 (같은 행동 유지 0.3 s)."""
    env = PickPlaceEnv()
    env.set_fixed_dynamics(sag_rad_per_nm=0.14)
    held = 0
    for seed in range(6):
        for attempt in range(5):             # 만들지 못한 배치는 full로 대체된다 (release는 시도 16번에 약 9%)
            _, info = env.reset(seed=seed + 100 * attempt, options={"start_stage": stage})
            if info["start_stage"] == stage:
                break
        assert info["start_stage"] == stage
        action = env._previous_action.copy()
        action[4] = action[4] if action[4] else -1.0
        for _ in range(6):
            _, _, terminated, _, info = env.step(action)
            assert not terminated
        held += info["judge"]["grasped"]
    if stage in ("release", "place", "carry"):
        assert held >= 5


def _move_up(compensation: float) -> float:
    env = PickPlaceEnv()
    env.controller.cfg.sag_comp_gain = compensation
    env.set_fixed_dynamics(sag_rad_per_nm=0.14)
    env.reset(seed=0)
    for _ in range(10):                      # 처짐이 자리 잡게 둔다
        env.step(np.array([0, 0, 0, 0, -1.0]))
    start = env.controller.grasp_point()[2]
    for _ in range(10):
        _, _, _, _, info = env.step(np.array([0, 0, 1.0, 0, -1.0]))
    return float(info["grasp_point"][2] - start)


def test_sag_blocks_motion_and_compensation_restores_it():
    """2026-12-12 실물 증상(위로 명령해도 거의 안 올라감)이 재현되고, 보정을 켜면 움직인다."""
    assert _move_up(0.3) > 3 * max(_move_up(0.0), 0.0) and _move_up(0.3) > 0.01


def test_joint_bias_shifts_measured_kinematics_only():
    env = PickPlaceEnv(randomize=True)
    env.reset(seed=1)
    c, s = env.controller, env.scene
    difference = c.measured_joints() - s.joint_positions()
    np.testing.assert_allclose(difference, env._sample["joint_bias"], atol=0.03)
    assert not np.allclose(c.grasp_point(), c.grasp_point(s.data))


def test_roll_target_stays_near_measurement_and_inside_limits():
    env = PickPlaceEnv()
    env.set_fixed_dynamics(command_delay_steps=2)
    env.reset(seed=0)
    for _ in range(60):
        env.step(np.array([0, 0, 0.2, 1.0, -1.0]))
        c = env.controller
        assert abs(c.roll_target - c.measured_joints()[WRIST_ROLL]) <= c.cfg.roll_leash_rad + 0.11
        assert c.roll_target < env.scene.joint_range[WRIST_ROLL, 1]


def test_actions_come_only_from_the_policy():
    """행동 0이면 손끝·손목이 큐브 쪽으로 저절로 움직이지 않는다 (숨은 규칙 기반 제어 없음)."""
    env = PickPlaceEnv()
    _, info = env.reset(seed=5)
    start, roll = info["grasp_point"], env.controller.roll_target
    for _ in range(20):
        _, _, _, _, info = env.step(np.array([0, 0, 0, 0, -1.0]))
    assert np.linalg.norm(info["grasp_point"] - start) < 0.006
    assert env.controller.roll_target == roll


def test_export_matches_training_actor(tmp_path):
    import torch
    from stable_baselines3 import PPO
    from pick_place.policy import AsymmetricPolicy, export_actor, load_actor
    env = PickPlaceEnv(observation_mode="asymmetric")
    size = env.observation_space.shape[0] - PRIVILEGED_SIZE
    model = PPO(AsymmetricPolicy, env, n_steps=16, batch_size=16, device="cpu", policy_kwargs={
        "actor_size": size, "actor_network": [32, 16], "critic_network": [32, 16]})
    export_actor(model, PickPlaceEnv).save(str(tmp_path / "policy_x"))
    loaded = load_actor(tmp_path / "policy_x.zip")
    observation, _ = env.reset(seed=0)
    changed = observation.copy()
    changed[size:] = 0.5                     # 특권 정보를 바꿔도 행동은 같아야 한다
    full, _ = model.predict(observation, deterministic=True)
    np.testing.assert_allclose(model.predict(changed, deterministic=True)[0], full)
    np.testing.assert_allclose(loaded.predict(observation[:size], deterministic=True)[0], full, atol=1e-5)
    assert not torch.allclose(model.policy.predict_values(torch.as_tensor(observation[None])),
                              model.policy.predict_values(torch.as_tensor(changed[None])))
    model.save(str(tmp_path / "ppo_x"))
    with pytest.raises(ValueError):
        load_actor(tmp_path / "ppo_x.zip")


def test_gripper_deadband_keeps_the_last_command():
    env = PickPlaceEnv()
    env.reset(seed=0)
    for value, closed in ((-1.0, False), (0.2, False), (0.4, True), (-0.2, True), (-0.4, False)):
        env.step(np.array([0, 0, 0, 0, value]))
        assert env.controller.close_command is closed
        assert env.controller.observed_action(np.zeros(5))[4] == (1.0 if closed else -1.0)


def test_letting_go_over_the_goal_has_no_reward_valley():
    over_goal = np.array([0.39, 0.0, 0.02])
    held = make_step(cube_xyz=over_goal, judge=dict(grasped=True, carried=True, in_goal=True, bottom_height=0.005))
    falling = make_step(cube_xyz=over_goal, judge=dict(carried=True, in_goal=True, bottom_height=0.004))
    landed = make_step(cube_xyz=over_goal, judge=dict(carried=True, in_goal=True))
    assert stage_value(held)[0] - 1.5 < stage_value(falling)[0] < stage_value(landed)[0]
