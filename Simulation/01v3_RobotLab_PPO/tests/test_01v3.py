"""01v3 환경·보상·정책의 계약 시험."""

from pathlib import Path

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


PPO_S1_ACTOR = (Path(__file__).resolve().parents[3] / "Unused" / "Model" / "01v2_RobotLab_PPO" / "policies"
                / "ppo_s1_policy_final.zip")


def _training_model(**kwargs):
    from stable_baselines3 import PPO
    from pick_place.policy import AsymmetricPolicy
    env = PickPlaceEnv(observation_mode="asymmetric")
    size = env.observation_space.shape[0] - PRIVILEGED_SIZE
    t = load_config()["training"]
    networks = kwargs.pop("networks", (t["actor_network"], t["critic_network"]))
    model = PPO(AsymmetricPolicy, env, n_steps=16, batch_size=16, n_epochs=2, device="cpu", seed=0, policy_kwargs={
        "actor_size": size, "actor_network": networks[0], "critic_network": networks[1],
        "log_std_init": float(t["log_std_init"])}, **kwargs)
    return env, model, size


def test_approach_tilt_is_45_degrees():
    env = PickPlaceEnv()
    env.reset(seed=0)
    c, s = env.controller, env.scene
    assert c.cfg.target_tilt_deg == 45.0
    q, error = c.solve_ik(np.array([0.30, 0.02, 0.03]), float(s.data.qpos[s.qpos_addr[WRIST_ROLL]]))
    assert error < 0.001
    from pick_place.controller import IK_JOINTS
    s.data.qpos[s.qpos_addr[list(IK_JOINTS)]] = q
    import mujoco
    mujoco.mj_kinematics(s.model, s.data)
    axis = s.data.site_xmat[s.eef_site].reshape(3, 3) @ c._approach_local
    up = s.base_rotation()[:, 2]
    tilt = np.degrees(np.arccos(np.clip(-axis @ up / np.linalg.norm(axis), -1.0, 1.0)))
    assert abs(tilt - 45.0) < 1.0


@pytest.mark.skipif(not PPO_S1_ACTOR.is_file(), reason="ppo_s1 actor not in the repository")
def test_init_actor_reproduces_the_01v2_actor():
    from stable_baselines3 import PPO
    from pick_place.policy import load_actor, load_actor_weights
    env, model, size = _training_model()
    steps = load_actor_weights(model, PPO_S1_ACTOR)
    assert steps > 1_000_000
    source = PPO.load(str(PPO_S1_ACTOR), device="cpu")
    for seed in range(3):
        observation, _ = env.reset(seed=seed)
        np.testing.assert_allclose(model.predict(observation, deterministic=True)[0],
                                   source.predict(observation[:size], deterministic=True)[0], atol=1e-5)
    with pytest.raises(ValueError):            # 01v2 정책을 01v3 실행에 그대로 쓰면 팔 움직임이 달라진다
        load_actor(PPO_S1_ACTOR)


def test_init_actor_rejects_other_formats(tmp_path):
    from pick_place.policy import export_actor, load_actor_weights
    _, model, _ = _training_model(networks=([32, 16], [32, 16]))
    exported = export_actor(model, PickPlaceEnv)
    exported.environment_version = "pick_place_01"
    exported.save(str(tmp_path / "policy_old"))
    with pytest.raises(ValueError):
        load_actor_weights(model, tmp_path / "policy_old.zip")
    model.save(str(tmp_path / "ppo_x"))
    with pytest.raises(ValueError):            # 학습 모델은 --init으로
        load_actor_weights(model, tmp_path / "ppo_x.zip")
    _, wider, _ = _training_model(networks=([64, 16], [32, 16]))
    export_actor(wider, PickPlaceEnv).save(str(tmp_path / "policy_wide"))
    with pytest.raises(RuntimeError):          # 망 구조가 다르면 복사하지 않는다
        load_actor_weights(model, tmp_path / "policy_wide.zip")


def test_frozen_actor_trains_only_the_critic():
    import torch
    from pick_place.policy import _actor_parameters, set_actor_trainable
    _, model, _ = _training_model(networks=([32, 16], [32, 16]))
    critic = lambda: [p.detach().clone() for p in model.policy.mlp_extractor.value_net.parameters()]  # noqa: E731
    actor = lambda: [p.detach().clone() for p in _actor_parameters(model)]                             # noqa: E731
    set_actor_trainable(model, False)
    actor_before, critic_before = actor(), critic()
    model.learn(total_timesteps=32)
    assert all(torch.equal(a, b) for a, b in zip(actor_before, actor()))
    assert not all(torch.equal(a, b) for a, b in zip(critic_before, critic()))
    set_actor_trainable(model, True)
    model.learn(total_timesteps=32, reset_num_timesteps=False)
    assert not all(torch.equal(a, b) for a, b in zip(actor_before, actor()))


def test_release_penalties_only_after_letting_go():
    from pick_place.reward import penalties
    over_goal = np.array([0.39, 0.0, 0.0077])
    moved = dict(cube_xyz=over_goal + [0.003, 0.0, 0.0], previous_cube_xyz=over_goal,
                 grasp_xyz=np.array([0.39, 0.0, 0.016]), previous_grasp_xyz=np.array([0.39, 0.0, 0.020]))
    carrying = penalties(make_step(**moved, judge=dict(grasped=True, carried=True, in_goal=True)))
    assert carrying["release_push"] == 0.0 and carrying["open_move"] == 0.0
    before_carry = penalties(make_step(**moved, gripper_opening=0.5))
    assert before_carry["release_push"] == 0.0 and before_carry["open_move"] == 0.0
    opening = penalties(make_step(**moved, gripper_opening=0.5, judge=dict(carried=True, in_goal=True)))
    assert opening["release_push"] == pytest.approx(-0.3 * 3.0)       # 큐브 3 mm 밀림
    assert opening["open_move"] == pytest.approx(-0.1 * 4.0)          # 덜 연 채 손 4 mm 이동
    opened = penalties(make_step(**moved, gripper_opening=1.0, judge=dict(carried=True, in_goal=True)))
    assert opened["open_move"] == 0.0 and opened["release_push"] < 0.0  # 다 열고 빠지는 건 괜찮다
    still = dict(moved, cube_xyz=over_goal + [0.0, 0.0, -0.001])        # 수직으로 내려앉기만 함
    assert penalties(make_step(**still, gripper_opening=1.0, judge=dict(carried=True)))["release_push"] == 0.0


def test_friction_randomization_reaches_slippery_cubes():
    r = load_config()["task"]["randomization"]
    assert r["friction_scale"][0] <= 0.4


def test_regrasp_penalty_after_letting_go():
    from pick_place.reward import penalties
    assert penalties(make_step(regrasp=True))["regrasp"] == pytest.approx(-0.5)
    assert penalties(make_step())["regrasp"] == 0.0
    env = PickPlaceEnv()
    for seed in range(10):
        _, start = env.reset(seed=seed, options={"start_stage": "retreat"})      # 운반 인정, 그리퍼 열림
        if start["start_stage"] != "retreat" or env.controller.close_command:
            continue
        hold, close = np.zeros(5), np.array([0.0, 0.0, 0.0, 0.0, 1.0])
        _, _, _, _, info = env.step(hold)
        assert info["reward_terms"].get("regrasp", 0.0) == 0.0          # 열어 둔 채로는 벌점 없음
        _, _, _, _, info = env.step(close)
        assert info["reward_terms"]["regrasp"] < 0.0                    # 놓은 뒤 다시 닫으면 벌점
        return
    pytest.fail("no retreat start with an open gripper")


def test_delay_randomization_reaches_slow_arms():
    p = load_config()["task"]["randomization"]["command_delay_probabilities"]
    assert len(p) == 3 and sum(p) == pytest.approx(1.0) and p[2] >= 0.4
