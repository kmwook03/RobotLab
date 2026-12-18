"""SAC policy contract: the policy outputs the EE motion and gripper; curriculum; potential reward."""

import numpy as np
import pytest

from pick_place.curriculum import CurriculumScheduler
from pick_place.env import PickPlaceEnv
from pick_place.observation import STUDENT_SIZE, TEACHER_SIZE
from pick_place.reward import POTENTIAL, potential
from pick_place.scene import WRIST_ROLL


@pytest.fixture(scope="module")
def env():
    environment = PickPlaceEnv()
    yield environment
    environment.close()


# ------------------------------------------------------------------ action: the policy decides
def test_wrist_roll_moves_only_when_the_policy_asks(env):
    env.reset(seed=0)
    roll = env.scene.data.qpos[env.scene.qpos_addr[WRIST_ROLL]]
    for _ in range(10):                                   # gripper open, cube yaw -165°: no automatic alignment
        env.step(np.zeros(5))
    assert env.controller.roll_target == pytest.approx(roll)
    env.step(np.array([0.0, 0.0, 0.0, 1.0, -1.0]))
    step = min(env.controller.cfg.roll_action_scale_rad, env.controller.max_step_rad[WRIST_ROLL])   # 속도 제한 안에서
    assert env.controller.roll_target == pytest.approx(roll + step)


def test_gripper_closes_only_on_policy_command(env):
    env.reset(seed=0)
    for _ in range(5):
        env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0]))
    assert not env.controller.close_command
    env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert env.controller.close_command


def test_workspace_floor_keeps_grasp_point_above_cube_center_plus_4mm(env):
    env.reset(seed=0)
    for _ in range(60):
        env.step(np.array([0.0, 0.0, -1.0, 0.0, -1.0]))
    assert env.controller.grasp_point()[2] >= 0.012 - 1e-3


# ------------------------------------------------------------------ observations
def test_student_and_teacher_observations():
    student = PickPlaceEnv()
    teacher = PickPlaceEnv(observation_mode="teacher")
    s_obs, _ = student.reset(seed=4)
    t_obs, _ = teacher.reset(seed=4)
    assert s_obs.shape == (STUDENT_SIZE,) and t_obs.shape == (TEACHER_SIZE,)
    assert student.observation_space.contains(s_obs) and teacher.observation_space.contains(t_obs)
    assert np.array_equal(t_obs[:STUDENT_SIZE], s_obs)    # 특권 정보는 뒤에 덧붙기만 한다
    views = teacher.last_observations()
    assert np.array_equal(views["student"], s_obs)


# ------------------------------------------------------------------ curriculum
def test_default_reset_is_the_official_start(env):
    _, info = env.reset(seed=0)
    assert info["start_stage"] == "full"
    x, y, yaw = info["start_pose"]
    assert (round(x, 4), round(y, 4), round(np.degrees(yaw), 1)) == (0.3082, -0.0276, -165.2)   # 01과 같은 배치


@pytest.mark.parametrize("stage", ["release", "place", "carry"])
def test_held_start_states(env, stage):
    generated = 0
    for seed in range(5):
        _, info = env.reset(seed=seed, options={"start_stage": stage})
        if info["start_stage"] != stage:                  # 생성 실패 시 full로 대체 (release는 드물게 발생)
            assert info["start_stage"] == "full"
            continue
        generated += 1
        judge = info["judge"]
        assert judge["grasped"] and judge["lifted"] and info["grasp_estimate"]
        assert judge["carried"] == (stage in ("release", "place"))
        assert judge["bottom_height"] >= (0.0002 if stage == "release" else 0.005)
    assert generated >= 4


def test_grasp_start_state_is_open_above_the_cube(env):
    _, info = env.reset(seed=3, options={"start_stage": "grasp"})
    assert info["start_stage"] == "grasp"
    assert not info["judge"]["grasped"] and not env.controller.close_command
    assert info["grasp_point"][2] > info["cube_position"][2]


@pytest.mark.parametrize("stage, max_distance", [("close", 0.010), ("descend", 0.022)])
def test_close_and_descend_start_open_next_to_the_cube(env, stage, max_distance):
    """carry(쥔 상태)와 grasp(2–4.5 cm 위) 사이 간극을 메우는 단계: 그리퍼는 열려 있고 큐브에 가깝다."""
    for seed in range(5):
        _, info = env.reset(seed=seed, options={"start_stage": stage})
        assert info["start_stage"] == stage
        assert not info["judge"]["grasped"] and not env.controller.close_command
        assert np.linalg.norm(info["grasp_point"] - info["cube_position"]) < max_distance


def test_closing_from_the_close_stage_grasps_the_cube(env):
    """close 단계는 닫고 들어 올리기만 남은 상태여야 한다."""
    lifted = 0
    for seed in range(5):
        env.reset(seed=seed, options={"start_stage": "close"})
        for t in range(30):
            _, _, _, _, info = env.step(np.array([0.0, 0.0, 1.0 if t >= 10 else 0.0, 0.0, 1.0]))
        lifted += info["judge"]["grasped"] and info["judge"]["lifted"]
    assert lifted >= 4


def test_curriculum_time_limit(env):
    env.reset(seed=1, options={"start_stage": "place"})
    truncated = terminated = False
    while not (truncated or terminated):
        _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))   # 들고 버티기
    assert truncated and info["sim_time"] == pytest.approx(env._time_limits["place"], abs=1e-6)
    assert env._time_limits["place"] < 30.0


def test_curriculum_hold_time_is_short_only_before_full(env):
    assert env._hold_times["release"] < env._hold_times["full"] == env.judge.cfg.hold_time == 2.0
    for seed in range(10):                                # release 생성은 시도당 약 17%라 드물게 full로 대체된다
        _, info = env.reset(seed=seed, options={"start_stage": "release"})
        if info["start_stage"] == "release":
            break
    assert info["start_stage"] == "release"
    for t in range(100):                                  # 열고 그대로 있기
        _, _, terminated, truncated, info = env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0]))
        if terminated or truncated:
            break
    assert info["is_success"] and info["sim_time"] < 0.5
    env.reset(seed=0)                                     # full은 다시 공식 2 s
    assert env.judge._hold_time == 2.0 and env._reward.hold_time_s == 2.0


def test_scheduler_advances_and_keeps_earlier_stages():
    scheduler = CurriculumScheduler(["place", "carry", "full"], 0.6, 10, 0.6)
    assert scheduler.probabilities() == {"place": 1.0}
    for _ in range(9):
        assert not scheduler.record("place", True)
    assert scheduler.record("place", True)
    assert scheduler.probabilities() == pytest.approx({"place": 0.4, "carry": 0.6})
    for _ in range(10):
        scheduler.record("carry", True)
    assert scheduler.frontier == "full"
    assert sum(scheduler.probabilities().values()) == pytest.approx(1.0)


# ------------------------------------------------------------------ potential reward
def _judge(**kw):
    base = dict(grasped=False, lifted=False, carried=False, in_goal=False, released=False, resting=False,
                hold_time=0.0, bottom_height=0.0)
    base.update(kw)
    return base


def _step(judge, grasp, cube):
    return {"after": {"grasp_xyz": np.array(grasp), "cube_xyz": np.array(cube), "goal_xyz": np.array([0.39, 0, 0])},
            "judge": judge, "cube_yaw": 0.0, "jaw_heading": 0.0}


def test_potential_increases_along_the_task():
    goal = [0.39, 0.0, 0.0077]
    reach, _ = potential(_step(_judge(), [0.30, 0, 0.0077], [0.30, 0, 0.0077]))
    held, _ = potential(_step(_judge(grasped=True, lifted=True, bottom_height=0.03), [0.30, 0, 0.04], [0.30, 0, 0.04]))
    over_goal, _ = potential(_step(_judge(grasped=True, lifted=True, carried=True, bottom_height=0.03),
                                   [0.39, 0, 0.04], [0.39, 0, 0.04]))
    lowered, _ = potential(_step(_judge(grasped=True, lifted=True, carried=True, in_goal=True, bottom_height=0.0),
                                 goal, goal))
    opening, _ = potential(_step(_judge(lifted=True, carried=True, in_goal=True, bottom_height=0.0), goal, goal))
    placed, _ = potential(_step(_judge(lifted=True, carried=True, in_goal=True, released=True, resting=True),
                                goal, goal))
    held_long, _ = potential(_step(_judge(lifted=True, carried=True, in_goal=True, released=True, resting=True,
                                          hold_time=2.0), goal, goal))
    assert reach < held < over_goal < lowered < opening < placed < held_long


def test_approach_potential_prefers_jaws_around_the_cube():
    """mm 단위 접근에도 potential이 오르고, 닫힘축이 팔 평면 안에 놓인 정렬 해는 덜 받는다."""
    cube = [0.30, 0.0, 0.0077]
    def phi(offset, closing_z=0.0):
        step = _step(_judge(), [0.30, 0.0, 0.0077 + offset], cube)
        step["jaw_closing_z"] = closing_z
        return potential(step)[0]
    assert phi(0.0) - phi(0.005) > 0.05                   # 5 mm 차이에도 의미 있는 차이 (x10 = 보상 0.5 이상)
    assert phi(0.005) > phi(0.02) > phi(0.04)
    assert phi(0.0, closing_z=0.0) - phi(0.0, closing_z=0.57) > 0.09
    assert phi(0.0) < 0.5                                  # 접근 potential은 쥔 상태(0.5~)보다 작다


def test_hovering_with_the_cube_is_not_rewarded(env):
    # 행동 0이어도 짐을 든 팔은 서보 추종 오차로 step당 약 0.3 mm 처진다. place에서는 그것이 '내리기' 진행이라
    # 작은 양의 보상이 나올 수 있으므로, 처짐이 진행이 아닌 carry 단계와 목표 위 회차 합계로 확인한다.
    env.reset(seed=2, options={"start_stage": "carry"})
    rewards = [env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[1] for _ in range(40)]
    assert max(rewards[5:]) < 0.0                         # 01 shaped에서는 step당 약 +0.75
    env.reset(seed=2, options={"start_stage": "place"})
    rewards = [env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[1] for _ in range(200)]
    assert sum(rewards) < 0.0


def test_dropping_the_cube_costs_more_than_holding(env):
    """할인 shaping에서는 '쥐고 버티기'와 '바로 떨어뜨리기'의 가치가 같아진다 (reward.py 설명 참고)."""
    env.reset(seed=2, options={"start_stage": "place"})
    hold = sum(env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))[1] for _ in range(20))
    env.reset(seed=2, options={"start_stage": "place"})
    drop = sum(env.step(np.array([0.0, 0.0, 1.0, 0.0, -1.0]))[1] for _ in range(20))
    assert drop < hold - 3.0


def test_lower_and_release_beats_hovering(env):
    def place_return(seed):
        _, info = env.reset(seed=seed, options={"start_stage": "place"})
        total, phase = 0.0, "lower"
        for _ in range(200):
            if phase == "lower":
                action = [0, 0, -1, 0, 1.0]
                phase = "open" if info["judge"]["bottom_height"] < 0.0015 else phase
            elif phase == "open":
                action = [0, 0, 0, 0, -1.0]
                phase = "up" if info["gripper_qpos"] > 0.55 else phase
            else:
                action = [-0.5, 0, 1, 0, -1.0]
            _, reward, terminated, truncated, info = env.step(np.array(action, dtype=float))
            total += reward
            if terminated or truncated:
                break
        return total, info["is_success"]

    def hover_return(seed):
        env.reset(seed=seed, options={"start_stage": "place"})
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
            total += reward
            done = terminated or truncated
        return total

    results = [place_return(seed) for seed in range(6)]
    successes = [r for r, ok in results if ok]
    assert successes, "manual lower/open should succeed on some seeds"
    assert min(successes) > POTENTIAL["success"] * 0.5
    assert max(hover_return(seed) for seed in range(2)) < 0.0


# ------------------------------------------------------------------ randomization
@pytest.mark.parametrize("stage", ["full", "release", "grasp"])
def test_randomization_keeps_the_start_state(stage):
    """mj_setConst가 qpos를 기본 자세로 덮어써 무작위화 회차가 모두 같은 자리에서 시작하던 버그의 회귀 시험."""
    plain, randomized = PickPlaceEnv(), PickPlaceEnv(randomize=True)
    compared = 0
    for seed in range(8):
        _, a = plain.reset(seed=seed, options={"start_stage": stage})
        _, b = randomized.reset(seed=seed, options={"start_stage": stage})
        if a["start_stage"] != stage or b["start_stage"] != stage:   # 생성 실패 시 full 대체 (release에서 드묾)
            continue
        # 쥔 상태 생성은 질량·마찰이 달라 다른 시도에서 성공할 수 있다 (그러면 다른 배치). 같은 시도끼리만 비교한다.
        if plain._start_generator.last_attempt != randomized._start_generator.last_attempt:
            continue
        compared += 1
        if stage == "full":                               # 같은 Seed면 같은 공식 배치
            assert a["start_pose"] == pytest.approx(b["start_pose"], abs=1e-9)
        # 쥔 상태는 이 회차의 질량·마찰·게인에서 다시 안착시키므로 mm 단위로만 다를 수 있다
        assert np.allclose(a["cube_position"], b["cube_position"], atol=0.004)
        for key in ("grasped", "lifted", "carried", "in_goal"):
            assert a["judge"][key] == b["judge"][key]
    assert compared >= 3


def test_randomization_resamples_from_nominal():
    randomized = PickPlaceEnv(randomize=True)
    body = randomized.scene.cube_body
    nominal = randomized._nominal["mass"]
    masses = set()
    for seed in range(5):
        _, info = randomized.reset(seed=seed)
        scale = info["randomization"]["cube_mass_scale"]
        assert 0.7 <= scale <= 1.3
        assert randomized.scene.model.body_mass[body] == pytest.approx(nominal * scale)
        masses.add(round(float(randomized.scene.model.body_mass[body]), 9))
    assert len(masses) > 1
    plain = PickPlaceEnv()
    _, info = plain.reset(seed=0)
    assert info["randomization"] == {}
    assert plain.scene.model.body_mass[plain.scene.cube_body] == pytest.approx(nominal)


# ------------------------------------------------------------------ work surface (2026-12-08 physics fix)
def test_work_surface_is_rigid_under_a_hard_press():
    """기본 접촉값에서는 11 g 큐브가 20 N에 9 mm 들어가고 50 N이면 작업면을 뚫었다 (정책이 이 허점을 배움)."""
    import mujoco
    environment = PickPlaceEnv()
    environment.reset(seed=0)
    s = environment.scene
    for k in range(500):                                  # 0.2 s에 걸쳐 100 N까지 (계단 입력은 11 g 큐브를 튕겨 보냄)
        s.data.xfrc_applied[s.cube_body, 2] = -100.0 * min(k / 100.0, 1.0)
        mujoco.mj_step(s.model, s.data)
    s.data.xfrc_applied[:] = 0.0
    assert s.surface_z - s.cube_corners()[:, 2].min() < 0.0005
    assert s.contacts().cube_floor_force > 50.0


def test_press_penalty_spares_light_contact_and_is_capped():
    from pick_place.reward import press_penalty
    assert press_penalty({"cube_floor_force": 0.11, "robot_floor_force": 0.0}) == 0.0     # 큐브 무게만
    assert press_penalty({"cube_floor_force": 12.0, "robot_floor_force": 0.0}) == pytest.approx(POTENTIAL["press"])
    assert press_penalty({"cube_floor_force": 129.0, "robot_floor_force": 5.0}) == POTENTIAL["press_cap"]
    assert POTENTIAL["press_cap"] >= 5 * POTENTIAL["time"]                               # 잡기 시도를 막지 않는 상한


# ------------------------------------------------------------------ student observation history
def test_student_history_stacks_recent_observations_oldest_first():
    from pick_place.observation import STUDENT_SIZE
    environment = PickPlaceEnv(observation_mode="student", student_history=4)
    assert environment.observation_space.shape == (4 * STUDENT_SIZE,)
    first, _ = environment.reset(seed=0)
    frames = first.reshape(4, STUDENT_SIZE)
    assert np.array_equal(frames[0], frames[3])                       # 회차 시작: 첫 관측으로 채움
    singles = [frames[3]]
    for _ in range(5):
        stacked, *_ = environment.step(np.array([0.5, 0.0, -0.5, 0.0, -1.0]))
        singles.append(environment.last_observations()["teacher"][:STUDENT_SIZE])
        assert np.array_equal(stacked.reshape(4, STUDENT_SIZE)[-1], singles[-1])
    assert np.array_equal(stacked.reshape(4, STUDENT_SIZE), np.stack(singles[-4:]))
    assert np.array_equal(environment.last_observations()["student"], stacked)
    again, _ = environment.reset(seed=1)                               # 이전 회차 관측이 남지 않음
    assert np.array_equal(again.reshape(4, STUDENT_SIZE)[0], again.reshape(4, STUDENT_SIZE)[3])


def test_history_one_is_the_original_student_observation():
    plain, single = PickPlaceEnv(), PickPlaceEnv(student_history=1)
    a, _ = plain.reset(seed=2)
    b, _ = single.reset(seed=2)
    assert np.array_equal(a, b)


# ------------------------------------------------------------- 이어 학습 (train.py --resume)
def test_resume_run_directory_and_curriculum_stage(tmp_path):
    from pick_place.train import curriculum_frontier_at, resume_run_directory
    run = tmp_path / "teacher_x"
    assert resume_run_directory(run / "policy_final.zip") == run
    assert resume_run_directory(run / "checkpoints" / "sac_teacher_50000_steps.zip") == run
    log = run / "curriculum.csv"
    run.mkdir()
    log.write_text("timesteps,event,frontier,probabilities,success_rates\n"
                   "0,start,release,{},{}\n37576,advance,place,{},{}\n689360,advance,close,{},{}\n",
                   encoding="utf-8")
    assert curriculum_frontier_at(log, 0) == "release"
    assert curriculum_frontier_at(log, 50000) == "place"
    assert curriculum_frontier_at(log, 689360) == "close"
    assert curriculum_frontier_at(log, 2000000) == "close"


def test_low_move_penalty_only_while_grasped_low_and_not_carried():
    from pick_place.reward import low_move_penalty
    def step(dx_mm, dz_mm=0.0, **judge):
        before = np.array([0.30, 0.0, 0.03])
        after = before + np.array([dx_mm, 0.0, dz_mm]) / 1000.0
        return {"before": {"grasp_xyz": before}, "after": {"grasp_xyz": after}, "judge": _judge(**judge)}
    low = dict(grasped=True, lifted=True, bottom_height=0.008)
    assert low_move_penalty(step(10.0, **low)) == pytest.approx(10 * POTENTIAL["low_move"])
    assert low_move_penalty(step(0.0, dz_mm=6.0, **low)) == 0.0                     # 수직으로 들기는 벌점 없음
    assert low_move_penalty(step(10.0, bottom_height=0.0)) == 0.0                   # 쥐기 전 접근
    assert low_move_penalty(step(10.0, grasped=True, lifted=True, bottom_height=0.02)) == 0.0   # 15 mm 위
    assert low_move_penalty(step(10.0, grasped=True, lifted=True, carried=True, bottom_height=0.008)) == 0.0
    assert 20 * POTENTIAL["low_move"] < 3 * POTENTIAL["time"]     # 대각선 20 mm 벌점 > 수직으로 먼저 드는 시간 비용
