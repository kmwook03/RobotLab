"""Staged dense reward for pick-and-place.

널리 쓰이는 조작 벤치마크의 보상식을 이 작업(50 mm 목표, 놓고 2초 유지)에 맞게 합쳤다.

    단계 구조    ManiSkill3 StackCube-v1 / PlaceSphere-v1 compute_dense_reward
                 접근 2(1-tanh 5d) < 파지 4 + 배치 < 놓기 6 + (열기 + 정지)/n < 성공(최댓값), 마지막에 최댓값으로 나눔
    거리 커널    Isaac Lab Lift: 1 - tanh(d/std)를 굵은 것(std 0.3)과 세밀한 것(std 0.05) 두 개로. 들어 올렸을 때만 목표 추종 점수
                 여기서는 작업 거리(10 cm)와 허용 오차(mm)에 맞춰 std 0.10 / 0.02
    단계 순서    robosuite PickPlace staged_rewards: reach < grasp < lift < hover
    벌점         Isaac Lab Lift: action_rate_l2, joint_vel_l2 (처음에 작게, 학습하며 키움)
                 ManiSkill SO100GraspCube: 작업면 접촉 벌점 -> 여기서는 힘에 비례 (01에서 접촉 여부 벌점은 잡기를 막았다)

step 보상 = REWARD_SCALE * (stage_value / 13 + 벌점)

성공하면 회차가 끝난다. 매 step 양의 보상을 주는 식에서 그냥 끝내면 '끝내지 않고 버티기'가 이득이 된다 (01 초기 SAC가
목표 위에서 큐브를 놓지 않은 원인). ManiSkill은 성공해도 회차를 끝내지 않아 이 문제가 없다. 같은 효과를 내도록
성공 순간에 '최댓값을 영원히 받는 흡수 상태'의 가치 1/(1-gamma)를 한 번에 준다. 실패로 끝나면 이후 보상이 0이다.
시간 초과는 truncated로 처리되어 PPO가 가치를 이어 계산하므로 벌점이 필요 없다.

step 사전 (좌표는 base_link, m. 학습 전용이므로 시뮬레이션의 실제 상태를 쓴다)
    grasp_xyz, previous_grasp_xyz, cube_xyz, goal_xy, judge(JudgeResult 값), hold_time_s, cube_yaw, jaw_heading,
    jaw_closing_z, gripper_opening, cube_speed, joint_velocity(6), action, previous_action,
    cube_floor_force, robot_floor_force, ik_rejected
"""

from __future__ import annotations

import numpy as np

REWARD_SCALE = 0.1          # 가치가 10 안팎이 되게 (critic 학습 안정)
MAX_STAGE = 13.0

STAGE = {
    "coarse_std": 0.10,
    "fine_std": 0.02,
    "reach_min_z": 0.0125,      # grasp point는 작업 공간 하한(0.012) 아래로 못 간다. 놓인 큐브 중심은 0.0077
    "align_tilt_limit": 0.5736, # jaw 닫힘축 |z|가 sin 35°면 정렬 점수 0 (fixed jaw가 작업면에 먼저 닿는 해)
    "carry_height_m": 0.015,    # judge.carry_height_m과 같음
    "lower_height_m": 0.030,
    "surface_height_m": 0.002,
    "clear_height_m": 0.035,
}
PENALTY = {
    "action_rate": -0.005,      # |a_t - a_{t-1}|^2
    "joint_vel": -0.005,        # |qvel|^2 (rad/s)
    "press": -0.02,             # 작업면 누름 힘: 여유를 넘는 10 N당
    "press_free_n": 2.0,
    "press_cap": -0.15,
    "low_move": -0.01,          # 쥐었고 운반 인정 전, 밑면 15 mm 아래에서 수평 이동 1 mm당 (먼저 수직으로 들기)
    "ik_rejected": -0.05,
}


def _kernel(distance: float, std: float) -> float:
    return 1.0 - float(np.tanh(distance / std))


def stage_value(step: dict) -> tuple[float, str]:
    """0~13. 뒤 단계의 최솟값이 앞 단계의 최댓값 이상이다."""
    k, judge = STAGE, step["judge"]
    if judge["success"]:
        return MAX_STAGE, "success"
    height = max(float(judge["bottom_height"]), 0.0)
    goal_distance = float(np.linalg.norm(np.asarray(step["cube_xyz"])[:2] - np.asarray(step["goal_xy"])))
    goal_coarse, goal_fine = _kernel(goal_distance, k["coarse_std"]), _kernel(goal_distance, k["fine_std"])

    if judge["carried"] and judge["in_goal"] and height <= k["surface_height_m"]:
        # 연 손이 큐브 위로 빠질수록 조금 더: 둘레에 남으면 흔들릴 때 큐브를 친다
        clear = min(max(float(step["grasp_xyz"][2] - step["cube_xyz"][2]), 0.0) / k["clear_height_m"], 1.0)
        if judge["released"] and judge["resting"]:
            return 11.0 + 0.5 * min(judge["hold_time"] / max(step["hold_time_s"], 1e-9), 1.0) + 0.5 * clear, "hold"
        static = 1.0 - float(np.tanh(10.0 * step["cube_speed"]))
        return (8.0 + 1.5 * step["gripper_opening"] + 0.5 * static + 0.5 * float(judge["released"])
                + 0.5 * clear * step["gripper_opening"]), "release"
    if judge["grasped"]:
        if judge["carried"]:
            lower = 1.0 - min(height / k["lower_height_m"], 1.0)
            return 6.0 + 0.5 * goal_coarse + 0.5 * goal_fine + goal_fine * lower, "lower"
        lift = min(height / k["carry_height_m"], 1.0)
        return 4.0 + lift + lift * (0.5 * goal_coarse + 0.5 * goal_fine), "carry"

    if judge["carried"] and judge["in_goal"]:
        return 6.0 + 2.0 * (1.0 - min(height / k["lower_height_m"], 1.0)), "drop"     # 목표 위에서 놓아 내려앉는 몇 step

    cube = np.asarray(step["cube_xyz"], dtype=np.float64)
    target = np.array([cube[0], cube[1], max(cube[2], k["reach_min_z"])])
    distance = float(np.linalg.norm(np.asarray(step["grasp_xyz"]) - target))
    near = _kernel(distance, k["coarse_std"])
    level = 1.0 - min(abs(float(step["jaw_closing_z"])) / k["align_tilt_limit"], 1.0)
    align = level * 0.5 * (1.0 + float(np.cos(4.0 * (step["cube_yaw"] - step["jaw_heading"]))))
    return near + _kernel(distance, k["fine_std"]) + align * near, "reach"


def penalties(step: dict) -> dict[str, float]:
    k, judge = PENALTY, step["judge"]
    change = np.asarray(step["action"]) - np.asarray(step["previous_action"])
    velocity = np.asarray(step["joint_velocity"])
    force = float(step["cube_floor_force"]) + float(step["robot_floor_force"])
    moved_mm = 0.0
    if judge["grasped"] and not judge["carried"] and judge["bottom_height"] < STAGE["carry_height_m"]:
        moved_mm = 1000.0 * float(np.linalg.norm(
            np.asarray(step["grasp_xyz"])[:2] - np.asarray(step["previous_grasp_xyz"])[:2]))
    return {
        "action_rate": k["action_rate"] * float(change @ change),
        "joint_vel": k["joint_vel"] * float(velocity @ velocity),
        "press": max(k["press"] * max(force - k["press_free_n"], 0.0) / 10.0, k["press_cap"]),
        "low_move": k["low_move"] * moved_mm,
        "ik_rejected": k["ik_rejected"] * float(step["ik_rejected"]),
    }


class StagedReward:
    def __init__(self, gamma: float) -> None:
        self.success_value = 1.0 / (1.0 - float(gamma))
        self.penalty_scale = 1.0        # 학습 초기에 작게 시작 (Isaac Lab CurriculumCfg와 같은 목적, train.py)

    def __call__(self, step: dict) -> tuple[float, dict[str, float]]:
        value, stage = stage_value(step)
        terms = {f"stage_{stage}": value / MAX_STAGE}
        if stage == "success":
            terms["stage_success"] = self.success_value
        terms.update({name: self.penalty_scale * p for name, p in penalties(step).items()})
        terms = {name: REWARD_SCALE * term for name, term in terms.items()}
        return float(sum(terms.values())), terms
