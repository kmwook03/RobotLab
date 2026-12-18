"""Reward functions for the comparison experiment (baseline vs. shaped).

환경은 매 step마다 아래 사전을 넘긴다. 좌표는 모두 base_link, 단위 m.

    step = {
        "before": {"grasp_xyz", "cube_xyz", "goal_xyz"},   # 행동 직전
        "after":  {"grasp_xyz", "cube_xyz", "goal_xyz"},   # 물리 계산 직후
        "action": np.ndarray (4,),
        "judge":  JudgeResult.as_dict()  (grasped, lifted, carried, in_goal, released,
                                          resting, hold_time, bottom_height, stage,
                                          success, failure, timeout, reason)
        "robot_floor_contact": bool,
        "ik_rejected": bool,
    }

config.yaml의 reward.type으로 함수를 고른다. 계수는 이 파일에서 조정한다.
비교실험은 학습 step·seed·평가 seed를 같게 두고 reward.type만 바꿔서 진행한다.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

RewardFunction = Callable[[dict], tuple[float, dict]]


def _distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


# --------------------------------------------------------------------- baseline
BASELINE = {
    "reach": 1.0,
    "place": 1.0,
    "success": 10.0,
    "failure": -5.0,
}


def baseline_reward(step: dict) -> tuple[float, dict]:
    """거리 기반 기본 보상: 손-큐브 거리 + 큐브-목표 거리 + 성공/실패."""
    after, judge = step["after"], step["judge"]
    terms = {
        "reach": -BASELINE["reach"] * _distance(after["grasp_xyz"], after["cube_xyz"]),
        "place": -BASELINE["place"] * _distance(after["cube_xyz"][:2], after["goal_xyz"][:2]),
        "success": BASELINE["success"] * float(judge["success"]),
        "failure": BASELINE["failure"] * float(judge["failure"]),
    }
    return float(sum(terms.values())), terms


# --------------------------------------------------------------------- shaped
SHAPED = {
    "reach": 0.25,          # 접근: 0 ~ 0.25
    "grasp": 0.35,          # 파지 중 기본값
    "lift": 0.15,           # 파지 + 높이
    "carry": 0.25,          # 들어 올린 채 목표 위로
    "place": 0.90,          # 목표 안에 해제·정지
    "hold_per_s": 0.05,     # 유지 시간에 비례한 추가 보상
    # 성공하면 에피소드가 끝나 이후 단계 보상을 못 받는다. 목표 위에서 들고 버티면
    # (0.75/step, SB3 timeout bootstrapping) 가치가 약 0.75/(1-gamma)=75 이므로,
    # 성공 보너스가 이보다 커야 '내려놓기'가 '들고 버티기'보다 이득이다 (20일 때 45 < 75).
    "success": 100.0,
    "failure": -5.0,
    "floor_contact": -0.02,
    "ik_rejected": -0.01,
    "lift_target_m": 0.03,
}


def shaped_reward(step: dict) -> tuple[float, dict]:
    """단계형 보상: 도달한 가장 높은 단계 값을 매 step 지급 (max-stage 방식).

    단계 보너스를 '한 번 주고 끝'이 아니라 현재 상태의 단계값으로 주므로
    그리퍼를 열고 닫기만 반복해 점수를 쌓는 행동이 이득이 없다.
    """
    after, judge = step["after"], step["judge"]
    k = SHAPED
    reach_distance = _distance(after["grasp_xyz"], after["cube_xyz"])
    goal_distance = _distance(after["cube_xyz"][:2], after["goal_xyz"][:2])
    height = float(np.clip(judge["bottom_height"] / k["lift_target_m"], 0.0, 1.0))

    stage_values = {"reach": k["reach"] * (1.0 - np.tanh(10.0 * reach_distance))}
    if judge["grasped"]:
        stage_values["grasp"] = k["grasp"]
        stage_values["lift"] = k["grasp"] + k["lift"] * height
        if judge["lifted"]:
            stage_values["carry"] = (k["grasp"] + k["lift"] * height
                                     + k["carry"] * (1.0 - np.tanh(10.0 * goal_distance)))
    if judge["in_goal"] and judge["released"] and judge["resting"] and judge["carried"]:
        stage_values["place"] = k["place"] + k["hold_per_s"] * judge["hold_time"]
    best = max(stage_values, key=stage_values.get)

    terms = {
        f"stage_{best}": float(stage_values[best]),
        "success": k["success"] * float(judge["success"]),
        "failure": k["failure"] * float(judge["failure"]),
        "floor_contact": k["floor_contact"] * float(step["robot_floor_contact"]),
        "ik_rejected": k["ik_rejected"] * float(step["ik_rejected"]),
    }
    return float(sum(terms.values())), terms


REWARD_FUNCTIONS: dict[str, RewardFunction] = {
    "baseline": baseline_reward,
    "shaped": shaped_reward,
}


def get_reward_function(name: str) -> RewardFunction:
    try:
        return REWARD_FUNCTIONS[name]
    except KeyError:
        raise ValueError(f"unknown reward type {name!r}; choose from {sorted(REWARD_FUNCTIONS)}") from None
