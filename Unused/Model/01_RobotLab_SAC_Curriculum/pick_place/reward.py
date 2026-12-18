"""Reward functions (potential | shaped | baseline).

환경은 매 step마다 아래 사전을 넘긴다. 좌표는 모두 base_link, 단위 m. 보상은 학습 전용이므로
시뮬레이션의 실제 상태(접촉·실제 큐브 자세)를 써도 된다. 정책 관측은 observation.py가 따로 정한다.

    step = {
        "before": {"grasp_xyz", "cube_xyz", "goal_xyz"},   # 행동 직전
        "after":  {"grasp_xyz", "cube_xyz", "goal_xyz"},   # 물리 계산 직후
        "action": np.ndarray (5,), "previous_action": np.ndarray (5,),
        "judge":  JudgeResult.as_dict()  (grasped, lifted, carried, in_goal, released,
                                          resting, hold_time, bottom_height, stage,
                                          success, failure, timeout, reason)
        "cube_yaw": float, "jaw_heading": float,           # 실제 큐브 yaw, jaw 닫힘축 방향
        "jaw_closing_z": float,                            # jaw 닫힘축 단위벡터의 z 성분 (0 = 수평)
        "robot_floor_contact": bool,
        "cube_floor_force": float, "robot_floor_force": float,   # 작업면 법선력 (N)
        "ik_rejected": bool,
    }

config.yaml의 reward.type으로 고른다. 계수는 이 파일에서 조정한다.

potential (기본 설정)
    01의 shaped는 '도달한 단계의 값'을 매 step 지급해서, 목표 위에서 큐브를 들고 버티기만 해도
    step당 0.75(가치 약 75)를 받았다. 내려놓기(약 98)와 차이가 작고, 놓는 순간 보상이 0.2대로
    떨어져 학습된 정책이 놓지 않았다 (01 평가: 10회 중 7회가 LIFTED에서 멈춤).
    여기서는 shaping을 potential 차분 Phi(s') - Phi(s)로만 준다 (Ng et al., 1999 의 차분 형태).
    같은 상태에 머물면 shaping이 0이고 시간 비용만 남으므로 버티기가 이득이 아니다.
    Phi는 동작 순서대로 단조 증가하도록 설계했다:
        접근(<=0.45) < 파지(0.5~0.9) < 운반 후 내리기(<=1.3) < 목표 안에서 여는 중(1.4) < 해제·정지(1.6~1.8)

    할인 형태 gamma*Phi(s') - Phi(s)를 쓰지 않는 이유:
    할인 형태는 Phi가 높은 상태에 머물기만 해도 step마다 -(1-gamma)*scale*Phi(쥔 상태 약 -0.13)를 준다.
    무한 수평선으로 합하면 '쥐고 버티기'와 '바로 떨어뜨리기'의 가치가 같아지고(-scale*Phi), 떨어뜨린 뒤에는
    어떤 행동도 결과가 같아 SAC 엔트로피 보너스를 안전하게 받을 수 있다. 차분 형태에서는 떨어뜨리면
    즉시 약 -8을 받고, 쥐고 있는 동안은 shaping 0이라 내려놓기를 탐색할 동기가 남는다.

    teacher_s13 이후 바꾼 점 (grasp 단계 180만 step 정체, 정책이 큐브에서 도망쳐 천장에 머묾):
    - 작업판 접촉 -0.2 -> -0.03/step. 규칙 기반 정책도 성공 회차에서 6~14 step 닿는다 (35° 접근에서 큐브
      중심 높이로 내려가면 jaw 끝이 닿음). -0.2에서는 잡기 시도 실패(약 -16~-23)가 도망치기(약 -10)보다 손해였다.
    - 접근 potential에 짧은 거리 항 (1 - tanh(50 d))을 더했다. grasp point는 두 jaw 사이의 큐브 중심
      목표점이므로, 이 항은 '큐브가 jaw 사이에 들어옴'을 mm 단위 기울기로 알려준다. 기존 tanh(10 d)는
      2 cm 안쪽에서 거의 평평했다.
    - jaw 정렬 항 cos(4Δ)는 90°마다 같아, 닫힘축이 팔 평면 안(앞뒤)에 놓여 fixed jaw 끝이 작업면·큐브 윗면에
      먼저 닿는 해에도 같은 값을 줬다. 닫힘축이 수평에 가까울수록 가중해 controller.aligned_roll이 고르는
      해(가장 수평인 해)만 최대가 되게 했다.

    teacher_s13_v2 이후 바꾼 점 (작업면 물리 수정, 2026-12-08):
    - 작업면 접촉이 말랑해 큐브가 최대 10.7 mm, jaw가 4.3 mm 작업면 아래로 들어갔고, 정책은 jaw로 큐브를 눌러 넣어
      쥐었다. 바닥을 단단하게 고친 뒤(physicai_arm.xml) 같은 정책은 파고들지 못하는 대신 큐브를 최대 129 N으로
      작업면에 눌렀다. 실물 서보·작업면에 무리가 가는 동작이라 '누름' 벌점을 더했다: 큐브-작업면 법선력 중 무게를
      넘는 부분과 로봇-작업면 법선력을 합쳐, 여유(press_free_n)를 넘는 10 N마다 press를 주고 press_cap에서 자른다.
      파지 시도 자체를 벌주지 않도록 상한을 시간 비용의 5배로 두었다 (teacher_s13에서 -0.2/step은 도망을 낳았다).

    teacher_s13_v4_long 이후 바꾼 점 (2026-12-12, 이 보상으로 학습한 선생은 아직 없음):
    - v4_long 선생은 쥔 직후 밑면 5 mm에서 이미 목표 쪽으로 움직였다(대각선 들기). 잡기가 정확해 끌기 판정
      (운반 전 15 mm 아래 수평 30 mm)에 거의 걸리지 않았지만, 같은 동작을 따라 한 학생은 잡기가 덜 정확하고 jaw를
      닫는 동안 큐브가 5–11 mm 밀려 이 판정에 걸렸다 (실험 기록 14절). '쥐었고 운반 인정 전이고 밑면이
      carry_height_m 아래'인 동안 grasp point의 수평 이동 1 mm마다 low_move를 준다. 수직으로 먼저 15 mm까지 드는 데
      드는 시간(약 3 step)보다 대각선 들기의 벌점(수평 20 mm면 -0.2)이 커서, 선생이 먼저 수직으로 들도록 한다.
      쥐기 전 접근과 운반 인정 뒤는 벌주지 않는다.
"""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np


def _distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


class RewardModel(Protocol):
    def reset(self, step: dict) -> None: ...
    def __call__(self, step: dict) -> tuple[float, dict]: ...


# --------------------------------------------------------------------- potential
POTENTIAL = {
    "scale": 10.0,              # shaping 배율 (Phi 최대 1.8 -> 18)
    "reach": 0.20,              # 접근: grasp point - 큐브 거리 (1 - tanh(10 d), cm 단위)
    "reach_fine": 0.15,         # 접근: jaw 사이에 큐브 (1 - tanh(50 d), mm 단위)
    "align": 0.10,              # 접근 중 jaw 정렬 (가까울수록, 닫힘축이 수평일수록 가중)
    "align_tilt_limit": 0.5736, # 닫힘축 |z|가 이 값(sin 35°, 팔 평면 안에 놓인 해)이면 정렬 가중 0
    "grasp": 0.50,              # 두 jaw가 큐브를 쥠
    "goal": 0.40,               # 쥔 채 목표에 가까움
    "height": 0.20,             # 운반 전: 들어 올린 높이 / 운반 후: 내린 깊이 (최대 2배)
    "releasing": 1.40,          # 운반 후 목표 안 작업면 위에서 jaw를 여는 중
    "placed": 1.60,             # 목표 안에 해제·정지
    "hold": 0.20,               # 유지 시간 2초까지 비례
    "lift_target_m": 0.03,
    "carry_height_m": 0.015,    # config task.judge.carry_height_m과 같음: 운반 전 목표 접근 점수는 이 높이에 비례
    "success": 50.0,
    "failure": -10.0,
    "time": -0.02,              # step당 (600 step이면 -12): 빨리 끝내도록
    "floor_contact": -0.03,     # 01은 -0.02로 작업판을 550 step 눌렀으나 지금은 z 하한(0.006)이 막는다.
                                # -0.2는 잡기 자체를 벌줬다 (teacher_s13: 시도보다 도망이 이득)
    "press": -0.02,             # 작업면 누름 힘 10 N당 (아래 두 값과 함께)
    "press_free_n": 2.0,        # 이 힘까지는 벌점 없음 (가볍게 닿기·내려놓기 충격)
    "press_cap": -0.10,         # step당 하한 (약 50 N 이상)
    "ik_rejected": -0.05,
    "low_move": -0.01,          # 쥐었고 운반 인정 전, 밑면 carry_height_m 아래에서 grasp point 수평 이동 1 mm당
    "action_change": -0.01,     # |a_t - a_{t-1}|^2: 실물 서보에 부담이 적은 매끄러운 행동
}


def potential(step: dict, hold_time_s: float = 2.0) -> tuple[float, str]:
    """Phi(s) and the name of the stage that defines it."""
    k = POTENTIAL
    after, judge = step["after"], step["judge"]
    reach_distance = _distance(after["grasp_xyz"], after["cube_xyz"])
    goal_distance = _distance(after["cube_xyz"][:2], after["goal_xyz"][:2])
    near = 1.0 - np.tanh(10.0 * reach_distance)
    fine = 1.0 - np.tanh(50.0 * reach_distance)
    level = 1.0 - min(abs(float(step.get("jaw_closing_z", 0.0))) / k["align_tilt_limit"], 1.0)
    align = level * 0.5 * (1.0 + np.cos(4.0 * (step["cube_yaw"] - step["jaw_heading"])))
    values = {"reach": k["reach"] * near + k["reach_fine"] * fine + k["align"] * align * near}
    if judge["grasped"]:
        h = float(np.clip(judge["bottom_height"] / k["lift_target_m"], 0.0, 1.0))
        height = (1.0 + (1.0 - h)) if judge["carried"] else h
        # 운반 전에는 목표 접근 점수를 밑면 높이(carry_height_m까지)에 비례해 준다: 끌어서는 목표 쪽 점수가 오르지 않음
        clearance = 1.0 if judge["carried"] else float(np.clip(judge["bottom_height"] / k["carry_height_m"], 0.0, 1.0))
        values["grasp"] = (k["grasp"] + k["goal"] * clearance * (1.0 - np.tanh(10.0 * goal_distance))
                           + k["height"] * height)
    on_surface = judge["bottom_height"] <= 0.002
    if judge["carried"] and judge["in_goal"] and on_surface and not judge["grasped"]:
        values["releasing"] = k["releasing"]
    if judge["carried"] and judge["in_goal"] and judge["released"] and judge["resting"]:
        progress = min(judge["hold_time"] / hold_time_s, 1.0) if hold_time_s > 0 else 1.0
        values["placed"] = k["placed"] + k["hold"] * progress
    best = max(values, key=values.get)
    return float(values[best]), best


def press_penalty(step: dict) -> float:
    """작업면을 누르는 힘에 대한 벌점 (<= 0). 큐브 무게(약 0.1 N)는 cube_floor_force에 늘 포함된다."""
    k = POTENTIAL
    force = float(step.get("cube_floor_force", 0.0)) + float(step.get("robot_floor_force", 0.0))
    excess = max(force - k["press_free_n"], 0.0)
    return max(k["press"] * excess / 10.0, k["press_cap"])


def low_move_penalty(step: dict) -> float:
    """쥐었고 운반 인정 전이며 밑면이 carry_height_m 아래일 때 grasp point 수평 이동에 대한 벌점 (<= 0)."""
    k, judge = POTENTIAL, step["judge"]
    if not judge["grasped"] or judge["carried"] or judge["bottom_height"] >= k["carry_height_m"]:
        return 0.0
    moved_mm = 1000.0 * _distance(step["before"]["grasp_xyz"][:2], step["after"]["grasp_xyz"][:2])
    return k["low_move"] * moved_mm


class PotentialReward:
    def __init__(self, gamma: float, hold_time_s: float = 2.0) -> None:
        self.gamma = float(gamma)
        self.hold_time_s = float(hold_time_s)
        self._phi = 0.0

    def reset(self, step: dict) -> None:
        self._phi, _ = potential(step, self.hold_time_s)

    def __call__(self, step: dict) -> tuple[float, dict]:
        k, judge = POTENTIAL, step["judge"]
        phi, stage = potential(step, self.hold_time_s)
        change = np.asarray(step["action"]) - np.asarray(step["previous_action"])
        terms = {
            f"shaping_{stage}": k["scale"] * (phi - self._phi),
            "success": k["success"] * float(judge["success"]),
            "failure": k["failure"] * float(judge["failure"]),
            "time": k["time"],
            "floor_contact": k["floor_contact"] * float(step["robot_floor_contact"]),
            "press": press_penalty(step),
            "low_move": low_move_penalty(step),
            "ik_rejected": k["ik_rejected"] * float(step["ik_rejected"]),
            "action_change": k["action_change"] * float(change @ change),
        }
        self._phi = phi
        return float(sum(terms.values())), terms


# --------------------------------------------------------------------- baseline (01과 같음, 비교용)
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


# --------------------------------------------------------------------- shaped (01과 같음, 비교용)
SHAPED = {
    "reach": 0.25,
    "grasp": 0.35,
    "lift": 0.15,
    "carry": 0.25,
    "place": 0.90,
    "hold_per_s": 0.05,
    "success": 100.0,
    "failure": -5.0,
    "floor_contact": -0.02,
    "ik_rejected": -0.01,
    "lift_target_m": 0.03,
}


def shaped_reward(step: dict) -> tuple[float, dict]:
    """01의 단계형 보상: 도달한 가장 높은 단계 값을 매 step 지급 (max-stage 방식)."""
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


class _Stateless:
    def __init__(self, function: Callable[[dict], tuple[float, dict]]) -> None:
        self.function = function

    def reset(self, step: dict) -> None:
        pass

    def __call__(self, step: dict) -> tuple[float, dict]:
        return self.function(step)


REWARD_TYPES = ("potential", "shaped", "baseline")


def make_reward(name: str, gamma: float, hold_time_s: float = 2.0) -> RewardModel:
    if name == "potential":
        return PotentialReward(gamma, hold_time_s)
    if name == "shaped":
        return _Stateless(shaped_reward)
    if name == "baseline":
        return _Stateless(baseline_reward)
    raise ValueError(f"unknown reward type {name!r}; choose from {list(REWARD_TYPES)}")
