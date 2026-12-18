"""Compare 02 lift trajectories offline. Run with python -m pick_place.compare_lift."""
import argparse
import csv
import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from .env import PickPlaceEnv
from .runtime import PolicyRuntime
from .scene import ROBOT_JOINT_NAMES, project_directory
from .perception import CubeDetection


def trial(env, rt, speeds, x, y, seed, yaw, trace):

    env.reset(seed=seed, options={"cube_pose": (x / 1000., y / 1000., np.deg2rad(yaw))})
    s = env.scene
    first = env.cube_estimate()
    cmd = s.joint_positions()
    rt.reset(0., cmd, CubeDetection(0., first.xyz[:2], first.yaw))
    assert rt.lift_x_m is None
    t_lift = t_carry = t_release = x_start = x_min = None
    rejects = contacts = active = shoulder_clips = 0
    first_lift_done = False
    last_phase = None
    dt = env.scene.model.opt.timestep * env.task_config["control"]["frame_skip"]
    for tick in range(round(rt.cfg.time_limit_s / dt) + 1):
        t = dt * tick
        detection = env.detector.detect(t) if tick else None
        out = rt.step(t, s.joint_positions(), env.controller.gripper_load(), detection)
        hand = rt.controller.grasp_point() * 1000.
        phase = rt.phase
        contacts += int(s.contacts().robot_floor)
        rejects += int(out.ik_rejected)
        if out.status != "running":
            break
        if phase == "lift" and t_lift is None and out.grasp_estimate and out.action[3] > 0:
            t_lift, x_start, x_min = t, hand[0], hand[0]
        if x_start is not None and not first_lift_done:
            x_min = min(x_min, hand[0])
            first_lift_done = phase != "lift" or not out.grasp_estimate or out.action[3] <= 0
            if not first_lift_done:
                shoulder_clips += int(abs(out.joint_targets[1] - cmd[1]) > 5 * speeds[1] + 1e-9)
        if phase == "carry" and t_carry is None:
            t_carry = t
        if phase == "release" and t_release is None:
            t_release = t
        is_active = rt.lift_x_m is not None
        expect = rt.hold_lift_x and phase == "lift" and out.grasp_estimate and out.action[3] > 0
        assert expect == is_active
        assert np.max(np.abs(out.action)) <= 1.000001
        dx = out.action[0] * rt.controller.cfg.action_scale_m[0] * 1000.
        active += int(is_active)
        if trace is not None:
            trace.append([int(rt.hold_lift_x), round(t, 3), phase, int(out.grasp_estimate),
                          *np.round(hand, 3), round(rt.raw_dx_m*1000, 3), round(dx, 3),
                          round(s.cube_position()[0]*1000, 3), int(out.ik_rejected)])
        last_phase = phase
        for _ in range(5):
            cmd = cmd + np.clip(out.joint_targets - cmd, -speeds, speeds)
            s.data.ctrl[s.actuator_ids] = cmd
            mujoco.mj_step(s.model, s.data, nstep=5)
        mujoco.mj_forward(s.model, s.data)
    assert out.status in ("success", "timeout")

    def rounded(v):
        return None if v is None else round(float(v), 3)

    return dict(x_mm=x, y_mm=y, yaw_deg=yaw, seed=seed, hold_lift_x=int(rt.hold_lift_x),
                lift_s=rounded(t_lift), lift_x_mm=rounded(x_start), min_x_mm=rounded(x_min),
                back_mm=rounded(None if x_min is None else x_start - x_min),
                lift_shoulder_limited_steps=shoulder_clips, hold_steps=active,
                carry_s=rounded(t_carry), release_s=rounded(t_release), end_s=rounded(t),
                status=out.status, sag_gain=rt.controller.cfg.sag_comp_gain, last_phase=last_phase,
                ik_rejected_steps=rejects,
                robot_board_contact_steps=contacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sag", action="store_true", help="Use sag compensation parameters from robot_params.yaml")
    parser.add_argument("--all", action="store_true", help="32 pairs including off-axis and rotated cubes")
    parser.add_argument("--csv", type=Path, help="New result file. Does not overwrite.")
    parser.add_argument("--trace", type=Path, help="New per-tick log file for the first pair at the red mark.")
    args = parser.parse_args()
    src = project_directory()
    policy = src / "policies" / "policy_z12_router90.zip"
    driver = src.parents[1] / "driver/so101_driver/config/joints.yaml"
    if not policy.is_file() or not driver.is_file():
        raise SystemExit("먼저 source ~/RobotLab/field_setup.bash 02 를 실행하세요.")
    if args.csv and args.csv == args.trace:
        parser.error("CSV와 trace 파일을 별도로 지정하세요.")
    if any(p and p.exists() for p in (args.csv, args.trace)):
        raise SystemExit("저장할 파일에 새 이름을 지정하세요.")
    os.environ.pop("ROBOTLAB_BOARD_CALIBRATION", None)  # input already in simulation coordinates
    torch.set_num_threads(1)
    control = {}
    if args.sag:
        params = yaml.safe_load((src / "robot_params.yaml").read_text(encoding="utf-8"))["/**"]["ros__parameters"]
        control = {key: float(params.get(key, 0.)) for key in ("sag_comp_gain", "sag_comp_max_rad")}
    print("Sag compensation", control or "off")
    cfg = yaml.safe_load(driver.read_text(encoding="utf-8"))
    if cfg["control_hz"] != 100:
        raise SystemExit("이 검사는 100 Hz 드라이버, 20 Hz 정책 기준입니다.")
    speeds = np.array([cfg["max_vel_rad_s"][k] for k in ROBOT_JOINT_NAMES]) / 100.
    env = PickPlaceEnv()
    runners = [PolicyRuntime(policy, hold_lift_x=b, **control) for b in (False, True)]
    if not np.isclose(env.scene.model.opt.timestep, .002) or env.task_config["control"]["frame_skip"] != 25:
        raise SystemExit("2 ms MuJoCo 스텝과 20 Hz 정책 설정을 확인하세요.")
    cases = [(x, 0, 0, 0) for x in (270, 290, 300, 315, 330)]
    if args.all:
        cases += [(x, y, seed, angle) for seed, angle in ((1, 0), (4, 20), (3, -35))
                  for x in (270, 300, 330) for y in (0, -50, 50)]
    rows, trace = [], []
    print("MuJoCo simulation only. X/Y and back in mm. Times in seconds.")
    try:
        for i, case in enumerate(cases):
            for rt in runners:
                row = trial(env, rt, speeds, *case, trace if i == 0 else None)
                rows.append(row)
                print("X={x_mm} Y={y_mm} yaw={yaw_deg} seed={seed} hold={hold_lift_x} "
                      "back={back_mm} carry={carry_s} release={release_s} {status} @ {end_s}".format(**row),
                      flush=True)
    finally:
        env.close()
    for b in (0, 1):
        group = [r for r in rows if r["hold_lift_x"] == b]
        dx = [r["back_mm"] for r in group if r["back_mm"] is not None]
        print(f"hold={b}, held lift {len(dx)}/{len(group)}, "
              f"back >=60mm {sum(v >= 60 for v in dx)}, "
              f"timeouts {sum(r['status']=='timeout' for r in group)}/{len(group)}")
    if args.csv:
        with args.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.trace:
        with args.trace.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow("hold_lift_x t_s phase held x_mm y_mm z_mm raw_dx_mm applied_dx_mm cube_x_mm ik_rejected".split())
            writer.writerows(trace)


if __name__ == "__main__":
    main()
