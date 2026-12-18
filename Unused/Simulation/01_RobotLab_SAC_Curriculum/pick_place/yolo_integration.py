"""YOLO + ROS 2 + SAC integration test (software in the loop, no hardware).

실물 경로의 노드를 그대로 연결하고, 로봇 팔과 탑 카메라만 MuJoCo로 바꾼다.

    ros_sim_bridge (cube_source:=image)  ── /top_cam (렌더링 영상) ──▶  yolo/cube_vision cube_pose_detector
          ▲  /joint_states, /sim/cube_truth, /sim/result                   (YOLO Pose + homography + HSV yaw, 실물과 같은 코드)
          │                                                                         │ /vision/cube/pose
          └──── /joint_targets ◀── pick_place.ros_node (학생 SAC 정책) ◀──────────┘

- cube_pose_detector는 YOLO가 설치된 Python(기본 ~/RobotLab/.venv, GPU)으로, 나머지는 이 venv로 실행한다.
- 보정 파일은 시뮬레이션 카메라용으로 새로 만든다 (pick_place.sim_camera). 실물 보정 파일은 건드리지 않는다.
- 시드마다 브리지를 새로 띄우고, 그 시드의 큐브에 대한 YOLO pose가 들어오면 /policy_runner/enable을 보낸다.
- 판정은 브리지(시뮬레이션 judge)의 /sim/result를 쓴다. YOLO 검출률, 놓인 큐브의 위치·yaw 오차, 검출 지연도 기록한다.
- --cube-source pose는 YOLO 없이 기존 시뮬레이션 검출기로 같은 시험을 돌린다 (비교 기준).

    source ~/RobotLab/field_setup.bash 01
    python -m pick_place.yolo_integration --ros-setup "$ROS_SETUP" --seeds 0-9
    python -m pick_place.yolo_integration --ros-setup "$ROS_SETUP" --seeds 0-9 --cube-source pose     # YOLO 없이 비교
    python -m pick_place.yolo_integration --ros-setup "$ROS_SETUP" --seeds 0-9 --confidence 0.25      # 시뮬레이션 영상용 YOLO 임계값

결과: outputs/yolo_integration/<시각>_<cube_source>/results.json, results.csv, logs/, debug/ (YOLO 표시 영상).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from typing import Optional

import numpy as np

from .scene import project_directory

REPO = project_directory().parents[1]
DEFAULT_POLICY = REPO / "Doc/01_RobotLab_SAC_Curriculum/policies/asym_s13_v4l_policy_best.zip"
DEFAULT_YOLO_DIR = REPO / "yolo"
CUBE_HALF_M = 0.0125
RESTING_MARGIN_M = 0.003       # 큐브 중심이 놓인 높이 + 이 값 이하면 '작업면에 놓임' (위치·yaw 오차 집계 대상)


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            low, high = part.split("-")
            seeds.extend(range(int(low), int(high) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def quarter_error_deg(a: float, b: float) -> float:
    """Yaw difference with the cube's 90-degree symmetry, in degrees within [-45, 45)."""
    d = (a - b + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
    return math.degrees(d)


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def yaw_of(msg) -> float:
    q = msg.pose.orientation
    return 2.0 * math.atan2(q.z, q.w)


@dataclass
class SeedRecord:
    seed: int
    outcome: str = "not run"            # success | failure | timeout | no_detection | cannot_start | no_result
    judge_reason: str = ""
    stage: int = -1
    sim_time: float = float("nan")
    policy_status: str = ""
    frames: int = 0
    poses: int = 0
    resting_frames: int = 0
    resting_poses: int = 0
    xy_errors_mm: list = field(default_factory=list)
    yaw_errors_deg: list = field(default_factory=list)
    latencies_ms: list = field(default_factory=list)
    start_xy_error_mm: float = float("nan")
    wall_s: float = 0.0

    def summary(self) -> dict:
        def stat(values, fn):
            return round(float(fn(values)), 2) if values else None
        return {
            "seed": self.seed, "outcome": self.outcome, "judge_reason": self.judge_reason, "stage": self.stage,
            "sim_time": self.sim_time, "policy_status": self.policy_status,
            "frames": self.frames, "poses": self.poses,
            "detection_rate": round(self.poses / self.frames, 3) if self.frames else None,
            "resting_detection_rate": round(self.resting_poses / self.resting_frames, 3) if self.resting_frames else None,
            "xy_error_mm_median": stat(self.xy_errors_mm, np.median),
            "xy_error_mm_max": stat(self.xy_errors_mm, np.max),
            "yaw_error_deg_median": stat([abs(v) for v in self.yaw_errors_deg], np.median),
            "yaw_error_deg_max": stat([abs(v) for v in self.yaw_errors_deg], np.max),
            "latency_ms_median": stat(self.latencies_ms, np.median),
            "start_xy_error_mm": None if math.isnan(self.start_xy_error_mm) else round(self.start_xy_error_mm, 2),
            "wall_s": round(self.wall_s, 1),
        }


class Children:
    """Child processes in their own sessions; stopped with SIGINT so the nodes can send their hold targets."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.procs: dict[str, subprocess.Popen] = {}
        self._logs = {}

    def start(self, name: str, cmd: list[str], env: dict, cwd: Path) -> subprocess.Popen:
        log = open(self.log_dir / f"{name}.log", "w", encoding="utf-8")
        log.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, env=env, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        self.procs[name], self._logs[name] = proc, log
        return proc

    def alive(self, name: str) -> bool:
        proc = self.procs.get(name)
        return proc is not None and proc.poll() is None

    def stop(self, name: str, timeout: float = 5.0) -> None:
        proc = self.procs.pop(name, None)
        if proc is None:
            return
        if proc.poll() is None:
            for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 3.0), (signal.SIGKILL, 3.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        self._logs.pop(name).close()

    def stop_all(self) -> None:
        for name in list(self.procs):
            self.stop(name)


def write_vision_config(source: Path, target: Path, confidence: Optional[float], device: Optional[str]) -> Path:
    """Copy of yolo_vision/config/vision.yaml with inference overrides (classes and image size unchanged = same model contract)."""
    import yaml

    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if confidence is not None:
        data["inference"]["confidence"] = float(confidence)
    if device is not None:
        data["inference"]["device"] = str(device)
    target.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def save_bgr_image(msg, path: Path) -> None:
    import cv2

    if msg.encoding not in ("bgr8", "rgb8"):
        return
    image = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3]
    image = image.reshape(msg.height, msg.width, 3)
    if msg.encoding == "rgb8":
        image = image[:, :, ::-1]
    cv2.imwrite(str(path), image)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--cube-source", choices=("image", "pose"), default="image",
                        help="image = rendered /top_cam -> YOLO cube_vision (default); pose = sim detector, no YOLO")
    parser.add_argument("--confidence", type=float, default=None,
                        help="override vision.yaml inference.confidence for this run (default: vision.yaml value)")
    parser.add_argument("--device", default=None, help="override vision.yaml inference.device (e.g. cpu)")
    parser.add_argument("--appearance", choices=("lab", "sim"), default="lab",
                        help="rendered colors: lab = white robot / real cube green (YOLO was trained on real photos)")
    parser.add_argument("--vision-python", type=Path, default=REPO / ".venv/bin/python3",
                        help="Python with ultralytics + rclpy + cv_bridge for cube_pose_detector")
    parser.add_argument("--yolo-dir", type=Path, default=DEFAULT_YOLO_DIR, help="yolo/ folder with install/ built")
    parser.add_argument("--ros-setup", type=Path, default=Path(os.environ.get("ROS_SETUP", Path.home() / "ros2_base/install/setup.bash")))
    parser.add_argument("--domain-id", type=int, default=77, help="ROS_DOMAIN_ID, kept apart from the real robot")
    parser.add_argument("--detector-timeout", type=float, default=60.0,
                        help="seconds to wait for the first YOLO pose of a seed (first seed includes model load)")
    parser.add_argument("--trial-timeout", type=float, default=75.0, help="wall seconds to wait for /sim/result")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    policy = args.policy.expanduser().resolve()
    if not policy.is_file():
        parser.error(f"policy not found: {policy}")
    image_mode = args.cube_source == "image"
    yolo_dir = args.yolo_dir.expanduser().resolve()
    if image_mode:
        for path, hint in ((args.vision_python, "--vision-python"),
                           (yolo_dir / "install/cube_vision", "colcon build in yolo/ (see yolo/README.md 5)"),
                           (args.ros_setup, "--ros-setup")):
            if not Path(path).expanduser().exists():
                parser.error(f"missing {path} ({hint})")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = (args.output_dir or project_directory() / "outputs/yolo_integration" / f"{stamp}_{args.cube_source}")
    out = out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "debug").mkdir(exist_ok=True)

    os.environ["ROS_DOMAIN_ID"] = str(args.domain_id)
    os.environ.setdefault("MUJOCO_GL", "egl")
    child_env = dict(os.environ, PYTHONUNBUFFERED="1")

    vision_share = yolo_dir / "install/yolo_vision/share/yolo_vision"
    cube_share = yolo_dir / "install/cube_vision/share/cube_vision"
    calibration_path = out / "sim_top_camera_calibration.yaml"
    vision_config = vision_share / "config/vision.yaml"
    config_note = {}
    if image_mode:
        from .env import PickPlaceEnv
        from .sim_camera import sim_calibration, write_calibration

        calibration = sim_calibration(PickPlaceEnv(observation_mode="student").scene)
        write_calibration(calibration_path, calibration)
        print(f"[setup] sim calibration rms {calibration['rms_error_m'] * 1000:.2f} mm -> {calibration_path}")
        if args.confidence is not None or args.device is not None:
            vision_config = write_vision_config(vision_config, out / "vision.yaml", args.confidence, args.device)
        import yaml
        config_note = yaml.safe_load(vision_config.read_text(encoding="utf-8"))["inference"]

    children = Children(out / "logs")
    py = sys.executable
    project = project_directory()

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool, String

    rclpy.init()
    node = rclpy.create_node("yolo_integration_runner")
    state = {"result": None, "status": "", "truth": {}, "poses": [], "debug": None, "joints": 0}

    def on_result(msg):
        state["result"] = json.loads(msg.data)

    def on_status(msg):
        state["status"] = msg.data

    def on_truth(msg):
        state["truth"][stamp_ns(msg.header.stamp)] = msg

    def on_pose(msg):
        state["poses"].append((time.time_ns(), msg))

    def on_debug(msg):
        state["debug"] = msg

    def on_joints(msg):
        state["joints"] += 1

    node.create_subscription(String, "/sim/result", on_result, 10)
    node.create_subscription(String, "/policy_runner/status", on_status, 10)
    node.create_subscription(PoseStamped, "/vision/cube/pose", on_pose, 50)
    node.create_subscription(PoseStamped, "/sim/cube_truth", on_truth, 50)
    node.create_subscription(Image, "/vision/debug_image", on_debug, qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", on_joints, qos_profile_sensor_data)
    enable_pub = node.create_publisher(Bool, "/policy_runner/enable", 10)

    def spin_for(seconds: float, until=None) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
            if until is not None and until():
                return True
        return False

    def matched_poses():
        """YOLO poses whose stamp equals a ground-truth frame of the current bridge."""
        return [(received, msg, state["truth"][stamp_ns(msg.header.stamp)]) for received, msg in state["poses"]
                if stamp_ns(msg.header.stamp) in state["truth"]]

    records: list[SeedRecord] = []
    try:
        if image_mode:
            ros_cmd = (f"source {shlex.quote(str(args.ros_setup))} && "
                       f"source {shlex.quote(str(yolo_dir / 'install/local_setup.bash'))} && "
                       f"exec {shlex.quote(str(args.vision_python))} -m cube_vision.cube_pose_detector --ros-args "
                       f"-r __node:=cube_pose_detector "
                       f"-p config_path:={shlex.quote(str(vision_config))} "
                       f"-p model_path:={shlex.quote(str(vision_share / 'models/vision_pose_best.pt'))} "
                       f"-p cube_config_path:={shlex.quote(str(cube_share / 'config/cube_pose.yaml'))} "
                       f"-p calibration_path:={shlex.quote(str(calibration_path))}")
            detector_env = {k: v for k, v in child_env.items() if k != "VIRTUAL_ENV"}
            children.start("cube_pose_detector", ["bash", "-c", ros_cmd], detector_env, yolo_dir)
        children.start("policy_runner", [py, "-m", "pick_place.ros_node", "--ros-args",
                                         "-p", f"policy:={policy}", "-p", "dry_run:=false"], child_env, project)
        if not spin_for(60.0, lambda: enable_pub.get_subscription_count() > 0 or not children.alive("policy_runner")) \
                or not children.alive("policy_runner"):
            raise RuntimeError(f"policy_runner did not come up, see {out / 'logs/policy_runner.log'}")
        print(f"[setup] policy={policy.name} cube_source={args.cube_source} domain={args.domain_id} "
              f"yolo inference={config_note or '-'}")

        for seed in seeds:
            rec = SeedRecord(seed)
            records.append(rec)
            wall0 = time.monotonic()
            state.update(result=None, truth={}, poses=[], debug=None, joints=0)
            if image_mode and not children.alive("cube_pose_detector"):
                raise RuntimeError(f"cube_pose_detector exited, see {out / 'logs/cube_pose_detector.log'}")
            children.start(f"bridge_seed{seed:03d}",
                           [py, "-m", "pick_place.ros_sim_bridge", "--ros-args", "-p", f"seed:={seed}",
                            "-p", f"cube_source:={args.cube_source}", "-p", f"camera_appearance:={args.appearance}"],
                           child_env, project)
            bridge = f"bridge_seed{seed:03d}"
            # 브리지 관절 상태가 1 s 이상 흐르고(정책 노드의 DDS 연결 시간 포함), 이 시드의 큐브 pose가 와야 시작한다.
            have_pose = matched_poses if image_mode else (lambda: bool(state["poses"]))
            ready = spin_for(args.detector_timeout if image_mode else 20.0,
                             lambda: (state["joints"] >= 20 and bool(have_pose())) or not children.alive(bridge))
            if not children.alive(bridge):
                raise RuntimeError(f"sim bridge exited, see {out / 'logs' / (bridge + '.log')}")
            if not ready:
                rec.outcome = "no_detection"
                rec.frames = len(state["truth"])
                if state["debug"] is not None:
                    save_bgr_image(state["debug"], out / "debug" / f"seed{seed:03d}_no_detection.png")
                print(f"[seed {seed}] no YOLO pose in {args.detector_timeout:.0f} s ({rec.frames} frames)")
            else:
                if image_mode:
                    _, first_pose, first_truth = matched_poses()[0]
                    rec.start_xy_error_mm = 1000.0 * math.hypot(
                        first_pose.pose.position.x - first_truth.pose.position.x,
                        first_pose.pose.position.y - first_truth.pose.position.y)
                    spin_for(0.3)                     # the debug image of the same frame
                    if state["debug"] is not None:
                        save_bgr_image(state["debug"], out / "debug" / f"seed{seed:03d}_start.png")
                for _attempt in range(5):        # 시작 조건(관절·검출 신선도)이 순간적으로 어긋나면 다시 시도
                    state["status"] = ""
                    enable_pub.publish(Bool(data=True))
                    spin_for(5.0, lambda: state["status"].startswith(("running", "stopped")))
                    if not state["status"].startswith("stopped: cannot start"):
                        break
                    print(f"[seed {seed}] retry enable after '{state['status']}'")
                    spin_for(1.0)
                if state["status"].startswith("stopped"):
                    rec.outcome, rec.policy_status = "cannot_start", state["status"]
                    print(f"[seed {seed}] {state['status']}")
                else:
                    got = spin_for(args.trial_timeout, lambda: state["result"] is not None)
                    rec.policy_status = state["status"]
                    if state["status"] == "running":
                        enable_pub.publish(Bool(data=False))      # judge finished first: stop the policy node
                        spin_for(0.3)
                    if got:
                        r = state["result"]
                        rec.outcome = "success" if r["success"] else ("timeout" if r["reason"] == "timeout" else "failure")
                        rec.judge_reason, rec.stage, rec.sim_time = r["reason"], r["stage"], r["sim_time"]
                    else:
                        rec.outcome = "no_result"
                    if state["debug"] is not None and image_mode:
                        save_bgr_image(state["debug"], out / "debug" / f"seed{seed:03d}_end.png")
            if image_mode:
                rec.frames = len(state["truth"])
                matched = matched_poses()
                rec.poses = len(matched)
                rest_z = CUBE_HALF_M + RESTING_MARGIN_M
                resting = [t for t in state["truth"].values() if t.pose.position.z < rest_z]
                rec.resting_frames = len(resting)
                for received, pose, truth in matched:
                    rec.latencies_ms.append((received - stamp_ns(pose.header.stamp)) / 1e6)
                    if truth.pose.position.z < rest_z:
                        rec.resting_poses += 1
                        rec.xy_errors_mm.append(1000.0 * math.hypot(pose.pose.position.x - truth.pose.position.x,
                                                                    pose.pose.position.y - truth.pose.position.y))
                        rec.yaw_errors_deg.append(quarter_error_deg(yaw_of(pose), yaw_of(truth)))
            children.stop(bridge)
            rec.wall_s = time.monotonic() - wall0
            s = rec.summary()
            print(f"[seed {seed}] {rec.outcome:12s} {rec.judge_reason:28s} sim_t={rec.sim_time} "
                  f"det={s['detection_rate']} rest_det={s['resting_detection_rate']} "
                  f"xy_med={s['xy_error_mm_median']}mm yaw_med={s['yaw_error_deg_median']}deg "
                  f"lat={s['latency_ms_median']}ms status='{rec.policy_status}'", flush=True)
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        children.stop_all()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    rows = [r.summary() for r in records]
    successes = sum(r["outcome"] == "success" for r in rows)
    def pooled(attr):
        return [v for r in records for v in getattr(r, attr)]
    xy, yaw, lat = pooled("xy_errors_mm"), [abs(v) for v in pooled("yaw_errors_deg")], pooled("latencies_ms")
    frames, poses = sum(r.frames for r in records), sum(r.poses for r in records)
    rest_frames, rest_poses = sum(r.resting_frames for r in records), sum(r.resting_poses for r in records)
    summary = {
        "created": stamp, "policy": str(policy), "cube_source": args.cube_source,
        "yolo_inference": config_note, "appearance": args.appearance if image_mode else None, "seeds": seeds,
        "successes": successes, "trials": len(rows),
        "outcomes": {k: sum(r["outcome"] == k for r in rows) for k in sorted({r["outcome"] for r in rows})},
    }
    if image_mode:
        summary.update({
            "detection_rate": round(poses / frames, 3) if frames else None,
            "resting_detection_rate": round(rest_poses / rest_frames, 3) if rest_frames else None,
            "xy_error_mm": {"median": round(float(np.median(xy)), 2), "p95": round(float(np.percentile(xy, 95)), 2),
                            "max": round(float(np.max(xy)), 2)} if xy else None,
            "yaw_error_deg": {"median": round(float(np.median(yaw)), 2), "p95": round(float(np.percentile(yaw, 95)), 2),
                              "max": round(float(np.max(yaw)), 2)} if yaw else None,
            "latency_ms": {"median": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)}
            if lat else None,
        })
    summary["per_seed"] = rows
    (out / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if rows:
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"\n{successes}/{len(rows)} success  outcomes={summary['outcomes']}")
    if image_mode:
        print(f"YOLO detection {summary['detection_rate']} (resting cube {summary['resting_detection_rate']}), "
              f"xy error {summary['xy_error_mm']} mm, yaw error {summary['yaw_error_deg']} deg, "
              f"latency {summary['latency_ms']} ms")
    print(f"results: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
