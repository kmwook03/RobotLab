"""현장 점검 (약 10초): 정책을 돌리기 전에 필요한 것이 다 갖춰졌는지 한 번에 확인한다. 로봇을 움직이지 않는다.

    python -m pick_place.preflight --ros-args --params-file robot_params.yaml -p policy:=policies/<정책>.zip

확인하는 것
    정책 파일    존재, SHA-256(알려진 파일인지), 학생 정책·환경 버전, 한 제어 주기 계산 시간 (50 ms 주기에서 40 ms 미만)
    관절         /joint_states 발행 주기, 관절 이름, 그리퍼 effort, 모델 관절 범위, 준비 자세와의 차이, 빈 그리퍼 부하
    발행자 수    /joint_states 발행자가 둘 이상이면 시뮬레이션 브리지와 실물 드라이버가 섞인 것 (ROS_DOMAIN_ID 확인)
    카메라       /vision/cube1/detected (검출기 동작), /vision/cube/pose 주기·나이(시계)·위치(시작 범위 안인지)
    보정 파일    top_camera_calibration.yaml의 RMS (3 mm 이하)
    설정         관절 속도 제한, 영점(도 단위) 표시

출력: 항목마다 [PASS]/[WARN]/[FAIL] 한 줄, 마지막 줄 "PREFLIGHT PASS|WARN|FAIL" (FAIL이면 종료 코드 1).
log_dir를 주면 같은 내용을 preflight_<시각>.json으로 남긴다. 결과는 판단 근거일 뿐이고 장비 안전 확인을 대신하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Optional

import numpy as np
import yaml

from .scene import GRIPPER, ROBOT_JOINT_NAMES

# 실물에 올릴 수 있는 학생 정책 (Doc/01_RobotLab_SAC_Curriculum/README.md)
KNOWN_POLICIES = {
    "2214c11a631301f0c0a2078a9c7eefa072db71f42cb6f7478a7695d877faaf66": "asym_s13_v4l_policy_best (실물 기본, 끌기 판정·선생 teacher_s13_v4_long으로 학습)",
    "1f8a7cd4d5cd10d5a08b3faa67dc8709580d6bdeb7051742625c2ac8112a01bd": "asym_s13_v2_speed_policy_final (이전 기본, 큐브를 끄는 경향, 비교용)",
    "f997b4f737f7a9fbf739335277d0fb675c140d60940c60db1756d84085084111": "asym_s13_v1_policy_best (속도 제한 전 학습, 비교용)",
    "758d7652789c7c7398c207b2b5c08b28c00530b30dbb471bc38b13c85ee37fed": "distill_s13_h4_long_policy_best (비교용)",
}
START_X = (0.270, 0.330)
START_Y = (-0.060, 0.060)
SQUARE_M, RED_DOT = 0.060, np.array([0.270, 0.0])
CALIBRATION_CANDIDATES = (str(Path(__file__).resolve().parents[3] /
                              "yolo/cube_vision/config/top_camera_calibration.yaml"),)


@dataclass
class Report:
    items: list = field(default_factory=list)

    def add(self, level: str, name: str, detail: str) -> None:
        self.items.append({"level": level, "name": name, "detail": detail})

    @property
    def verdict(self) -> str:
        levels = {i["level"] for i in self.items}
        return "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"

    def print(self) -> None:
        for i in self.items:
            print(f"[{i['level']}] {i['name']}: {i['detail']}")
        print(f"PREFLIGHT {self.verdict}", flush=True)


def describe_corner(xy) -> str:
    f, l = np.rint((np.asarray(xy) - RED_DOT) / SQUARE_M).astype(int)
    d = (np.asarray(xy) - RED_DOT - SQUARE_M * np.array([f, l])) * 1000
    return f"빨간 점 앞 {f}칸 왼쪽 {l}칸 꼭짓점에서 ({d[0]:+.0f}, {d[1]:+.0f}) mm"


# ------------------------------------------------------------------ 순수 판정 (ROS 없음, 테스트 대상)
def check_policy_file(report: Report, path: Path) -> None:
    if not path.is_file():
        report.add("FAIL", "정책 파일", f"없음: {path}")
        return
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    known = KNOWN_POLICIES.get(digest)
    report.add("PASS" if known else "WARN", "정책 SHA-256",
               f"{known} ({digest[:12]}…)" if known else f"알려진 목록에 없음 ({digest[:12]}…). 맞는 파일인지 확인")


def check_joints(report: Report, q: np.ndarray, rate_hz: float, has_effort: bool, load: Optional[float],
                 joint_range: np.ndarray, ready: np.ndarray, gripper_open: float, stamp_age_s: Optional[float]) -> None:
    report.add("PASS" if rate_hz >= 15 else "FAIL" if rate_hz < 8 else "WARN", "/joint_states 주기",
               f"{rate_hz:.0f} Hz (정책은 0.15 s보다 오래된 관절값이면 멈춘다)")
    if stamp_age_s is not None and stamp_age_s > 0.15:
        report.add("WARN", "/joint_states 시각", f"header.stamp가 {stamp_age_s:.2f} s 전 (드라이버 시계나 지연 확인)")
    report.add("PASS" if has_effort else "FAIL", "그리퍼 effort",
               "있음" if has_effort else "없음: arm_driver_load로 드라이버를 띄웠는지 확인 (운용 가이드 4.1)")
    low, high = joint_range[:, 0], joint_range[:, 1]
    outside = [ROBOT_JOINT_NAMES[i] for i in range(6) if not low[i] - 1e-3 <= q[i] <= high[i] + 1e-3]
    report.add("FAIL" if outside else "PASS", "관절 범위",
               f"모델 범위 밖: {outside} (부호·영점 확인)" if outside else "모두 모델 범위 안")
    deviation = np.degrees(q[:5] - ready[:5])
    worst = int(np.argmax(np.abs(deviation)))
    report.add("PASS" if abs(deviation[worst]) <= 3.0 else "WARN", "준비 자세",
               f"최대 차이 {ROBOT_JOINT_NAMES[worst]} {deviation[worst]:+.1f}° (회차 시작 전 3° 안으로, 운용 가이드 5절)")
    opened = q[GRIPPER] >= gripper_open - 0.10
    report.add("PASS" if opened else "WARN", "그리퍼 열림",
               f"q_sim {q[GRIPPER]:.2f} rad (≥ {gripper_open - 0.10:.2f}이어야 회차 시작)")
    if load is not None and opened:
        report.add("PASS" if abs(load) < 0.3 else "WARN", "빈 그리퍼 부하",
                   f"{load:+.2f} N·m (열린 빈 그리퍼는 |부하| < 0.3이어야 파지로 오인하지 않음, 운용 가이드 4.6)")


def check_gripper_params(report: Report, gripper_offset: float, load_scale: float, source: str) -> None:
    """측정 전 기본값이면 알린다. 그리퍼 영점 0으로 실제 구동하면 STS3215 과부하가 날 수 있다 (운용 가이드 4.5)."""
    if gripper_offset == 0.0:
        report.add("FAIL", "그리퍼 영점", "기본값 0 (측정 전). 실제 구동 전에 zero_calibrate의 g로 정한다 (과부하 위험, 운용 가이드 4.5 끝)")
    else:
        report.add("PASS", "그리퍼 영점", f"{gripper_offset:+.3f} rad")
    if source == "effort" and load_scale == 1.0:
        report.add("FAIL", "그리퍼 부하 배율", "기본값 1.0 (측정 전). 운용 가이드 4.6으로 정한다 (틀리면 파지 판단이 틀림)")


def check_publishers(report: Report, joint_state_publishers: int, joint_target_publishers: int) -> None:
    if joint_state_publishers > 1:
        report.add("FAIL", "/joint_states 발행자", f"{joint_state_publishers}개: 시뮬레이션 브리지와 실물 드라이버가 같은 "
                   "ROS_DOMAIN_ID에 있다. 브리지를 끄거나 도메인을 나눈다")
    elif joint_state_publishers == 1:
        report.add("PASS", "/joint_states 발행자", "1개")
    if joint_target_publishers > 0:
        report.add("WARN", "/joint_targets 발행자", f"{joint_target_publishers}개가 이미 있다. 정책 노드를 띄우기 전이라면 "
                   "다른 노드(이전 정책 노드, 시험용 pub)가 로봇에 목표를 보내고 있는지 확인")


def check_camera(report: Report, detected_count: int, detected_true: int, pose_rate_hz: float,
                 pose_age_s: Optional[float], pose_xy: Optional[np.ndarray]) -> None:
    if detected_count == 0:
        if pose_xy is None:
            report.add("FAIL", "검출기", "/vision/cube1/detected도 pose도 오지 않는다: cube_vision launch가 꺼져 있다")
            return
        report.add("WARN", "검출기", "/vision/cube1/detected 없이 pose만 온다 (시뮬레이션 브리지라면 정상)")
    else:
        report.add("PASS" if detected_true else "FAIL", "큐브 검출", f"프레임 {detected_count}개 중 {detected_true}개 검출"
                   + ("" if detected_true else ": 큐브가 보이는지, 조명 확인"))
    if pose_xy is None:
        if detected_true:
            report.add("FAIL", "/vision/cube/pose", "검출은 되는데 pose가 없다: 보정 파일이 없거나 색상 분할 실패 "
                       "(debug_image의 이유 확인)")
        return
    report.add("PASS" if pose_rate_hz >= 5 else "WARN", "/vision/cube/pose 주기", f"{pose_rate_hz:.1f} Hz")
    if pose_age_s is not None:
        bad = pose_age_s < -0.05 or pose_age_s > 0.5
        report.add("FAIL" if bad else "PASS", "카메라 시각",
                   f"pose 나이 {pose_age_s:.2f} s" + (" (시계가 다르면 camera_stamp:=receipt)" if bad else ""))
    inside = START_X[0] <= pose_xy[0] <= START_X[1] and START_Y[0] <= pose_xy[1] <= START_Y[1]
    report.add("PASS" if inside else "WARN", "큐브 위치",
               f"base ({pose_xy[0]*1000:.0f}, {pose_xy[1]*1000:.0f}) mm = {describe_corner(pose_xy)}"
               + ("" if inside else " (시작 범위 밖)"))


def check_calibration_file(report: Report, path: Optional[Path]) -> None:
    if path is None or not path.is_file():
        report.add("WARN", "카메라 보정 파일", f"찾지 못함 ({path or ', '.join(CALIBRATION_CANDIDATES)}). "
                   "-p calibration_file:=<경로>")
        return
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rms = float(data.get("rms_error_m", math.inf))
    report.add("PASS" if rms <= 0.003 else "FAIL", "카메라 보정 RMS",
               f"{rms*1000:.1f} mm, {len(data.get('points', []))}점, {data.get('created', '?')} ({path})"
               + ("" if rms <= 0.003 else ": cube_calibrate.py로 다시 보정"))


# ------------------------------------------------------------------ ROS 노드
def main(argv: Optional[list[str]] = None) -> int:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool

    from .perception import CubeDetection
    from .ros_node import joint_state_to_sim
    from .runtime import PolicyRuntime

    rclpy.init(args=argv if argv is not None else sys.argv)
    node = Node("preflight")
    p = node.declare_parameter
    for name, default in (("policy", ""), ("config", ""), ("joint_names", list(ROBOT_JOINT_NAMES)),
                          ("joint_signs", [1.0] * 6), ("joint_offsets", [0.0] * 6), ("gripper_load_source", "effort"),
                          ("gripper_load_scale", 1.0), ("duration_s", 4.0), ("calibration_file", ""),
                          ("log_dir", ""), ("target_message", "joint_state"), ("camera_stamp", "header"),
                          ("assumed_latency_s", 0.10)):
        p(name, default)
    g = lambda name: node.get_parameter(name).value      # noqa: E731
    report = Report()
    now = lambda: node.get_clock().now().nanoseconds * 1.0e-9      # noqa: E731

    joints, poses, detected = [], [], []
    node.create_subscription(JointState, "/joint_states", lambda m: joints.append((now(), m)), qos_profile_sensor_data)
    node.create_subscription(PoseStamped, "/vision/cube/pose", lambda m: poses.append((now(), m)), 10)
    node.create_subscription(Bool, "/vision/cube1/detected", lambda m: detected.append(bool(m.data)), 10)
    end = time.monotonic() + float(g("duration_s"))
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    duration = float(g("duration_s"))
    report.add("PASS", "ROS", f"ROS_DOMAIN_ID={__import__('os').environ.get('ROS_DOMAIN_ID', '0(기본)')}, {duration:.0f}초 수신")

    check_publishers(report, node.count_publishers("/joint_states"), node.count_publishers("/joint_targets"))

    # 정책
    policy_path = Path(str(g("policy"))).expanduser()
    runtime = None
    check_policy_file(report, policy_path)
    if policy_path.is_file():
        try:
            runtime = PolicyRuntime(policy_path, str(g("config")) or None)
            report.add("PASS", "정책 불러오기", f"학생 정책, 관측 이력 {runtime.history.length}")
        except Exception as error:                                   # noqa: BLE001
            report.add("FAIL", "정책 불러오기", str(error))

    # 관절
    names = [str(n) for n in g("joint_names")]
    signs, offsets = np.asarray(g("joint_signs"), float), np.asarray(g("joint_offsets"), float)
    q = load = None
    from .env import load_config
    from .scene import Scene, project_directory
    task = load_config(str(g("config")) or None)["task"]
    if runtime is not None:
        joint_range, closing = runtime.scene.joint_range, runtime.controller._closing_sign
    else:
        scene = Scene(project_directory() / "models" / task["model_file"], surface_z=task["surface_z_m"])
        joint_range = scene.joint_range
        closing = float(np.sign(task["gripper"]["closed_rad"] - task["gripper"]["open_rad"]))
    source, scale = str(g("gripper_load_source")), float(g("gripper_load_scale"))
    if not joints:
        report.add("FAIL", "/joint_states", "받지 못함: 드라이버(arm_driver_load)가 꺼졌거나 ROS_DOMAIN_ID가 다르다")
    else:
        msg = joints[-1][1]
        has_effort = True
        try:
            q, load = joint_state_to_sim(msg, names, signs, offsets, source, scale, closing)
        except RuntimeError as error:
            if "missing" in str(error):
                report.add("FAIL", "관절 이름", f"{error} (robot_params.yaml joint_names, 운용 가이드 4.3)")
            else:                                                    # 그리퍼 effort 없음
                has_effort = False
                q, load = joint_state_to_sim(msg, names, signs, offsets, "none", 1.0, closing)
        if source == "none":
            report.add("WARN", "그리퍼 부하", "gripper_load_source=none: 파지 추정이 항상 거짓 (정책 성능이 크게 떨어짐)")
        if q is not None:
            span = joints[-1][0] - joints[0][0]
            rate = (len(joints) - 1) / span if span > 0 else 0.0
            ready = np.asarray(task["robot"]["ready_qpos"], dtype=float)
            stamp = float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)
            check_joints(report, q, rate, has_effort, load if has_effort and source == "effort" else None,
                         joint_range, ready, float(task["gripper"]["open_rad"]),
                         joints[-1][0] - stamp if stamp > 0 else None)          # 받은 시각 - 발행 시각
    check_gripper_params(report, float(offsets[GRIPPER]), scale, source)
    speed = task["control"].get("max_joint_speed_rad_s")
    report.add("PASS" if speed else "WARN", "관절 속도 제한",
               f"{speed} rad/s (드라이버와 같아야 함, 운용 가이드 4.7)" if speed else "config에 없음")
    report.add("PASS", "영점 (도)", ", ".join(f"{n} {math.degrees(v):+.1f}" for n, v in zip(ROBOT_JOINT_NAMES, offsets)))

    # 카메라
    pose_xy = pose_age = None
    pose_rate = 0.0
    if poses:
        last_time, last = poses[-1]
        pose_xy = np.array([last.pose.position.x, last.pose.position.y])
        if str(g("camera_stamp")) == "header":
            taken = float(last.header.stamp.sec) + 1e-9 * float(last.header.stamp.nanosec)
            pose_age = last_time - taken                                  # 받은 시각 - 촬영 시각
        span = poses[-1][0] - poses[0][0]
        pose_rate = (len(poses) - 1) / span if span > 0 else 0.0
    check_camera(report, len(detected), sum(detected), pose_rate, pose_age, pose_xy)
    calibration = str(g("calibration_file"))
    path = Path(calibration).expanduser() if calibration else next(
        (Path(c).expanduser() for c in CALIBRATION_CANDIDATES if Path(c).expanduser().is_file()), None)
    check_calibration_file(report, path)

    # 한 제어 주기 계산 시간 (실제 측정값으로 runtime.step, 목표는 보내지 않음)
    if runtime is not None:
        try:
            durations = []
            if q is not None and pose_xy is not None and runtime.check_ready(q) is None:
                last = poses[-1][1]
                yaw = 2.0 * math.atan2(last.pose.orientation.z, last.pose.orientation.w)
                detection = CubeDetection(time=now(), xy=pose_xy, yaw=yaw)
                runtime.reset(now(), q, detection)
                for k in range(40):
                    t0 = time.perf_counter()
                    runtime.step(now(), q, float(load or 0.0), detection if k % 2 == 0 else None)
                    durations.append(time.perf_counter() - t0)
                what = "runtime.step (IK + 정책)"
            else:
                observation = np.zeros(runtime.policy.observation_space.shape, dtype=np.float32)
                for _ in range(40):
                    t0 = time.perf_counter()
                    runtime.policy.predict(observation, deterministic=True)
                    durations.append(time.perf_counter() - t0)
                what = "정책 계산만 (관절·카메라·그리퍼 열림이 갖춰지지 않아 IK 제외)"
            ms = np.asarray(durations[5:]) * 1000
            p99 = float(np.percentile(ms, 99))
            report.add("PASS" if p99 < 20 else "WARN" if p99 < 40 else "FAIL", "계산 시간",
                       f"{what}: 평균 {ms.mean():.1f} ms, 상위 1% {p99:.1f} ms (주기 50 ms, 40 ms 넘으면 경고)")
        except Exception as error:                                   # noqa: BLE001
            report.add("WARN", "계산 시간", f"측정 실패: {error}")

    report.print()
    log_dir = str(g("log_dir"))
    if log_dir:
        out = Path(log_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"preflight_{datetime.now():%H%M%S}.json"
        path.write_text(json.dumps({"verdict": report.verdict, "items": report.items}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        print(f"기록: {path}")
    node.destroy_node()
    rclpy.shutdown()
    return 1 if report.verdict == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
