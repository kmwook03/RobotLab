#!/usr/bin/env python3
"""RobotLab 02 한 칸 거리 점검. 센서 토픽만 구독하고 설정과 구동 상태를 변경하지 않는다.

source ~/RobotLab/field_setup.bash 02
python -m pick_place.reach_x_check camera
python -m pick_place.reach_x_check arm

camera는 비전 노드만 실행한다. arm은 별도로 운용 가이드 4.5절의
수동 점검 조건에서만 사용한다. 이 프로그램은 토크 상태를 확인하지 못한다.
"""
import argparse
from pathlib import Path
import time

import numpy as np


def setup(mode, root):
    if mode == "camera":
        from geometry_msgs.msg import PoseStamped

        def read(msg):
            if msg.header.frame_id != "base_link":
                raise ValueError("pose의 기준 좌표계가 base_link인지 확인하세요.")
            return 1000 * np.array([msg.pose.position.x, msg.pose.position.y])

        return PoseStamped, "/vision/cube/pose", read

    from sensor_msgs.msg import JointState
    import yaml
    from .zero_calibrate import ZeroCalibrator
    from .scene import ROBOT_JOINT_NAMES
    path = root / "robot_params.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    names = params.get("joint_names", ROBOT_JOINT_NAMES)
    signs = np.array(params.get("joint_signs", [1.0] * 6), dtype=float)
    offsets = np.array(params.get("joint_offsets", [0.0] * 6), dtype=float)
    if len(names) != 6 or len(set(names)) != 6 or signs.shape != (6,) or offsets.shape != (6,):
        raise ValueError("02 관절 이름, 부호, 영점의 개수를 확인하세요.")
    print(f"02 설정 {path.resolve()}\njoint_offsets = {offsets.tolist()}")
    cal = ZeroCalibrator()

    def read(msg):
        values = dict(zip(msg.name, msg.position))
        if not all(n in values for n in names):
            raise ValueError("joint_states의 관절 이름과 02 설정이 맞지 않습니다.")
        q = np.array([values[n] for n in names])
        return (cal.tip(signs * q + offsets) - [0, 0, cal.surface_z]) * 1000

    return JointState, "/joint_states", read


def summarize(samples, mode):
    print("\n중앙값으로 비교한 위치와 X 오차 (mm)")
    medians = []
    for x in sorted(samples):
        positions = np.array(samples[x])
        avg = np.median(positions, axis=0)
        medians.append(avg[0])
        print(f"기준 {x:3d}   X {avg[0]:6.1f}   오차 {avg[0]-x:+5.1f}   Y {avg[1]:+5.1f}"
              f"   반복 간 X 차이 {np.ptp(positions[:, 0]):.1f}")
    span = medians[2] - medians[0]
    bend = medians[1] - (medians[0] + medians[2]) / 2
    print(f"한 칸의 측정 길이 {span:.1f} mm   60 mm 대비 {span-60:+.1f} mm")
    print(f"반 칸 위치가 양 끝의 중간값에서 벗어난 거리 {bend:+.1f} mm")
    if mode == "camera":
        print("X 오차가 음수이면 카메라가 큐브를 실제보다 가깝게 보고 있습니다.")
    else:
        print("X 오차가 양수이면 계산한 고정 집게 끝이 실물보다 멀리 있습니다.")
    print("표시값을 그대로 설정에 더하지 마세요. 배치 오차와 반복 간 차이도 확인하세요.")
    return span


def run(node, mode, root):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data

    cls, topic, read = setup(mode, root)
    print(f"{topic} 읽기 전용 점검. 좌우 기준은 빨간 점을 지나는 중앙선입니다.")
    if mode == "camera":
        print("정책과 팔 구동을 멈춘 상태에서 팔이 가리지 않게 하세요. 같은 방향의 큐브 중심을 맞춥니다.")
    else:
        print("정책 종료, 팔 지지, 토크 해제 확인 후에만 진행하세요. 고정 집게 끝을 사용합니다.")
        print("집게를 수직에 가깝게 하고 자세와 손목 방향을 일정하게 유지하세요. 무리해서 닿지 마세요.")
    buf = []
    last_stamp = -1

    def collect(msg):
        nonlocal last_stamp
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if stamp <= last_stamp:
            return
        last_stamp = stamp
        v = read(msg)
        if np.isfinite(v).all():
            buf.append(v)

    node.create_subscription(cls, topic, collect, qos_profile_sensor_data)
    samples = {270: [], 300: [], 330: []}
    names = {270: "빨간 점", 300: "앞으로 반 칸", 330: "앞으로 한 칸"}
    # 연속해서 같은 지점을 재지 않고 매번 다시 놓게 한다.
    for step, x in enumerate((270, 300, 330, 270, 330, 300), 1):
        while True:
            if input(f"[{step}/6] {names[x]} ({x} mm) 에 맞춘 뒤 Enter, 종료는 q > ").strip().lower() == "q":
                return
            if len(node.get_publishers_info_by_topic(topic)) > 1:
                raise SystemExit("같은 토픽을 발행하는 노드가 여럿입니다. 발행자를 확인하세요.")
            # 위치를 옮기기 전 큐에 남은 메시지와 전환 구간을 버린다.
            until = time.monotonic() + 0.55
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.04)
            buf.clear()
            until = time.monotonic() + 7.0
            while len(buf) < 20 and time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.1)
            if len(buf) < 20:
                print(f"7초 동안 새 표본 {len(buf)}/20개. 토픽과 가림을 확인하고 다시 측정하세요.")
                continue
            values = np.array(buf)
            med = np.median(values, axis=0)
            width = np.percentile(values[:,0],90) - np.percentile(values[:,0],10)
            z = f"   작업면 위 {med[2]:+.1f}" if len(med)==3 else ""
            print(f"X {med[0]:.1f}   Y {med[1]:+.1f}{z}   X 오차 {med[0]-x:+.1f}   X 10~90% 폭 {width:.1f} mm")
            answer = input("채택 Enter, 같은 위치 다시 측정 r, 종료 q > ").strip().lower()
            if answer == "q":
                return
            if answer:
                continue
            samples[x].append(med)
            break
    summarize(samples, mode)


def main():
    parser = argparse.ArgumentParser(description="RobotLab 02 거리별 X 좌표 비교")
    parser.add_argument("mode", choices=("camera", "arm"))
    args = parser.parse_args()
    import rclpy
    rclpy.init(args=[])
    node = rclpy.create_node("robotlab_reach_x_check", enable_rosout=False, start_parameter_services=False)
    try:
        run(node, args.mode, Path(__file__).resolve().parents[1])
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
