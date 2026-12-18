"""준비 자세로 이동 (현장 보조 스크립트, 정책 코드와 별개).

    source ~/RobotLab/field_setup.bash 02 && python ~/RobotLab/ready_pose.py   # 02

현재 폴더의 robot_params.yaml(부호·영점)과 config(ready_qpos, gripper.open_rad)로 실물 목표를 계산해
/joint_targets에 20 Hz로 계속 보낸다. 드라이버는 목표가 0.3 s 끊기면 그 자리에서 멈추므로 한 번 보내기로는
큰 이동이 중간에 멈춘다. 모든 관절이 2° 안에 들어오거나 시간이 다 되면 끝나고 관절별 차이를 출력한다.
회차가 진행 중(/policy_runner/status = running)이면 보내지 않는다. 토크가 꺼져 있으면 팔은 움직이지 않는다.
"""

from pathlib import Path
import sys
import time

import numpy as np
import rclpy
import yaml
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String
from rclpy.qos import qos_profile_sensor_data

TOLERANCE_DEG = 2.0
NEAR_DEG = 5.0
TIMEOUT_S = 8.0


def reset_torque(node):
    """Confirm policy stop before sending a separate, operator-authorized off request."""
    status = []
    sub = node.create_subscription(String, "/policy_runner/status", lambda m: status.append(m.data), 10)
    stop = node.create_publisher(Bool, "/policy_runner/enable", 10)
    off = node.create_publisher(Bool, "/safety/torque_enable", 10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if stop.get_subscription_count() == off.get_subscription_count() == node.count_publishers("/policy_runner/status") == 1:
            break
    else:
        print("B 드라이버와 D 정책 노드 연결을 확인하세요. 토크 해제 요청을 보내지 않았습니다.")
        return 1
    status.clear()
    stop.publish(Bool(data=False))
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if status and status[-1] == "stopped: operator":
            break
    else:
        print("정책 정지 응답 없음. 토크 해제 취소")
        return 1
    if input("팔과 물체를 받쳐 낙하를 막은 뒤 OFF 입력 (그 외 취소): ").strip() != "OFF":
        return 1
    deadline = time.monotonic() + 1.3
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if status[-1] != "stopped: operator" or off.get_subscription_count() != 1 or node.count_publishers("/policy_runner/status") != 1:
            print("연결 또는 정책 상태 변경. 토크 해제 취소")
            return 1
    off.publish(Bool(data=False))
    time.sleep(.3)
    print("토크 해제 요청 전송. B에서 Servo torque disabled 확인 전까지 팔을 받쳐 주세요.")
    return 0


def main() -> int:
    if sys.argv[1:] == ["--reset"]:
        rclpy.init()
        try:
            return reset_torque(rclpy.create_node("reset_torque"))
        finally:
            rclpy.shutdown()
    if sys.argv[1:]:
        print("사용법: python ready_pose.py [--reset]")
        return 1
    here = Path.cwd()
    config_path = here / "config" / "config.yaml"
    if not config_path.exists():
        config_path = here / "config.yaml"
    params_path = here / "robot_params.yaml"
    if not config_path.exists() or not params_path.exists():
        print(f"config 또는 robot_params.yaml이 없다: {here} (field_setup.bash 02로 시작)")
        return 1
    params = yaml.safe_load(params_path.read_text())["/**"]["ros__parameters"]
    task = yaml.safe_load(config_path.read_text())["task"]
    ready = np.array(task["robot"]["ready_qpos"], float)
    ready[5] = float(task["gripper"]["open_rad"])
    names = list(params["joint_names"])
    target = (ready - np.array(params["joint_offsets"], float)) / np.array(params["joint_signs"], float)

    rclpy.init()
    node = rclpy.create_node("send_ready_pose")
    pub = node.create_publisher(JointState, "/joint_targets", 10)
    now = {}
    received = float("-inf")
    reason = "메시지 없음"
    busy = False

    def joints(m):
        nonlocal received, reason
        positions = dict(zip(m.name, m.position))
        if not all(k in positions and np.isfinite(positions[k]) for k in names):
            reason = "관절 이름 누락 또는 잘못된 값"
            return
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if not -.05 <= node.get_clock().now().nanoseconds * 1e-9 - stamp <= .15:
            reason = "오래된 관절 메시지"
            return
        now.update(positions)
        received = time.monotonic()

    def policy(m):
        nonlocal busy
        busy |= m.data in ("running", "returning")

    sub = node.create_subscription(JointState, "/joint_states", joints, qos_profile_sensor_data)
    state = node.create_subscription(String, "/policy_runner/status", policy, 10)
    deadline = time.monotonic() + 12
    connected = None
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if busy:
            print("정책 실행 또는 복귀 중. Ready 이동 취소")
            rclpy.shutdown()
            return 1
        if (node.count_publishers('/joint_states') == pub.get_subscription_count() == node.count_publishers('/policy_runner/status') == 1
                and time.monotonic() - received <= .15):
            connected = connected or time.monotonic()
            if time.monotonic() - connected >= 1.5:
                break
        else:
            connected = None
    else:
        print(f"연결 대기 초과: joint_states 발행={node.count_publishers('/joint_states')}, "
              f"joint_targets 구독={pub.get_subscription_count()}, 정책 상태 발행={node.count_publishers('/policy_runner/status')}, "
              f"관절={reason if not now else '수신 이력 있음'}")
        rclpy.shutdown()
        return 1

    msg = JointState()
    msg.name = names
    msg.position = [float(v) for v in target]
    reached = False
    end = time.monotonic() + TIMEOUT_S
    while time.monotonic() < end:
        if (busy or time.monotonic() - received > .15 or node.count_publishers('/joint_states') != 1
                or pub.get_subscription_count() != 1 or node.count_publishers('/policy_runner/status') != 1):
            print("Ready 취소: 연결, 정책 상태 또는 관절 데이터 확인")
            rclpy.shutdown()
            return 1
        msg.header.stamp = node.get_clock().now().to_msg()
        pub.publish(msg)
        tick = time.monotonic() + .05
        while time.monotonic() < tick and not busy:
            rclpy.spin_once(node, timeout_sec=max(0., tick - time.monotonic()))
        if busy or time.monotonic() - received > .15:
            rclpy.shutdown()
            return 1
        error = np.array([now[k] for k in names]) - target
        if np.all(np.abs(error) < np.radians(TOLERANCE_DEG)):
            reached = True
            break
    error = np.degrees(np.array([now[k] for k in names]) - target)
    for name, e in zip(names, error):
        print(f"{name:14s} 차이 {e:+6.1f} deg")
    worst = float(np.max(np.abs(error)))
    if reached:
        print("READY_POSE OK")
    elif worst <= NEAR_DEG:
        # 서보는 중력을 받는 관절(특히 elbow_flex)에서 목표보다 몇 도 덜 간 채 멈출 수 있다. 회차 시작에는 지장이 없다.
        print(f"READY_POSE OK (근접: 최대 {worst:.1f}°, 중력 처짐)")
        reached = True
    else:
        print("READY_POSE NOT REACHED: 토크가 켜졌는지, 팔이 막혔는지 확인")
    rclpy.shutdown()
    return 0 if reached else 2


if __name__ == "__main__":
    sys.exit(main())
