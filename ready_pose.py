"""준비 자세로 이동 (현장 보조 스크립트, 정책 코드와 별개).

    source ~/RobotLab/field_setup.bash 01v3 && python ~/RobotLab/ready_pose.py   # 최종 모델 01v3
    (field_run.sh 메뉴의 r이 같은 일을 한다)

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
from std_msgs.msg import String

TOLERANCE_DEG = 2.0
NEAR_DEG = 5.0
TIMEOUT_S = 8.0


def main() -> int:
    here = Path.cwd()
    config_path = here / "config" / "config.yaml"
    if not config_path.exists():
        config_path = here / "config.yaml"
    params_path = here / "robot_params.yaml"
    if not config_path.exists() or not params_path.exists():
        print(f"config 또는 robot_params.yaml이 없다: {here} (field_setup.bash 01v3으로 시작)")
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
    now: dict = {}
    status: list = []
    node.create_subscription(JointState, "/joint_states", lambda m: now.update(zip(m.name, m.position)), 10)
    node.create_subscription(String, "/policy_runner/status", lambda m: status.append(m.data), 10)

    # 회차 진행 중인지 1.5 s 동안 본다 (정책은 회차 중 1 s마다 running을 발행).
    end = time.time() + 1.5
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if "running" in status:
        print("회차가 진행 중이다. 회차를 멈춘 뒤(field_run.sh의 s) 다시 실행한다.")
        rclpy.shutdown()
        return 1
    # 정책·카메라·기록이 함께 돌면 새 노드의 연결(DDS discovery)이 1.5 s를 넘길 때가 있다 (2026-12-18).
    end = time.time() + 6.0
    while len(now) < 6 and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if len(now) < 6:
        print("/joint_states를 6초 동안 받지 못했다. 드라이버 로그(field_logs/session_*/driver.log)를 확인한다.")
        rclpy.shutdown()
        return 1

    msg = JointState()
    msg.name = names
    msg.position = [float(v) for v in target]
    reached = False
    end = time.time() + TIMEOUT_S
    while time.time() < end:
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)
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
