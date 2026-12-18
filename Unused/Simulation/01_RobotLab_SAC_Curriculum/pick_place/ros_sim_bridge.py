"""ROS 2 sim bridge: MuJoCo plays the real arm and top camera, for testing ros_node.py without hardware.

실물 드라이버를 종료하고 Model/01_RobotLab_SAC_Curriculum/실물_운용_가이드.md 2.4절의 격리된 A~C 창을 쓴다.
    source ~/RobotLab/field_setup.bash 01 &&
    export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 &&
    python -m pick_place.ros_sim_bridge --ros-args -p seed:=0

실물과 같은 토픽을 쓴다.
    발행  /joint_states (sensor_msgs/JointState, effort = 서보 actuator 힘)
          /vision/cube/pose (geometry_msgs/PoseStamped, header.stamp = 촬영 시각; SimTopCameraDetector의 주기·지연·잡음)
          /sim/result (std_msgs/String, 판정 결과 JSON, 회차가 끝날 때 한 번)
    구독  /joint_targets (sensor_msgs/JointState)

-p cube_source:=image 이면 /vision/cube/pose 대신 탑 카메라 영상을 그려 보낸다 (YOLO 통합 시험,
pick_place.yolo_integration). 실물처럼 yolo/cube_vision 노드가 영상에서 /vision/cube/pose를 만든다.
MUJOCO_GL=egl 등 offscreen 렌더링 환경이 필요하다.
    발행  /top_cam (sensor_msgs/Image, bgr8, image_width x image_height, camera_period_s 주기, header.stamp = 촬영 시각)
          /sim/cube_truth (geometry_msgs/PoseStamped, 같은 촬영 시각의 실제 큐브 중심 xyz와 yaw. 검출 오차 기록용)

물리는 벽시계에 맞춰 20 Hz로 진행하고(한 번에 frame_skip 만큼), 정책 노드의 20 Hz 타이머와는 동기화하지 않는다.
실물처럼 두 루프가 따로 돈다. 판정(judge)은 이 브리지에서만 쓴다 (정책 노드는 실제 상태를 모른다).
"""

from __future__ import annotations

import array
import json
import math
import sys
import time
from typing import Optional

import mujoco
import numpy as np

from .env import PickPlaceEnv
from .scene import GRIPPER, ROBOT_JOINT_NAMES


def main(argv: Optional[list[str]] = None) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String

    class SimBridge(Node):
        def __init__(self) -> None:
            super().__init__("sim_bridge")
            self.declare_parameter("seed", 0)
            self.declare_parameter("randomize", False)
            self.declare_parameter("cube_source", "pose")          # pose | image
            self.declare_parameter("image_width", 640)
            self.declare_parameter("image_height", 480)
            self.declare_parameter("camera_period_s", 0.0)         # 0 = config perception.period_s
            self.declare_parameter("camera_appearance", "lab")     # lab (실물 색) | sim (시뮬레이션 색)
            seed = int(self.get_parameter("seed").value)
            self.cube_source = str(self.get_parameter("cube_source").value)
            if self.cube_source not in ("pose", "image"):
                raise SystemExit("cube_source는 pose 또는 image")
            self.env = PickPlaceEnv(observation_mode="student",
                                    randomize=bool(self.get_parameter("randomize").value))
            self.env.reset(seed=seed)
            s = self.env.scene
            self.targets = s.joint_positions()
            s.data.ctrl[s.actuator_ids] = self.targets
            self.done = False
            self.seed = seed
            self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)   # 기본 드라이버처럼 reliable
            self.cube_pub = self.create_publisher(PoseStamped, "/vision/cube/pose", 10)
            self.result_pub = self.create_publisher(String, "/sim/result", 10)
            self.create_subscription(JointState, "/joint_targets", self._on_targets, 10)
            self.started = False
            self._last_wall = 0.0
            self.renderer = None
            if self.cube_source == "image":
                from .sim_camera import TopCameraRenderer

                self.renderer = TopCameraRenderer(s, camera=self.env.detector.cfg.camera,
                                                  width=int(self.get_parameter("image_width").value),
                                                  height=int(self.get_parameter("image_height").value),
                                                  appearance=str(self.get_parameter("camera_appearance").value))
                period = float(self.get_parameter("camera_period_s").value)
                self.camera_period = period if period > 0 else self.env.detector.cfg.period_s
                self.image_pub = self.create_publisher(Image, "/top_cam", qos_profile_sensor_data)
                self.truth_pub = self.create_publisher(PoseStamped, "/sim/cube_truth", 10)
                self._next_frame_sim = 0.0               # 회차 중: sim 시각 기준
                self._next_frame_wall = 0.0              # 시작 전·종료 후: 벽시계 기준 (sim 시각이 멈춰 있음)
                self.frames = 0
            self.create_timer(self.env.control_dt, self._tick)
            if self.renderer is None:
                first = self.env.cube_estimate()
                self._publish_cube(first.xyz[:2], first.yaw, 0.0)
            self.get_logger().info(f"sim bridge seed={seed} cube_source={self.cube_source} "
                                   f"start_pose={np.round(self.env._start_pose, 3).tolist()}")

        def _ros_stamp(self, sim_time: float):
            """sim 시각 -> ROS 시각 (현재 sim 시각과의 차이만큼 과거)."""
            now = self.get_clock().now()
            delta = float(self.env.scene.data.time) - float(sim_time)
            return (now - Duration(seconds=max(delta, 0.0))).to_msg()

        def _publish_cube(self, xy, yaw: float, sim_time: float) -> None:
            msg = PoseStamped()
            msg.header.stamp = self._ros_stamp(sim_time)
            msg.header.frame_id = "base_link"
            msg.pose.position.x, msg.pose.position.y = float(xy[0]), float(xy[1])
            msg.pose.orientation.z = math.sin(0.5 * yaw)
            msg.pose.orientation.w = math.cos(0.5 * yaw)
            self.cube_pub.publish(msg)

        def _publish_frame(self) -> None:
            """Render the top camera now and publish it with the matching ground truth (same stamp)."""
            s = self.env.scene
            bgr = self.renderer.render_bgr()
            stamp = self.get_clock().now().to_msg()
            image = Image()
            image.header.stamp = stamp
            image.header.frame_id = "top_camera"
            image.height, image.width = int(bgr.shape[0]), int(bgr.shape[1])
            image.encoding = "bgr8"
            image.is_bigendian = 0
            image.step = int(bgr.shape[1] * 3)
            image.data = array.array("B", bgr.tobytes())   # bytes를 넣으면 rclpy가 원소마다 검사해 ~170 ms 걸린다
            self.image_pub.publish(image)
            truth = PoseStamped()
            truth.header.stamp = stamp
            truth.header.frame_id = "base_link"
            x, y, z = (float(v) for v in s.cube_position())
            truth.pose.position.x, truth.pose.position.y, truth.pose.position.z = x, y, z
            yaw = s.cube_yaw()
            truth.pose.orientation.z = math.sin(0.5 * yaw)
            truth.pose.orientation.w = math.cos(0.5 * yaw)
            self.truth_pub.publish(truth)
            self.frames += 1

        def _camera_idle(self) -> None:
            """Sim time is frozen (before the first command / after the end): frames on the wall clock."""
            wall = time.monotonic()
            if wall >= self._next_frame_wall:
                self._publish_frame()
                self._next_frame_wall = wall + self.camera_period

        def _publish_joints(self) -> None:
            s = self.env.scene
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = list(ROBOT_JOINT_NAMES)
            msg.position = [float(v) for v in s.joint_positions()]
            msg.effort = [float(v) for v in s.data.actuator_force[s.actuator_ids]]
            self.joint_pub.publish(msg)

        def _on_targets(self, msg: JointState) -> None:
            index = {name: i for i, name in enumerate(msg.name)}
            self.targets = np.asarray([msg.position[index[n]] for n in ROBOT_JOINT_NAMES], dtype=np.float64)
            self.started = True

        def _tick(self) -> None:
            env, s = self.env, self.env.scene
            wall = time.monotonic()
            if self._last_wall and wall - self._last_wall > 0.2:
                self.get_logger().warn(f"bridge tick paused {1000 * (wall - self._last_wall):.0f} ms")
            self._last_wall = wall
            if self.done or not self.started:                # 첫 명령 전에는 정지 상태로 센서만 발행
                self._publish_joints()
                if self.renderer is not None:
                    self._camera_idle()
                    self._next_frame_sim = float(s.data.time)
                elif not self.started:
                    estimate = env.cube_estimate()
                    self._publish_cube(estimate.xyz[:2], estimate.yaw, float(s.data.time))
                return
            s.data.ctrl[s.actuator_ids] = self.targets
            # 판정의 '완전 해제'는 그리퍼 닫기 명령이 아님을 요구한다. 관절 목표만 받으므로 목표가 열림 각도면 열기로 본다.
            env.controller.close_command = bool(self.targets[GRIPPER] < env.controller.cfg.gripper_open_rad - 1e-6)
            for _ in range(env._frame_skip):
                mujoco.mj_step(s.model, s.data)
            mujoco.mj_forward(s.model, s.data)
            env._contacts = s.contacts()
            result = env.judge.update(env._snapshot(env._contacts))
            if self.renderer is not None:
                if float(s.data.time) + 1e-9 >= self._next_frame_sim:
                    self._publish_frame()
                    self._next_frame_sim += self.camera_period
            else:
                detection = env.detector.detect(float(s.data.time))
                if detection is not None:
                    self._publish_cube(detection.xy, detection.yaw, detection.time)
            self._publish_joints()
            if result.success or result.failure or result.timeout:
                self.done = True
                report = {"seed": self.seed, "success": bool(result.success), "reason": str(result.reason),
                          "stage": int(result.stage), "sim_time": round(float(s.data.time), 2),
                          "cube_source": self.cube_source}
                if self.renderer is not None:
                    report["frames"] = int(self.frames)
                self.result_pub.publish(String(data=json.dumps(report)))
                self.get_logger().info(f"episode finished: {report}")

    from rclpy.executors import ExternalShutdownException
    from rclpy.signals import SignalHandlerOptions

    # Ctrl+C를 KeyboardInterrupt로 받아, ROS가 닫히기 전에 정지 목표를 보낼 수 있게 한다.
    import signal

    def _interrupt(signum, frame):
        raise KeyboardInterrupt

    # 백그라운드로 실행되면 SIGINT가 무시된 채 시작되므로 직접 설치한다. SIGTERM도 같은 정리 경로를 탄다.
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    rclpy.init(args=argv if argv is not None else sys.argv, signal_handler_options=SignalHandlerOptions.NO)
    node = SimBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.renderer is not None:
            node.renderer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
