"""ROS 2 점검 노드 (구독만 한다. 아무것도 발행하지 않으므로 로봇을 움직이지 않는다).

실물 /joint_states를 정책 모델의 관절 순서·규약으로 바꿔, 정책이 보게 될 grasp point·jaw 방향·그리퍼 부하와
준비 자세(config/config.yaml robot.ready_qpos)와의 차이를 0.5초마다 출력한다. 관절 이름·부호·영점과 그리퍼 부하 배율을
맞출 때 쓴다 (실물_운용_가이드.md 4절). ros_node.py와 같은 파라미터 이름과 같은 변환(joint_state_to_sim)을 쓴다.

    python -m pick_place.joint_check --ros-args -p joint_names:="[...]" -p joint_signs:="[...]" \
        -p joint_offsets:="[...]" -p gripper_load_scale:=1.0
"""

from __future__ import annotations

import sys
from typing import Optional

import mujoco
import numpy as np

from .controller import ArmController, ControlConfig
from .env import load_config
from .ros_node import joint_state_to_sim
from .scene import GRIPPER, ROBOT_JOINT_NAMES, Scene, project_directory

PARKED_CUBE_XY = np.array([1.0, 1.0])      # 기구학 계산용 장면의 큐브는 로봇에서 멀리 치워 둔다


def main(argv: Optional[list[str]] = None) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    class JointCheck(Node):
        def __init__(self) -> None:
            super().__init__("joint_check")
            p = self.declare_parameter
            p("config", "")
            p("joint_states_topic", "/joint_states")
            p("joint_names", list(ROBOT_JOINT_NAMES))
            p("joint_signs", [1.0] * 6)
            p("joint_offsets", [0.0] * 6)
            p("gripper_load_source", "effort")
            p("gripper_load_scale", 1.0)
            p("print_period_s", 0.5)
            g = lambda name: self.get_parameter(name).value      # noqa: E731

            task = load_config(str(g("config")) or None)["task"]
            self.scene = Scene(project_directory() / "models" / task["model_file"], surface_z=task["surface_z_m"])
            self.scene.place_cube(PARKED_CUBE_XY, 0.0)
            self.controller = ArmController(self.scene, ControlConfig.from_config(task))
            self.ready = np.asarray(task["robot"]["ready_qpos"], dtype=np.float64)
            self.ready[GRIPPER] = float(task["gripper"]["open_rad"])
            self.surface_z = float(task["surface_z_m"])
            self.grasp_detect = float(task["gripper"]["grasp_detect_force"])

            self.joint_names = [str(n) for n in g("joint_names")]
            self.signs = np.asarray(g("joint_signs"), dtype=np.float64)
            self.offsets = np.asarray(g("joint_offsets"), dtype=np.float64)
            if len(self.joint_names) != 6 or self.signs.shape != (6,) or self.offsets.shape != (6,):
                raise SystemExit("joint_names, joint_signs, joint_offsets는 각각 6개여야 한다")
            if np.any(self.signs == 0):
                raise SystemExit("joint_signs에 0이 있으면 안 된다")
            self.load_source = str(g("gripper_load_source"))
            self.load_scale = float(g("gripper_load_scale"))
            self._msg: Optional[JointState] = None
            self.create_subscription(JointState, str(g("joint_states_topic")), self._on_joints, qos_profile_sensor_data)
            self.create_timer(float(g("print_period_s")), self._report)
            ready_point, _ = self._grasp_point(self.ready)
            self.get_logger().info(
                "joint_check: 구독만 한다 (발행 없음). 준비 자세의 grasp point는 "
                f"x={ready_point[0] * 1000:.0f} y={ready_point[1] * 1000:.0f} mm, "
                f"작업면 위 {(ready_point[2] - self.surface_z) * 1000:.0f} mm")

        def _grasp_point(self, q: np.ndarray) -> tuple[np.ndarray, float]:
            s = self.scene
            s.data.qpos[s.qpos_addr] = q
            mujoco.mj_kinematics(s.model, s.data)
            return self.controller.grasp_point().copy(), float(self.controller.jaw_heading())

        def _on_joints(self, msg: JointState) -> None:
            self._msg = msg

        def _report(self) -> None:
            if self._msg is None:
                self.get_logger().warn("아직 /joint_states를 받지 못했다")
                return
            try:
                q, load = joint_state_to_sim(self._msg, self.joint_names, self.signs, self.offsets,
                                             self.load_source, self.load_scale, self.controller._closing_sign)
            except RuntimeError as error:
                self.get_logger().error(str(error))
                return
            point, heading = self._grasp_point(q)
            low, high = self.scene.joint_range[:, 0], self.scene.joint_range[:, 1]
            outside = [ROBOT_JOINT_NAMES[i] for i in range(6) if not low[i] - 1e-3 <= q[i] <= high[i] + 1e-3]
            deviation = q - self.ready
            worst = int(np.argmax(np.abs(deviation[:5])))
            self.get_logger().info(
                "q_sim=[" + ", ".join(f"{v:+.3f}" for v in q) + "] rad | "
                f"grasp point x={point[0] * 1000:.0f} y={point[1] * 1000:.0f} mm, "
                f"작업면 위 {(point[2] - self.surface_z) * 1000:.0f} mm, jaw {np.degrees(heading):+.0f}° | "
                f"gripper load {load:+.2f} N·m (파지 기준 {self.grasp_detect:.1f}) | "
                f"준비 자세와 최대 차이 {ROBOT_JOINT_NAMES[worst]} {deviation[worst]:+.3f} rad, "
                f"그리퍼 {deviation[GRIPPER]:+.3f} rad"
                + (f" | 모델 관절 범위 밖: {outside}" if outside else ""))

    rclpy.init(args=argv if argv is not None else sys.argv)
    node = JointCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
