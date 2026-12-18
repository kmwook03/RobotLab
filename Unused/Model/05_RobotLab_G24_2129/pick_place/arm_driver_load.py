"""so101_driver arm_driver + gripper servo load in /joint_states effort (정책의 파지 추정용).

so101_driver.arm_driver는 /joint_states에 position만 넣는다. 정책은 그리퍼 서보 부하로
큐브를 쥐었는지 추정하므로(ros_node gripper_load_source:=effort), 이 노드는 기본 드라이버를 그대로 이어받고
상태를 발행할 때 그리퍼 STS3215의 Present Load(주소 60)를 읽어 effort에 넣는다. 나머지 동작
(토크 시작 시 해제, /safety/torque_enable, 속도 제한, 목표 시간 초과 시 유지)은 기본 드라이버와 같다.

    source ~/RobotLab/field_setup.bash 01 &&
    python -m pick_place.arm_driver_load          # 기본 arm_driver 대신 실행 (같은 토픽, 같은 joints.yaml)

effort 단위: 서보 원시값 (최대 토크의 0.1%, -1000..1000, 부호 = 부하 방향). 그리퍼 외 관절은 0.
ros_node의 gripper_load_scale은 약 0.00335(3.35 N·m / 1000)에서 시작해 실측으로 정한다(실물_운용_가이드 4.6).
부하 읽기가 0.2 s 넘게 실패하면 effort를 비워 보낸다. 정책 노드는 이때 'no effort'로 멈춘다.
"""

from __future__ import annotations

import time

PRESENT_LOAD_ADDR = 60          # STS3215 Present Load (2 bytes, bit 10 = direction)
LOAD_STALE_S = 0.2


def decode_load(raw: int) -> int:
    """STS sign-magnitude load (bit 10 = direction) -> signed 0.1% units."""
    magnitude = int(raw) & 0x3FF
    return -magnitude if int(raw) & 0x400 else magnitude


def main(args=None) -> None:
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from sensor_msgs.msg import JointState
    from so101_driver.arm_driver import ArmDriver
    from so101_driver.hardware_interface import FeetechBus, load_joint_config

    class LoadArmDriver(ArmDriver):
        def __init__(self, bus) -> None:
            super().__init__(bus)
            self._gripper_id = bus.config.servo_id["gripper"]
            self._gripper_index = list(bus.config.joint_names).index("gripper")
            self._last_load = None
            self._last_load_time = -1.0e9
            self._last_load_warning = 0.0
            self.get_logger().info(f"publishing gripper (id {self._gripper_id}) Present Load as effort")

        def _read_gripper_load(self):
            controller = self._bus._controller
            raw, result, error = controller.packet_handler.read2ByteTxRx(self._gripper_id, PRESENT_LOAD_ADDR)
            if result != 0 or error != 0:
                raise RuntimeError(f"load read failed (result={result}, error={error})")
            return decode_load(raw)

        def _read_and_publish_state(self) -> None:
            try:
                self._measured = self._bus.read_positions()
            except Exception as exc:                           # noqa: BLE001
                self.get_logger().error(f"관절값 읽기 실패: {exc}")
                return
            now = time.monotonic()
            try:
                self._last_load = self._read_gripper_load()
                self._last_load_time = now
            except Exception as exc:                           # noqa: BLE001
                if now - self._last_load_warning >= 1.0:
                    self.get_logger().warning(f"그리퍼 부하 읽기 실패: {exc}")
                    self._last_load_warning = now
            message = JointState()
            message.header.stamp = self.get_clock().now().to_msg()
            message.name = list(self._config.joint_names)
            message.position = list(self._measured)
            if self._last_load is not None and now - self._last_load_time <= LOAD_STALE_S:
                effort = [0.0] * len(message.name)
                effort[self._gripper_index] = float(self._last_load)
                message.effort = effort
            self._state_publisher.publish(message)

    # 이하 기본 arm_driver.main과 같은 시작·종료 안전 절차 (시작 시 토크 해제, 종료 시 해제).
    rclpy.init(args=args)
    config = load_joint_config(get_package_share_directory("so101_driver") + "/config/joints.yaml")
    bus = FeetechBus(config)
    node = None
    try:
        bus.disable_torque()
        node = LoadArmDriver(bus)
        node.get_logger().warning("Servo torque disabled on startup")
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            bus.disable_torque()
            if node is not None:
                node.get_logger().warning("Servo torque disabled on shutdown")
        except Exception as exc:                               # noqa: BLE001
            if node is not None:
                node.get_logger().error(f"종료 중 토크 해제 실패: {exc}")
        if node is not None:
            node.destroy_node()
        bus.close()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
