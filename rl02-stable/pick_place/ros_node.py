"""ROS 2 node: run the Release policy on the real arm at 20 Hz.

    source ~/RobotLab/field_setup.bash 02 &&
    python -m pick_place.ros_node --ros-args --params-file robot_params.yaml -p policy:="$policy" -p dry_run:=true

터미널 D에서 실행한다. 별도 터미널 C의 점검과 시작·정지는 ONESHOT.md 7절을 따른다.

기본값은 dry_run:=true다. 이때는 관절 목표를 /policy_runner/joint_targets_preview로만 보내고 로봇은 움직이지 않는다.
센서 연결·관절 순서·좌표가 맞는지 확인한 뒤 -p dry_run:=false로 실제 /joint_targets에 보낸다.

입력
    /joint_states      sensor_msgs/JointState  관절각(rad). effort = 서보 부하 (그리퍼 파지 추정에 사용)
    /vision/cube/pose  geometry_msgs/PoseStamped  yolo/cube_vision 출력(YOLO Pose + 보정). base_link xy(m), z축 yaw,
                       header.stamp = 촬영 시각 (지연 계산에 씀)
    /vision/debug_image  sensor_msgs/Image  가림 대응 옵션에서 추론 완료 시각만 사용
    /policy_runner/enable  std_msgs/Bool  true = 회차 시작, false = 정지
출력
    /joint_targets     sensor_msgs/JointState (name + position) 또는 std_msgs/Float64MultiArray (target_message)
    /policy_runner/status  std_msgs/String  idle | running | returning | success | outside_goal | timeout | stopped: <이유>
    /policy_runner/action  std_msgs/Float32MultiArray  정책 행동 4개 (기록용)

안전
    - 회차 시작 조건: 관절·카메라 메시지가 신선함, 그리퍼 열림, 큐브 검출 있음.
    - 가림 대응 시 신선한 추론 영상이 있는 배치 단계에만 개방 시작부터 최대 5초의 재검출 시간을 둔다.
    - 관절 메시지가 max_joint_age_s보다 오래되거나, 파지하지 않은 채 camera_timeout_s 동안 검출이 없거나,
      처리 중 예외가 나면 그 자리 관절값을 목표로 한 번 보내고 멈춘다.
    - 드라이버는 /joint_targets 발행이 끊겨도 마지막 목표를 유지한다. 이 노드의 정지는 물리 비상정지가 아니다.
      비상정지는 장비 쪽에서 따로 준비한다.
"""

from __future__ import annotations

import math
import sys
import time
from typing import Optional

import numpy as np

from .perception import CubeDetection
from .runtime import PolicyRuntime
from .placement import ClearanceTimeout, LiftTimeout
from .recovery import RetryWindow, Withdrawal, empty_pick
from .scene import GRIPPER, ROBOT_JOINT_NAMES


def _stamp_seconds(stamp) -> float:
    return float(stamp.sec) + 1.0e-9 * float(stamp.nanosec)


def check_cube_timeout(now, last_pose, timeout, held, placement, last_frame=None):
    """Return True only while using a bounded release window with live inference."""
    if now - last_pose <= timeout:
        return False
    if last_frame is not None and not -.05 <= now - last_frame <= .5:
        raise RuntimeError(f"cube pose missing and inference frame stale ({now-last_frame:.2f}s)")
    if held:
        return False
    if (last_frame is not None and placement.stage in ("opening", "rise", "clear_view", "verify")
            and placement.release_time is not None
            and 0 <= now - placement.release_time < min(timeout, 5.)):
        return True
    raise RuntimeError(f"no cube detection for {timeout:.1f} s (stage={placement.stage})")


def joint_state_to_sim(msg, joint_names, signs, offsets, load_source: str, load_scale: float,
                       closing_sign: float) -> tuple[np.ndarray, float]:
    """실물 JointState -> MuJoCo 관절 순서·규약의 관절값 6개와 그리퍼 부하(N·m, 닫는 방향이 +).

    q_sim = sign × q_real + offset. 부하는 effort × sign(그리퍼) × load_scale에 시뮬레이션 gripper_load와 같은 부호를 맞춘다.
    ros_node(정책 실행)와 joint_check(점검)가 같은 변환을 쓴다.
    """
    index = {name: i for i, name in enumerate(msg.name)}
    missing = [n for n in joint_names if n not in index]
    if missing:
        raise RuntimeError(f"joint state is missing {missing} (has {list(msg.name)})")
    ids = [index[n] for n in joint_names]
    q_real = np.asarray([msg.position[i] for i in ids], dtype=np.float64)
    q = signs * q_real + offsets
    load = 0.0
    if load_source == "effort":
        if len(msg.effort) <= ids[GRIPPER]:
            raise RuntimeError("joint state has no effort for the gripper (gripper_load_source=effort)")
        effort = signs[GRIPPER] * float(msg.effort[ids[GRIPPER]]) * load_scale
        load = closing_sign * effort
    return q, load


def main(argv: Optional[list[str]] = None) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Bool, Float32MultiArray, Float64MultiArray, String

    class PolicyRunner(Node):
        def __init__(self) -> None:
            super().__init__("policy_runner")
            p = self.declare_parameter
            p("policy", "")
            p("config", "")
            p("rate_hz", 20.0)
            p("dry_run", True)
            p("pick_clearance", False)
            p("lift_progress_grace", False)
            p("pick_x_mm", 0.0)
            p("recover_empty", False)
            p("stable_profile", False)
            p("result_return", False)
            p("center_release", False)
            p("return_ready", False)
            p("return_neutral", False)
            p("return_after_miss", False)
            p("placement_guard", True)
            p("hold_lift_x", False)  # 02 실험 옵션. 파지 확인 후 lift에서만 X 유지
            p("joint_states_topic", "/joint_states")
            p("cube_pose_topic", "/vision/cube/pose")
            p("joint_targets_topic", "/joint_targets")
            p("target_message", "joint_state")            # joint_state | float64_array
            p("joint_names", list(ROBOT_JOINT_NAMES))      # 실물 JointState 이름, MuJoCo 관절 순서대로
            p("joint_signs", [1.0] * 6)                    # q_sim = sign * q_real + offset
            p("joint_offsets", [0.0] * 6)
            p("gripper_load_source", "effort")             # effort | none
            p("gripper_load_scale", 1.0)                   # effort 단위 -> N·m (시뮬레이션 기준 파지 시 0.7~3.35)
            p("camera_stamp", "header")                    # header (촬영 시각) | receipt (도착 시각 - assumed_latency_s)
            p("assumed_latency_s", 0.10)
            p("max_joint_age_s", 0.15)
            p("max_start_detection_age_s", 0.5)
            p("camera_timeout_s", 5.0)
            p("release_reacquire", False)
            p("sag_comp_gain", 0.0)                        # 처짐 보정 적분 비율 (0 = 끔, 시뮬레이션과 같음)
            p("sag_comp_max_rad", 0.0)                     # 처짐 보정 상한 (관절당 rad)
            g = lambda name: self.get_parameter(name).value      # noqa: E731

            policy = str(g("policy"))
            if not policy:
                raise SystemExit("policy 파라미터가 필요하다: --ros-args -p policy:=outputs/<run>/policy_best.zip")
            self.runtime = PolicyRuntime(policy, str(g("config")) or None,
                                         sag_comp_gain=float(g("sag_comp_gain")),
                                         sag_comp_max_rad=float(g("sag_comp_max_rad")),
                                         hold_lift_x=bool(g("hold_lift_x")),
                                         pick_clearance=bool(g("pick_clearance")),
                                         placement_guard=bool(g("placement_guard")))
            self.runtime.field.pick_x_mm = float(g("pick_x_mm"))
            if not -5. <= self.runtime.field.pick_x_mm <= 5.:
                raise ValueError("pick_x_mm must be in [-5,5]")
            self.return_neutral = bool(g("return_neutral"))
            self.return_ready = bool(g("return_ready")) or self.return_neutral
            self.runtime.finish_outside_goal = bool(g("return_after_miss"))
            if self.runtime.finish_outside_goal and not self.return_neutral:
                raise ValueError("return_after_miss requires return_neutral")
            self._return_result = None
            if self.return_ready and not self.runtime.placement_guard:
                raise ValueError("return_ready requires placement clearance")
            self._return_started = None
            self._ready = np.array(self.runtime.task["robot"]["ready_qpos"], dtype=float)
            self._ready[GRIPPER] = self.runtime.gripper_open
            scene = self.runtime.scene
            self._neutral = scene.model.qpos0[scene.qpos_addr].copy()
            self._neutral[GRIPPER] = self.runtime.gripper_open
            self._to_neutral = False
            cc = self.runtime.controller.cfg
            self.get_logger().info(f"처짐 보정: gain={cc.sag_comp_gain:.2f}, 상한 {math.degrees(cc.sag_comp_max_rad):.1f}°"
                                   + ("" if cc.sag_comp_gain > 0 else " (꺼짐)"))
            self.dry_run = bool(g("dry_run"))
            self.joint_names = [str(n) for n in g("joint_names")]
            self.signs = np.asarray(g("joint_signs"), dtype=np.float64)
            self.offsets = np.asarray(g("joint_offsets"), dtype=np.float64)
            if len(self.joint_names) != 6 or self.signs.shape != (6,) or self.offsets.shape != (6,):
                raise SystemExit("joint_names, joint_signs, joint_offsets는 각각 6개여야 한다")
            if np.any(self.signs == 0):
                raise SystemExit("joint_signs에 0이 있으면 안 된다")
            self.load_source = str(g("gripper_load_source"))
            self.load_scale = float(g("gripper_load_scale"))
            self.camera_stamp = str(g("camera_stamp"))
            self.assumed_latency = float(g("assumed_latency_s"))
            self.max_joint_age = float(g("max_joint_age_s"))
            self.max_start_detection_age = float(g("max_start_detection_age_s"))
            self.camera_timeout = float(g("camera_timeout_s"))
            self.target_message = str(g("target_message"))
            if self.target_message not in ("joint_state", "float64_array"):
                raise SystemExit("target_message는 joint_state 또는 float64_array")
            if self.load_source not in ("effort", "none"):
                raise SystemExit("gripper_load_source는 effort 또는 none")
            if self.load_source == "none":
                self.get_logger().warn("gripper_load_source=none: 파지 추정이 항상 거짓이 된다. 정책 성능이 크게 떨어진다.")

            self._joint_msg: Optional[JointState] = None
            self._joint_received = 0.0
            self._stop_samples = []
            self._pending_detection: Optional[CubeDetection] = None
            self._latest_detection: Optional[CubeDetection] = None
            self._last_detection_now = -math.inf
            self._last_frame = -math.inf if g("release_reacquire") else None
            self._reacquiring = False
            self._lift_progress_grace = bool(g("lift_progress_grace"))
            self.recover_empty = bool(g("recover_empty"))
            self.result_return = bool(g("result_return"))
            self.stable = bool(g("stable_profile"))
            if self.stable and not self.result_return:
                raise ValueError("stable_profile requires result_return")
            if self.result_return and not (self.recover_empty and self.runtime.finish_outside_goal):
                raise ValueError("result_return requires recover_empty and return_after_miss")
            self.runtime.center_release = bool(g("center_release"))
            if self.recover_empty and not (self.return_neutral and self.runtime.pick_clearance
                    and self.load_source == "effort" and self._last_frame is not None):
                raise ValueError("automatic retry requires neutral return, guarded pick, load and live frames")
            self._withdraw = self._search = None
            self._running = False
            self._overruns = 0
            self._steps = 0
            self._last_tick = 0.0

            topic = str(g("joint_targets_topic"))
            if self.dry_run:
                topic = "/policy_runner/joint_targets_preview"
            message_type = JointState if self.target_message == "joint_state" else Float64MultiArray
            self.target_pub = self.create_publisher(message_type, topic, 10)
            self.status_pub = self.create_publisher(String, "/policy_runner/status", 10)
            self.action_pub = self.create_publisher(Float32MultiArray, "/policy_runner/action", 10)
            self.create_subscription(JointState, str(g("joint_states_topic")), self._on_joints, qos_profile_sensor_data)
            if self._last_frame is not None:
                from rclpy.qos import QoSProfile, ReliabilityPolicy
                self.create_subscription(Image, "/vision/debug_image", self._on_frame,
                                         QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.create_subscription(PoseStamped, str(g("cube_pose_topic")), self._on_cube, 10)
            self.create_subscription(Bool, "/policy_runner/enable", self._on_enable, 10)
            self.period = 1.0 / float(g("rate_hz"))
            self.create_timer(self.period, self._tick)
            self._publish_status("idle")
            self.get_logger().info(f"policy={policy} dry_run={self.dry_run} targets -> {topic} "
                                   f"({self.target_message}) rate={1.0 / self.period:.0f} Hz")

        # ---------------------------------------------------------------- helpers
        def _now(self) -> float:
            return self.get_clock().now().nanoseconds * 1.0e-9

        def _publish_status(self, text: str) -> None:
            self.status_pub.publish(String(data=text))

        def _measured(self) -> tuple[np.ndarray, float]:
            """Latest joint state in MuJoCo order/convention, and the gripper load (N·m, closing positive)."""
            msg = self._joint_msg
            if msg is None:
                raise RuntimeError("no joint state received")
            if self.stable:
                now = self._now()
                if not all(-.05 <= now - t <= self.max_joint_age for t in
                           (self._joint_received, _stamp_seconds(msg.header.stamp))):
                    raise RuntimeError("stale joint feedback")
            return joint_state_to_sim(msg, self.joint_names, self.signs, self.offsets, self.load_source,
                                      self.load_scale, self.runtime.controller._closing_sign)

        def _publish_targets(self, q_sim: np.ndarray) -> None:
            q_real = (np.asarray(q_sim, dtype=np.float64) - self.offsets) / self.signs
            if q_real.shape != (6,) or not np.isfinite(q_real).all():
                raise RuntimeError("invalid joint target")
            if self.target_message == "joint_state":
                msg = JointState()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.name = list(self.joint_names)
                msg.position = [float(v) for v in q_real]
            else:
                msg = Float64MultiArray(data=[float(v) for v in q_real])
            self.target_pub.publish(msg)

        def _stop(self, reason: str) -> None:
            if self._running:
                try:
                    q, load = self._measured()
                    if not np.isfinite(load):
                        raise RuntimeError("invalid load")
                    self._publish_targets(q)             # 그 자리에서 멈춤
                    self._stop_time = now = self._now()
                    self._stop_samples = [now + .10, now + .35, now + .75]
                    self.get_logger().warn(
                        f"stop hold: previous_grip_cmd={self.runtime.controller.gripper_ctrl:.3f} "
                        f"measured_grip={q[GRIPPER]:.3f} hold_grip={q[GRIPPER]:.3f} load={load:.2f}")
                except Exception as error:                # noqa: BLE001
                    self.get_logger().error(f"could not publish hold target: {error}")
            self._running = False
            self._return_started = None
            self._withdraw = self._search = None
            self._publish_status(f"stopped: {reason}")
            self.get_logger().warn(f"stopped: {reason}")

        # ---------------------------------------------------------------- callbacks
        def _on_joints(self, msg: JointState) -> None:
            now = self._now()
            gap = now - self._joint_received
            if self._running and gap > 0.2:
                self.get_logger().warn(f"joint states arrived {1000 * gap:.0f} ms apart")
            self._joint_msg = msg
            self._joint_received = now
            if self._stop_samples and not self._running and now >= self._stop_samples[0]:
                self._stop_samples.pop(0)
                try:
                    q, load = self._measured()
                except (RuntimeError, IndexError, ValueError) as error:
                    self.get_logger().warn(f"post-stop feedback unavailable: {error}")
                else:
                    self.get_logger().info(
                        f"post-stop dt={now - self._stop_time:.2f}s grip_q={q[GRIPPER]:.3f} load={load:.2f}")

        def _on_frame(self, msg: Image) -> None:
            # Only successful processing publishes this image. Do not update cube age.
            now = self._now()
            stamp = _stamp_seconds(msg.header.stamp) if self.camera_stamp == "header" else now
            if msg.width and msg.height and msg.data and self._last_frame < stamp <= now + .05:
                self._last_frame = stamp

        def _on_cube(self, msg: PoseStamped) -> None:
            now = self._now()
            if self.camera_stamp == "header":
                taken = _stamp_seconds(msg.header.stamp)
            else:
                taken = now - self.assumed_latency
            if msg.header.frame_id != "base_link":
                self.get_logger().warning(f"Ignoring cube pose in frame {msg.header.frame_id!r}; expected base_link")
                return
            if not np.isfinite([taken, msg.pose.position.x, msg.pose.position.y, msg.pose.orientation.z,
                                msg.pose.orientation.w]).all() or taken > now + 0.05 or now - taken > self.camera_timeout:
                self.get_logger().warning("Ignoring non-finite or stale cube pose; check the camera clock")
                return
            if self._latest_detection is not None and taken <= self._latest_detection.time:
                return
            q = msg.pose.orientation
            yaw = 2.0 * math.atan2(q.z, q.w)
            detection = CubeDetection(time=taken, xy=np.array([msg.pose.position.x, msg.pose.position.y]), yaw=yaw)
            self._pending_detection = detection
            self._latest_detection = detection
            self._last_detection_now = now

        def _on_enable(self, msg: Bool) -> None:
            if not msg.data:
                self._stop("operator")
                return
            if self._running:
                self.get_logger().info("already running")
                return
            now = self._now()
            try:
                if now - self._joint_received > self.max_joint_age:
                    raise RuntimeError("joint state is stale")
                if self.stable:
                    self._check_recovery_feedback(now, *self._measured())
                detection = self._latest_detection
                self._withdraw = self._search = None
                self._retried = False
                self._trial_start = now
                if self.recover_empty and (detection is None or now - detection.time > self.max_start_detection_age):
                    q, load = self._measured()
                    self._check_recovery_feedback(now, q, load)
                    if (self.runtime.check_ready(q) or abs(load) > .60
                            or q[GRIPPER] < self.runtime.gripper_open - .05
                            or np.max(np.abs(q - self._ready)) > math.radians(5)):
                        raise RuntimeError("cube missing: start only from open Ready")
                    self._running = True
                    self._last_tick = 0.
                    self._steps = self._overruns = 0
                    self._begin_return("not_visible", time.monotonic())
                    return
                if detection is None:
                    raise RuntimeError("no cube detection yet")
                age = now - detection.time
                if age < -0.05 or age > self.max_start_detection_age:
                    raise RuntimeError(f"cube detection age {age:.3f} s (카메라와 이 PC의 시계가 맞는지, "
                                       f"또는 camera_stamp:=receipt 사용을 확인)")
                q, _ = self._measured()
                self.runtime.reset(now, q, detection)
                self.runtime.pick.progress_grace = self._lift_progress_grace
                self.runtime.pick.allow_slow_lift = self.result_return
                self.runtime.pick.stable_lift = self.stable
            except Exception as error:                    # noqa: BLE001
                self._publish_status(f"stopped: cannot start: {error}")
                self.get_logger().error(f"cannot start: {error}")
                return
            self._pending_detection = None
            self._reacquiring = False
            self._stop_samples.clear()
            self._running, self._steps, self._overruns = True, 0, 0
            self._publish_status("running")
            self._previous_phase = None
            self._previous_reason = None
            self._previous_pick = None
            self._last_tick = 0.0
            self.get_logger().info(f"trial started stable_profile={self.stable} result_return={self.result_return} recover_empty={self.recover_empty} center_release={self.runtime.center_release} return_after_miss={self.runtime.finish_outside_goal} lift_progress_grace={self._lift_progress_grace} release_reacquire={self._last_frame is not None} pick_clearance={self.runtime.pick_clearance} pick_x_mm={self.runtime.field.pick_x_mm} return_ready={self.return_ready} return_neutral={self.return_neutral} placement_guard={self.runtime.placement_guard} hold_lift_x={self.runtime.hold_lift_x}")

        def _begin_return(self, result, started):
            self._return_result = result
            self._return_started = started
            self._to_neutral = False
            self._publish_status("returning")
            self.get_logger().info(f"result={result}, returning to Ready")

        def _check_recovery_feedback(self, now, q, load):
            if not np.isfinite(load) or not np.all(np.isfinite(q)):
                raise RuntimeError("recovery: invalid feedback")
            if not -.05 <= now - _stamp_seconds(self._joint_msg.header.stamp) <= self.max_joint_age:
                raise RuntimeError("recovery: stale joint stamp")
            if not -.05 <= now - self._last_frame <= .5:
                raise RuntimeError("recovery: inference stream stale")

        def _release_exit(self, reason, now, started, q, load):
            """A missed verification deadline is recoverable only after a measured release."""
            rt = self.runtime
            self._check_recovery_feedback(now, q, load)
            if (rt.placement.stage not in ("rise", "clear_view", "verify")
                    or rt.controller.close_command or rt.controller.grasp_estimate()
                    or q[GRIPPER] < rt.gripper_open - .05 or abs(load) > .60
                    or rt.controller.grasp_point()[2] < .035):
                raise RuntimeError(f"{reason}: no confirmed open gripper and clearance")
            self._publish_targets(q)
            self._begin_return(reason, started)

        def _recover(self, now, started, q, load):
            rt = self.runtime
            age = now - self._last_detection_now
            free = (q[GRIPPER] >= rt.gripper_open - .05 and abs(load) <= .60
                    and not rt.controller.close_command and not rt.controller.grasp_estimate())
            if self._withdraw is None:
                if rt.placement.stage == "verify" and free and age >= 2.:
                    self._check_recovery_feedback(now, q, load)
                    self._begin_return("unverified", started)
                    return True
                if (free and rt.placement.stage is None and rt.pick.stage is None
                        and now - self._trial_start >= rt.cfg.time_limit_s):
                    reason = "timeout"
                elif empty_pick(rt, q, load):
                    reason = "empty_pick"
                elif free and age >= 1. and rt.placement.stage is None and rt.pick.stage is None:
                    reason = "not_visible"
                else:
                    return False
                self._withdraw = Withdrawal(now, reason)
                self.get_logger().warn(f"{reason}: checking empty gripper before withdrawal")
            self._check_recovery_feedback(now, q, load)
            target = self._withdraw.step(rt, now, q, load, _stamp_seconds(self._joint_msg.header.stamp))
            self._publish_targets(target)
            self._publish_status("returning")
            if self._withdraw.motion.stage == "verify":
                self._begin_return(self._withdraw.reason, started)
                self._withdraw = None
            return True

        def _try_again(self, q, load):
            now = self._now()
            self._check_recovery_feedback(now, q, load)
            if abs(load) > .60:
                raise RuntimeError("retry: gripper load not settled")
            if self._search is None:
                self._search = RetryWindow(now, self.runtime.task["cube"]["spawn"])
                self.get_logger().info("Ready: waiting for 3 fresh cube poses, one retry allowed")
            if now - self._search.started >= 2.5 or now - self._trial_start >= self.runtime.cfg.time_limit_s - 12.:
                self._search = None
                return False
            self._publish_status("returning")
            if self._search.observe(now, self._latest_detection):
                self.runtime.reset(now, q, self._latest_detection)
                self.runtime._start_time = self._trial_start  # original task deadline
                self.runtime.pick.progress_grace = self._lift_progress_grace
                self.runtime.pick.allow_slow_lift = self.result_return
                self.runtime.pick.stable_lift = self.stable
                self._search = self._return_started = self._pending_detection = None
                self._previous_phase = self._previous_pick = self._previous_reason = None
                self._retried = True
                self._reacquiring = False
                self._publish_status("running")
                self.get_logger().info("retry 1/1: fresh cube pose confirmed")
            return True

        def _return_tick(self, started):
            # Same ready target and driver speed limits as ready_pose.py.
            q, load = self._measured()
            if not -.05 <= self._now() - _stamp_seconds(self._joint_msg.header.stamp) <= self.max_joint_age:
                raise RuntimeError("return cancelled: stale joint timestamp")
            if not np.isfinite(load) or not np.all(np.isfinite(q)) or q[GRIPPER] < self.runtime.gripper_open - .05:
                raise RuntimeError("return cancelled: invalid joints or gripper no longer open")
            if self.stable and abs(load) > .60:
                raise RuntimeError("return cancelled: gripper load not settled")
            self.runtime._set_joints(q)
            if self.runtime.controller.grasp_point()[2] < .035:
                raise RuntimeError("return cancelled: insufficient clearance")
            target = self._neutral if self._to_neutral else self._ready
            label = "Neutral" if self._to_neutral else "Ready"
            worst = np.max(np.abs(q - target))
            elapsed = started - self._return_started
            if elapsed > 8. and worst > math.radians(5):
                raise RuntimeError(f"return to {label} timed out")
            self._publish_targets(target)
            if worst <= math.radians(2) or elapsed > 8.:
                if (self.recover_empty and not self._to_neutral and not self._retried
                        and self._return_result in ("not_visible", "empty_pick")
                        and self._try_again(q, load)):
                    return
                raise_arm = self.return_neutral and (not self.result_return or self._return_result == "success")
                if raise_arm and not self._to_neutral:
                    # Pass the known clear waypoint before raising the forearm.
                    self._to_neutral = True
                    self._return_started = started
                    self._publish_status("returning")
                    self.get_logger().info("Ready waypoint reached, returning to Neutral")
                    return
                self._running = False
                self._return_started = None
                self._publish_status(self._return_result)
                self.get_logger().info(f"placement {self._return_result}, {label} reached (error {math.degrees(worst):.1f} deg)")
            else:
                self._publish_status("returning")

        def _tick(self) -> None:
            if not self._running:
                return
            started = time.monotonic()
            if self._last_tick and started - self._last_tick > 3 * self.period:
                self.get_logger().warn(f"control loop paused {1000 * (started - self._last_tick):.0f} ms")
            self._last_tick = started
            now = self._now()
            try:
                if now - self._joint_received > self.max_joint_age:
                    # 받은 시각과 발행 시각(header.stamp)을 함께 남긴다: 둘 다 오래됐으면 드라이버가 멈춘 것,
                    # header만 최근이면 전달(DDS)이나 이 노드의 처리가 늦은 것이다.
                    stamp_age = now - _stamp_seconds(self._joint_msg.header.stamp)
                    raise RuntimeError(f"joint state is stale (received {now - self._joint_received:.3f} s ago, "
                                       f"header.stamp {stamp_age:.3f} s old)")
                if self._return_started is not None:
                    self._return_tick(started)
                    return
                q, load = self._measured()
                if self.stable:
                    self._check_recovery_feedback(now, q, load)
                if self.recover_empty and self._recover(now, started, q, load):
                    return
                waiting = check_cube_timeout(
                    now, self._last_detection_now, self.camera_timeout,
                    self.runtime.controller.grasp_estimate(), self.runtime.placement, self._last_frame)
                if waiting != self._reacquiring:
                    self.get_logger().info("release: live frames, waiting for cube pose"
                                           if waiting else "release: cube pose reacquired")
                    self._reacquiring = waiting
                detection, self._pending_detection = self._pending_detection, None
                try:
                    out = self.runtime.step(now, q, load, detection)
                    if self.stable and out.status == "timeout":
                        self._release_exit("timeout", now, started, q, load)
                        return
                except ClearanceTimeout as error:
                    if not self.stable:
                        raise
                    self.get_logger().warn(str(error))
                    self._release_exit("clearance_timeout", now, started, q, load)
                    return
                except LiftTimeout as error:
                    if not self.result_return or now - self._trial_start >= self.runtime.cfg.time_limit_s:
                        raise
                    self._check_recovery_feedback(now, q, load)
                    self._withdraw = Withdrawal(now, "lift_timeout")
                    self.get_logger().warn(f"{error}; checking for local set-down")
                    self._recover(now, started, q, load)
                    return
                self._publish_targets(out.joint_targets)
            except Exception as error:                    # noqa: BLE001
                self._stop(str(error))
                return
            self.action_pub.publish(Float32MultiArray(data=[float(v) for v in out.action]))
            self._steps += 1
            if self.return_ready and out.status in ("success", "outside_goal"):
                self._begin_return(out.status, started)
                return
            if (self.recover_empty and out.status == "timeout" and self.runtime.placement.stage == "verify"
                    and self.runtime.placement.reason in ("inside", "outside_goal")):
                self._begin_return("timeout", started)
                return
            if out.status != "running":
                self._running = False
                self._publish_status(out.status)
                self.get_logger().info(f"trial finished: {out.status} after {self._steps} steps "
                                       f"({self._overruns} overruns) placement={self.runtime.placement.reason}; holding the last target")
                return
            if self._steps % 20 == 0:
                self._publish_status("running")
            phase = self.runtime.phase
            reason = self.runtime.placement.reason
            pick = self.runtime.pick.stage
            if (pick != self._previous_pick or phase != self._previous_phase or reason != self._previous_reason or self._steps % 20 == 0
                    or np.any(self.runtime.center_shift) or pick == "vertical" or self.runtime.pick.realigning or (phase in ("rise", "clear_view") and self._steps % 4 == 0)
                    or (phase == "lift" and self._steps % 4 == 0)):
                self._previous_phase = phase
                self._previous_reason = reason
                self._previous_pick = pick
                point = self.runtime.controller.grasp_point()
                dx_mm = 1000.0 * out.action[0] * self.runtime.controller.cfg.action_scale_m[0]
                e = out.cube
                self.get_logger().info(
                    f"t={now - self.runtime._start_time:5.1f}s cube=({e.xyz[0]:.3f},{e.xyz[1]:.3f}) "
                    f"age={e.age:.2f}s held={out.grasp_estimate} load={load:.2f} ik_rejected={out.ik_rejected} "
                    f"grip_cmd={self.runtime.controller.gripper_ctrl:.3f} grip_q={q[GRIPPER]:.3f} "
                    f"phase={phase} pick={pick} hand_xz_mm=({point[0]*1000:.1f},{point[2]*1000:.1f}) "
                    f"hand_y_mm={point[1]*1000:.1f} applied_dy_mm={1000*out.action[1]*self.runtime.controller.cfg.action_scale_m[1]:.2f} "
                    f"center_mm={np.round(self.runtime.center_shift*1000,2).tolist()} "
                    f"dz_mm={1000*out.action[2]*self.runtime.controller.cfg.action_scale_m[2]:.2f} "
                    f"raw_dx_mm={self.runtime.raw_dx_m*1000:.2f} applied_dx_mm={dx_mm:.2f} "
                    f"x_hold={self.runtime.lift_x_m is not None} placement={reason} "
                    f"stable_s={self.runtime._success.elapsed:.2f} outside_s={self.runtime._outside.elapsed:.2f} "
                    f"{self.runtime.pick.lift_log}")
            elapsed = time.monotonic() - started
            if elapsed > 0.8 * self.period:
                self._overruns += 1
                self.get_logger().warn(f"control step took {1000 * elapsed:.0f} ms (period {1000 * self.period:.0f})")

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
    node = PolicyRunner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node._stop("shutdown")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
