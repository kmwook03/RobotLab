"""관절 영점 맞추기: 고정 jaw 끝을 작업판 칸 꼭짓점에 대고 Enter만 누른다 (각도·길이를 사람이 재지 않음).

    python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml
    python -m pick_place.zero_calibrate --ros-args --params-file robot_params.yaml -p verify:=true   # 확인만 (약 2분)

확인 모드 (verify:=true)
    저장된 영점이 아직 맞는지만 본다. 꼭짓점 3곳을 터치하면 jaw 끝과 꼭짓점의 거리가 모두 3 mm 이하일 때 통과.
    결과 줄: "ZERO_VERIFY PASS max=… mm" 또는 "ZERO_VERIFY FAIL …" (불합격이면 보정 모드로 다시 맞춘다). 저장하지 않는다.

원리
    작업판은 한 칸 60 mm 체커보드이고 빨간 점(칸 꼭짓점)이 base_link (270, 0) mm다 (models/physicai_arm.xml).
    토크를 끈 팔을 손으로 움직여 고정 jaw 끝을 아무 꼭짓점(네 칸이 만나는 점)에 대고 Enter를 누르면,
    그때의 관절값과 "jaw 끝 = 그 꼭짓점, 작업면 높이"가 대응점 하나가 된다. 어느 꼭짓점인지는 현재 영점으로 계산한
    jaw 끝에서 가장 가까운 꼭짓점으로 정한다 (영점 오차가 반 칸 30 mm보다 작으면 맞다. 터미널에 칸으로 표시).
    6–8곳을 모으면 shoulder_pan, shoulder_lift, elbow_flex, wrist_flex의 영점을 최소제곱으로 푼다.
    wrist_roll은 jaw 끝 위치에 거의 영향이 없어서 따로 맞춘다: 위에서 볼 때 jaw 면을 칸 선과 나란히 두고 R.
    부호(joint_signs)를 먼저 맞춘다 (실물_운용_가이드 4.4). lift·elbow·wrist_flex 부호가 틀리면 RMS가 크게 나온다.
    shoulder_pan 부호가 틀리면 좌우가 뒤집힌 해도 똑같이 맞으므로 RMS로는 모른다: 터치마다 표시되는 꼭짓점의
    왼쪽·오른쪽이 실제와 같은지 본다.

    작업판 기준으로 맞추므로 공식 판정에 쓰는 목표 표시(작업판 위)와 로봇 좌표가 서로 맞는다.
    작업판 높이·링크 길이의 작은 차이도 영점에 함께 흡수된다 (정책에 중요한 것은 jaw와 작업판의 관계).

키 (터미널에서 입력 후 Enter)
    (빈 줄)  지금 자세를 터치로 기록       u  마지막 터치 지우기
    r        jaw 면이 칸 선과 나란함 (wrist_roll 영점)
    g        그리퍼 영점: 25 mm 큐브를 jaw 사이에 끼워 양쪽이 막 닿게 닫은 상태. 계산해 바로 저장한다
             (닫기 목표 closed_rad가 접촉보다 GRIPPER_SQUEEZE_RAD 더 닫히게. 시뮬레이션은 −0.097 rad에서 닿는다)
    s        영점 계산 후 robot_params.yaml에 저장 (원본은 .bak으로 남김)
    q        끝내기

이 노드는 구독만 한다. 로봇을 움직이지 않는다. 드라이버(arm_driver_load)는 시작할 때 토크를 끄므로 손으로 움직일 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
import threading
from typing import Optional

import mujoco
import numpy as np

from .controller import ArmController, ControlConfig, wrap_quarter
from .env import load_config
from .scene import GRIPPER, ROBOT_JOINT_NAMES, WRIST_ROLL, Scene, project_directory

SOLVED_JOINTS = (0, 1, 2, 3)          # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex
SQUARE_M = 0.060                      # 작업판 한 칸 (600 mm / 10칸)
RED_DOT_XY = (0.270, 0.0)             # 빨간 점 = printed_goal_reference (physicai_arm.xml)
PARKED_CUBE_XY = np.array([1.0, 1.0])
TIP_FACE_DEPTH_M = 0.001              # jaw 끝면: 가장 앞 꼭짓점에서 이 깊이 안의 mesh 꼭짓점 평균
PRIOR_RAD = 0.10                      # 영점 해의 약한 사전값 (현재 영점에서 이 정도 표준편차), 터치가 적을 때 안정화
MIN_TOUCHES = 4
GOOD_RMS_M = 0.002
VERIFY_TOUCHES = 3
GRIPPER_SQUEEZE_RAD = 0.05            # 닫기 목표가 큐브 접촉보다 더 닫히는 양 (2026-12-09 실물: 과부하 없이 쥠 부하 약 1.9 N·m)
MAX_GRIPPER_OFFSET_RAD = 0.6          # 이보다 크면 큐브를 끼우지 않았거나 부호가 틀린 것
VERIFY_MAX_M = 0.003


def describe_corner(forward: int, left: int) -> str:
    parts = [f"앞으로 {forward}칸" if forward > 0 else f"뒤로 {-forward}칸" if forward < 0 else "",
             f"왼쪽 {left}칸" if left > 0 else f"오른쪽 {-left}칸" if left < 0 else ""]
    parts = [p for p in parts if p]
    return "빨간 점" + (" " + ", ".join(parts) if parts else "")


@dataclass
class Touch:
    q_real: np.ndarray                # 드라이버 관절값 6개 (모델 관절 순서로 정렬, 부호·영점 적용 전)
    corner: Optional[tuple[int, int]] = None


@dataclass
class Solution:
    offsets: np.ndarray               # 6개 (풀지 않은 관절은 입력값 그대로)
    residuals_m: np.ndarray           # 터치별 jaw 끝과 꼭짓점 거리 (3D)
    rms_m: float
    std_deg: np.ndarray               # 푼 관절 영점의 표준편차 추정 (deg)
    corners: list


class ZeroCalibrator:
    """기구학 계산기 (MuJoCo 모델) + 터치 → 영점 최소제곱 (ROS 없음, 테스트 가능)."""

    def __init__(self, config_path: Optional[str] = None, square_m: float = SQUARE_M,
                 red_dot_xy: tuple = RED_DOT_XY) -> None:
        task = load_config(config_path)["task"]
        self.scene = Scene(project_directory() / "models" / task["model_file"], surface_z=task["surface_z_m"])
        self.scene.place_cube(PARKED_CUBE_XY, 0.0)
        self.controller = ArmController(self.scene, ControlConfig.from_config(task))
        self.surface_z = float(task["surface_z_m"])
        self.gripper_closed = float(task["gripper"]["closed_rad"])
        self.square = float(square_m)
        self.red_dot = np.asarray(red_dot_xy, dtype=np.float64)
        self.tip_local = self._fixed_jaw_tip_local()

    # ------------------------------------------------------------- geometry
    def _fixed_jaw_tip_local(self) -> np.ndarray:
        """고정 jaw 끝면 중심 (gripperframe site 좌표계). jaw collision mesh에서 손끝 방향으로 가장 앞인 면."""
        m, d, s = self.scene.model, self.scene.data, self.scene
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        site_rot = d.site_xmat[s.eef_site].reshape(3, 3)
        site_pos = d.site_xpos[s.eef_site]
        points = []
        for g in range(m.ngeom):
            if not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("fixed_jaw_collision"):
                continue
            mesh = m.geom_dataid[g]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            world = m.mesh_vert[start:start + count].astype(np.float64) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            points.append((world - site_pos) @ site_rot)
        if not points:
            raise RuntimeError("fixed_jaw_collision geom을 모델에서 찾지 못했다")
        local = np.vstack(points)
        along = local @ self.controller._approach_local
        return local[along >= along.max() - TIP_FACE_DEPTH_M].mean(axis=0)

    def set_joints(self, q_sim: np.ndarray) -> None:
        s = self.scene
        s.data.qpos[s.qpos_addr] = q_sim
        mujoco.mj_kinematics(s.model, s.data)

    def tip(self, q_sim: np.ndarray) -> np.ndarray:
        """고정 jaw 끝 (base_link, m)."""
        self.set_joints(q_sim)
        s = self.scene
        world = s.data.site_xpos[s.eef_site] + s.data.site_xmat[s.eef_site].reshape(3, 3) @ self.tip_local
        return s.to_base(world)

    def jaw_heading(self, q_sim: np.ndarray) -> float:
        self.set_joints(q_sim)
        return self.controller.jaw_heading()

    def nearest_corner(self, xy: np.ndarray) -> tuple[int, int]:
        f, l = np.rint((np.asarray(xy)[:2] - self.red_dot) / self.square).astype(int)
        return int(f), int(l)

    def corner_point(self, corner: tuple[int, int]) -> np.ndarray:
        xy = self.red_dot + self.square * np.asarray(corner, dtype=np.float64)
        return np.array([xy[0], xy[1], self.surface_z])

    # ------------------------------------------------------------- solve
    def solve(self, touches: list[Touch], signs: np.ndarray, offsets: np.ndarray, iterations: int = 30) -> Solution:
        """영점 4개를 Gauss-Newton으로 푼다. 꼭짓점 배정은 매 반복 현재 해에서 다시 정한다 (고정 배정은 유지)."""
        if len(touches) < MIN_TOUCHES:
            raise ValueError(f"터치가 {MIN_TOUCHES}개 이상 필요하다 (지금 {len(touches)}개)")
        signs = np.asarray(signs, dtype=np.float64)
        start = np.asarray(offsets, dtype=np.float64).copy()
        current = start.copy()
        idx = list(SOLVED_JOINTS)
        prior_w = 1.0e-3 / PRIOR_RAD                      # 1 mm 잔차 ≈ PRIOR_RAD 영점 차이
        for _ in range(iterations):
            corners = [t.corner or self.nearest_corner(self.tip(signs * t.q_real + current)) for t in touches]
            residual, jacobian = self._residual_jacobian(touches, corners, signs, current)
            r = np.concatenate([residual, prior_w * (current[idx] - start[idx])])
            J = np.vstack([jacobian, prior_w * np.eye(len(idx))])
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            current[idx] += step
            if np.max(np.abs(step)) < 1.0e-7:
                break
        corners = [t.corner or self.nearest_corner(self.tip(signs * t.q_real + current)) for t in touches]
        residual, jacobian = self._residual_jacobian(touches, corners, signs, current)
        per_touch = np.linalg.norm(residual.reshape(-1, 3), axis=1)
        rms = float(np.sqrt(np.mean(per_touch ** 2)))
        dof = max(len(residual) - len(idx), 1)
        sigma = max(float(np.sqrt(residual @ residual / dof)), 0.5e-3)      # 터치 정확도 하한 0.5 mm
        J = np.vstack([jacobian, prior_w * np.eye(len(idx))])
        covariance = np.linalg.inv(J.T @ J) * sigma ** 2
        return Solution(current, per_touch, rms, np.degrees(np.sqrt(np.diag(covariance))), corners)

    def _residual_jacobian(self, touches, corners, signs, offsets, eps: float = 1.0e-5):
        idx = list(SOLVED_JOINTS)

        def residual(off):
            return np.concatenate([self.tip(signs * t.q_real + off) - self.corner_point(c)
                                   for t, c in zip(touches, corners)])
        base = residual(offsets)
        jacobian = np.zeros((len(base), len(idx)))
        for k, j in enumerate(idx):
            delta = np.zeros(6)
            delta[j] = eps
            jacobian[:, k] = (residual(offsets + delta) - residual(offsets - delta)) / (2 * eps)
        return base, jacobian

    def gripper_offset(self, q_real_gripper: float, sign: float) -> float:
        """큐브(25 mm)에 jaw가 막 닿은 실물 그리퍼 값 -> 그리퍼 영점.

        접촉 각도가 q_sim = closed_rad + GRIPPER_SQUEEZE_RAD가 되게 한다. 그러면 닫기 목표(closed_rad)가 접촉보다
        GRIPPER_SQUEEZE_RAD만큼 더 닫힌 위치라서 서보가 큐브를 적당히 누르고 과부하는 나지 않는다.
        """
        offset = self.gripper_closed + GRIPPER_SQUEEZE_RAD - float(sign) * float(q_real_gripper)
        if abs(offset) > MAX_GRIPPER_OFFSET_RAD:
            raise ValueError(f"그리퍼 영점 {offset:+.3f} rad는 너무 크다: 큐브를 jaw 사이에 끼워 닿게 닫았는지, "
                             "그리퍼 부호(joint_signs[5])가 맞는지 확인")
        return offset

    def roll_offset(self, q_real: np.ndarray, signs: np.ndarray, offsets: np.ndarray) -> float:
        """jaw 면이 칸 선과 나란할 때 (closing axis가 x 또는 y축), wrist_roll 영점."""
        q = np.asarray(signs) * q_real + offsets
        error = wrap_quarter(self.jaw_heading(q))
        # jaw_heading은 wrist_roll에 대해 기울기가 ±1에 가깝다. 수치로 부호를 구해 한 번 고친다.
        probe = q.copy()
        probe[WRIST_ROLL] += 1.0e-3
        slope = (wrap_quarter(self.jaw_heading(probe)) - error) / 1.0e-3
        return float(offsets[WRIST_ROLL] - error / slope)

    def touch_error(self, q_sim: np.ndarray) -> tuple[tuple[int, int], np.ndarray]:
        """(가장 가까운 꼭짓점, jaw 끝 - 꼭짓점 (m, 작업면 높이 기준))."""
        p = self.tip(q_sim)
        corner = self.nearest_corner(p)
        return corner, p - self.corner_point(corner)

    def describe_tip(self, q_sim: np.ndarray) -> str:
        p = self.tip(q_sim)
        corner = self.nearest_corner(p)
        d = (p - self.corner_point(corner)) * 1000
        return (f"jaw 끝: {describe_corner(*corner)} 꼭짓점에서 앞 {d[0]:+.0f} 왼쪽 {d[1]:+.0f} mm, "
                f"작업면 위 {d[2]:+.0f} mm | jaw 방향 {np.degrees(wrap_quarter(self.jaw_heading(q_sim))):+.0f}° (칸 선 기준)")


def write_offsets(path: Path, offsets: np.ndarray) -> Path:
    """robot_params.yaml의 joint_offsets 줄만 바꾼다 (주석 유지). 원본은 .bak."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^(\s*joint_offsets:\s*)\[[^\]]*\]", re.MULTILINE)
    if len(pattern.findall(text)) != 1:
        raise RuntimeError(f"{path}에서 joint_offsets: [...] 줄을 하나 찾지 못했다")
    backup = path.with_suffix(path.suffix + ".bak")
    backup.write_text(text, encoding="utf-8")
    values = ", ".join(f"{v:.4f}" for v in offsets)
    path.write_text(pattern.sub(lambda m: f"{m.group(1)}[{values}]", text), encoding="utf-8")
    return backup


def main(argv: Optional[list[str]] = None) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    class ZeroCalibrateNode(Node):
        def __init__(self) -> None:
            super().__init__("zero_calibrate")
            p = self.declare_parameter
            p("config", "")
            p("joint_states_topic", "/joint_states")
            p("joint_names", list(ROBOT_JOINT_NAMES))
            p("joint_signs", [1.0] * 6)
            p("joint_offsets", [0.0] * 6)
            p("params_file", "robot_params.yaml")          # 's'로 저장할 파일
            p("print_period_s", 1.0)
            p("verify", False)                             # true: 저장된 영점 확인만 (3곳 터치)
            g = lambda name: self.get_parameter(name).value      # noqa: E731
            self.calibrator = ZeroCalibrator(str(g("config")) or None)
            self.joint_names = [str(n) for n in g("joint_names")]
            self.signs = np.asarray(g("joint_signs"), dtype=np.float64)
            self.offsets = np.asarray(g("joint_offsets"), dtype=np.float64)
            if len(self.joint_names) != 6 or self.signs.shape != (6,) or self.offsets.shape != (6,):
                raise SystemExit("joint_names, joint_signs, joint_offsets는 각각 6개여야 한다")
            self.params_file = Path(str(g("params_file"))).expanduser()
            self.verify = bool(g("verify"))
            self.verify_errors: list[float] = []
            self.touches: list[Touch] = []
            self._q_real: Optional[np.ndarray] = None
            self._lock = threading.Lock()
            self.create_subscription(JointState, str(g("joint_states_topic")), self._on_joints, qos_profile_sensor_data)
            self.create_timer(float(g("print_period_s")), self._report)
            if self.verify:
                print(f"[확인 모드] 저장된 영점 확인: 고정 jaw 끝을 칸 꼭짓점 {VERIFY_TOUCHES}곳(가까운 곳·먼 곳·옆)에 "
                      f"차례로 대고 Enter. 모두 {VERIFY_MAX_M*1000:.0f} mm 이하면 통과. q = 끝")
            else:
                print("고정 jaw 끝을 칸 꼭짓점에 대고 Enter. 그리퍼는 수직에 가깝게, 꼭짓점은 자세가 다양하게 6–8곳"
                      " (가까운 곳·먼 곳·좌우). r = jaw 면을 칸 선과 나란히 둔 상태, s = 저장, u = 취소, q = 끝\n"
                      "그리퍼 영점: 큐브를 jaw 사이에 끼워 양쪽이 막 닿게 닫고 g (바로 저장)")

        def _on_joints(self, msg: JointState) -> None:
            index = {name: i for i, name in enumerate(msg.name)}
            if any(n not in index for n in self.joint_names):
                return
            with self._lock:
                self._q_real = np.asarray([msg.position[index[n]] for n in self.joint_names], dtype=np.float64)

        def q_real(self) -> Optional[np.ndarray]:
            with self._lock:
                return None if self._q_real is None else self._q_real.copy()

        def _report(self) -> None:
            q = self.q_real()
            if q is None:
                self.get_logger().warn(f"아직 /joint_states({self.joint_names})를 받지 못했다")
                return
            print(f"  [터치 {len(self.touches)}] {self.calibrator.describe_tip(self.signs * q + self.offsets)}", flush=True)

        def on_key(self, line: str) -> bool:
            key = line.strip().lower()
            q = self.q_real()
            if key == "q":
                return False
            if q is None:
                print("관절값이 아직 없다")
                return True
            if self.verify:
                return self._verify_key(key, q)
            if key == "":
                p = self.calibrator.tip(self.signs * q + self.offsets)
                corner = self.calibrator.nearest_corner(p)
                self.touches.append(Touch(q))
                print(f"터치 {len(self.touches)} 기록: 지금 영점으로는 {describe_corner(*corner)} 꼭짓점 "
                      f"(꼭짓점이 다르면 u로 지우고 다시)")
                if len(self.touches) >= MIN_TOUCHES:
                    self._print_solution(self.calibrator.solve(self.touches, self.signs, self.offsets))
            elif key == "u":
                if self.touches:
                    self.touches.pop()
                print(f"터치 {len(self.touches)}개")
            elif key == "g":
                old = self.offsets[GRIPPER]
                try:
                    new = self.calibrator.gripper_offset(q[GRIPPER], self.signs[GRIPPER])
                except ValueError as error:
                    print(f"그리퍼 영점을 바꾸지 않았다: {error}")
                    return True
                self.offsets[GRIPPER] = new
                write_offsets(self.params_file, self.offsets)
                print(f"그리퍼 영점 {old:+.3f} → {new:+.3f} rad: 큐브 접촉이 sim {self.calibrator.gripper_closed + GRIPPER_SQUEEZE_RAD:+.3f}, "
                      f"닫기 목표는 접촉보다 {GRIPPER_SQUEEZE_RAD:.2f} rad 더 닫힘")
                print(f"ZERO_GRIPPER_SAVED offset={new:+.4f} rad -> {self.params_file}", flush=True)
            elif key == "r":
                old = self.offsets[WRIST_ROLL]
                self.offsets[WRIST_ROLL] = self.calibrator.roll_offset(q, self.signs, self.offsets)
                print(f"wrist_roll 영점 {np.degrees(old):+.1f}° → {np.degrees(self.offsets[WRIST_ROLL]):+.1f}°")
            elif key == "s":
                if len(self.touches) >= MIN_TOUCHES:
                    solution = self.calibrator.solve(self.touches, self.signs, self.offsets)
                    self._print_solution(solution)
                    self.offsets = solution.offsets
                    self.touches = [Touch(t.q_real, c) for t, c in zip(self.touches, solution.corners)]
                backup = write_offsets(self.params_file, self.offsets)
                print(f"ZERO_SAVED {self.params_file}", flush=True)
                print(f"저장: {self.params_file} joint_offsets = [{', '.join(f'{v:.4f}' for v in self.offsets)}]"
                      f" (원본 {backup}). 이후 표시는 새 영점 기준")
            else:
                print("키: Enter(터치) u r g s q")
            return True

        def _verify_key(self, key: str, q: np.ndarray) -> bool:
            if key == "u" and self.verify_errors:
                self.verify_errors.pop()
                print(f"확인 터치 {len(self.verify_errors)}개")
                return True
            if key != "":
                print("확인 모드 키: Enter(터치) u q")
                return True
            corner, error = self.calibrator.touch_error(self.signs * q + self.offsets)
            distance = float(np.linalg.norm(error))
            self.verify_errors.append(distance)
            mark = "OK" if distance <= VERIFY_MAX_M else "벗어남"
            print(f"확인 터치 {len(self.verify_errors)}: {describe_corner(*corner)} 꼭짓점, 앞 {error[0]*1000:+.1f} "
                  f"왼쪽 {error[1]*1000:+.1f} 위 {error[2]*1000:+.1f} mm → {distance*1000:.1f} mm {mark}", flush=True)
            if len(self.verify_errors) >= VERIFY_TOUCHES:
                worst = max(self.verify_errors)
                if worst <= VERIFY_MAX_M:
                    print(f"ZERO_VERIFY PASS max={worst*1000:.1f} mm: 저장된 영점을 그대로 쓴다", flush=True)
                else:
                    print(f"ZERO_VERIFY FAIL max={worst*1000:.1f} mm: 보정 모드(verify 없이)로 다시 맞춘다", flush=True)
                self.verify_errors = []
            return True

        def _print_solution(self, solution: Solution) -> None:
            names = [ROBOT_JOINT_NAMES[j] for j in SOLVED_JOINTS]
            change = np.degrees(solution.offsets - self.offsets)
            print("  영점 계산: " + ", ".join(
                f"{n} {change[j]:+.1f}° (±{solution.std_deg[k]:.1f})" for k, (j, n) in enumerate(zip(SOLVED_JOINTS, names))))
            for i, (r, c) in enumerate(zip(solution.residuals_m, solution.corners), start=1):
                flag = "  <- 다시 확인" if r > 2 * GOOD_RMS_M else ""
                print(f"    터치 {i}: {describe_corner(*c)} 꼭짓점, 오차 {r*1000:.1f} mm{flag}")
            verdict = "좋음" if solution.rms_m <= GOOD_RMS_M else \
                "큼: 표시된 터치를 u로 지우고 다시 하거나, 부호(joint_signs)를 확인"
            print(f"  RMS {solution.rms_m*1000:.1f} mm ({verdict}). 저장하려면 s")
            print(f"ZERO_SOLVE touches={len(solution.residuals_m)} rms={solution.rms_m*1000:.1f} mm", flush=True)

    rclpy.init(args=argv if argv is not None else sys.argv)
    node = ZeroCalibrateNode()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    try:
        for line in sys.stdin:
            if not node.on_key(line):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()                 # spin 스레드를 먼저 끝낸 뒤 노드를 정리한다
        spin.join(timeout=2.0)
        node.destroy_node()


if __name__ == "__main__":
    main()
