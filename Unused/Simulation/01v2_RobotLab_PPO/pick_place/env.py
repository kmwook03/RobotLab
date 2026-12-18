"""Gymnasium environment: single-cube pick-and-place (01v2).

    reset(seed)  -> 큐브를 X [0.270, 0.330], Y [-0.060, 0.060], yaw [-pi, pi]에 배치 (공식 시작 조건)
    step(action) -> 정책이 낸 5차원 행동(EE xyz·yaw 이동, 그리퍼 개폐)을 IK로 추종 -> 물리 50 ms -> 인식·판정·보상·관측

관측: actor (실물에서 얻는 값만, 이력 포함) 또는 asymmetric ([actor | 특권 정보], 학습 전용). observation.py 참고.
판정·보상은 실제 상태를 쓴다. 판정 기준과 시작 조건은 01과 같다.

01과 다른 점 (실물 2026-12-12 기록 반영)
    - 서보 처짐: 실제 서보는 중력 토크에 비례해 목표에 못 미친다. 학습에서 무작위 크기로 넣는다 (sag_offset).
    - 관절 영점 오차가 기구학과 IK에도 들어간다 (01은 관측 관절각에만 넣었다).
    - 명령 지연 0~2 step, 카메라 편향 크기도 회차마다 바뀐다.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from . import ENVIRONMENT_VERSION
from .controller import ArmController, ControlConfig
from .curriculum import STAGES, StartState, StartStatePool
from .judge import JudgeConfig, JudgeResult, JudgeSnapshot, PickPlaceJudge
from .observation import ACTION_SIZE, ObservationBuilder, ObservationHistory
from .perception import CubeEstimate, CubeTracker, PerceptionConfig, SimTopCameraDetector
from .reward import StagedReward
from .scene import GRIPPER, ContactSummary, Scene, project_directory


def load_config(path: Optional[str | Path] = None) -> dict:
    with Path(path or project_directory() / "config.yaml").open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, config_path: Optional[str | Path] = None, observation_mode: str = "actor",
                 randomize: bool = False, lean_info: bool = False, render_mode: Optional[str] = None,
                 render_camera: str = "demo_view", render_size: tuple[int, int] = (960, 720)) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.full_config = load_config(config_path)
        task = self.task_config = self.full_config["task"]
        self.environment_version = ENVIRONMENT_VERSION
        self.reward_type = "staged"
        self.randomize = bool(randomize)
        self.lean_info = bool(lean_info)        # 학습용: 회차가 끝날 때만 요약 정보를 낸다 (속도)
        self.render_mode, self.render_camera, self.render_size = render_mode, render_camera, render_size

        self.scene = Scene(project_directory() / "models" / task["model_file"], surface_z=task["surface_z_m"])
        self.controller = ArmController(self.scene, ControlConfig.from_config(task))
        self.judge = PickPlaceJudge(JudgeConfig.from_config(task))
        self.perception_config = PerceptionConfig.from_config(task)
        self._nominal_bias_std = self.perception_config.xy_bias_m
        self._nominal_occlusion = (self.perception_config.camera_position_m, self.perception_config.min_visible_fraction,
                                   self.perception_config.near_gripper_dropout)
        self.detector = SimTopCameraDetector(self.scene, self.perception_config)
        self.detector.grasp_point = lambda: self.controller.grasp_point(self.scene.data)   # 실제 손 위치 (가림 판정용)
        self.tracker = CubeTracker(task["surface_z_m"], float(self.scene.cube_half[2]))
        self._cube_estimate = self.tracker.estimate
        self._reward = StagedReward(float(self.full_config["training"]["gamma"]))

        spawn = task["cube"]["spawn"]
        self._spawn_low = np.asarray([spawn["x"][0], spawn["y"][0], spawn["yaw"][0]])
        self._spawn_high = np.asarray([spawn["x"][1], spawn["y"][1], spawn["yaw"][1]])
        self._max_reset_attempts = int(task["cube"]["max_reset_attempts"])
        self._goal_xyz = np.asarray([*task["goal"]["center_xy"], task["surface_z_m"]], dtype=np.float64)
        self._ready_qpos = np.asarray(task["robot"]["ready_qpos"], dtype=np.float64)
        self._ready_qpos[GRIPPER] = float(task["gripper"]["open_rad"])
        self._frame_skip = int(task["control"]["frame_skip"])
        self.control_dt = self.scene.model.opt.timestep * self._frame_skip
        self.metadata = dict(self.metadata, render_fps=max(1, round(1.0 / self.control_dt)))

        self._builder = ObservationBuilder(self.scene.joint_range, task["workspace"], task["goal"]["center_xy"],
                                           age_scale_s=self.perception_config.age_scale_s)
        self._history = ObservationHistory(int(self.full_config["training"]["observation_history"]))
        self.set_observation_mode(observation_mode)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_SIZE,), dtype=np.float32)

        # Start states (training only; default = official start condition only)
        self._start_pool = StartStatePool(self)
        self._stage_probabilities: dict[str, float] = {"full": 1.0}
        self._time_limits = {k: float(v) for k, v in task["curriculum"]["time_limit_s"].items()}
        self._stage = "full"

        # Domain randomization (training only)
        m, a = self.scene.model, self.scene.actuator_ids
        self._randomization = task["randomization"]
        self.randomization_scale = 1.0          # 0 = 기준값, 1 = config 범위 전체 (train.py가 학습 초기에 키운다)
        self._rng = np.random.default_rng()
        self._nominal = {
            "mass": float(m.body_mass[self.scene.cube_body]), "inertia": m.body_inertia[self.scene.cube_body].copy(),
            "friction": m.geom_friction[:, 0].copy(),
            "gain": m.actuator_gainprm[a, 0].copy(), "bias": m.actuator_biasprm[a, 1].copy(),
        }
        self._fixed_dynamics: dict[str, Any] = {}
        self._set_sample({})

        self._previous_action = np.zeros(ACTION_SIZE)
        self._pending: deque = deque()
        self._elapsed_steps = 0
        self._return = 0.0
        self._start_pose = np.zeros(3)
        self._judge_result = JudgeResult()
        self._contacts = ContactSummary()
        self._renderer: Optional[mujoco.Renderer] = None

    def set_observation_mode(self, mode: str) -> None:
        self.observation_space = ObservationBuilder.space(mode, self._history.length)
        self.observation_mode = mode

    # ------------------------------------------------------------------ training schedule (train.py)
    def set_schedule(self, *, start_states: Optional[dict[str, float]] = None,
                     randomization_scale: Optional[float] = None, penalty_scale: Optional[float] = None,
                     drag_limit_scale: Optional[float] = None) -> None:
        if start_states is not None:
            total = float(sum(start_states.values()))
            if set(start_states) - set(STAGES) or total <= 0 or any(p < 0 for p in start_states.values()):
                raise ValueError(f"invalid start state probabilities {start_states}")
            self._stage_probabilities = {k: float(v) / total for k, v in start_states.items() if v > 0}
        if randomization_scale is not None:
            self.randomization_scale = float(randomization_scale)
        if penalty_scale is not None:
            self._reward.penalty_scale = float(penalty_scale)
        if drag_limit_scale is not None:
            self.judge.drag_limit_scale = float(drag_limit_scale)

    def _sample_stage(self) -> str:
        if self._stage_probabilities == {"full": 1.0}:
            return "full"           # 난수를 쓰지 않아 공식 평가 Seed의 배치가 01과 같다
        names = list(self._stage_probabilities)
        return str(self.np_random.choice(names, p=[self._stage_probabilities[n] for n in names]))

    # ------------------------------------------------------------------ randomization
    def _set_sample(self, sample: dict[str, Any]) -> None:
        self._sample = {"cube_mass_scale": 1.0, "friction_scale": 1.0, "actuator_gain_scale": 1.0,
                        "sag_rad_per_nm": 0.0, "command_delay_steps": 0, "joint_bias": np.zeros(6), **sample}

    def set_fixed_dynamics(self, **sample: Any) -> None:
        """무작위화를 끈 평가에서 처짐·지연을 고정값으로 넣는다 (다음 reset부터)."""
        self._fixed_dynamics = {k: v for k, v in sample.items() if v}

    def _apply_randomization(self) -> None:
        self.perception_config.xy_bias_m = self._nominal_bias_std
        (self.perception_config.camera_position_m, self.perception_config.min_visible_fraction,
         self.perception_config.near_gripper_dropout) = self._nominal_occlusion
        self._set_sample(self._fixed_dynamics)
        if not self.randomize:
            return
        r, rng, k = self._randomization, self._rng, self.randomization_scale
        around_one = lambda limits: 1.0 + k * (float(rng.uniform(*limits)) - 1.0)      # noqa: E731
        delay = int(rng.choice(len(r["command_delay_probabilities"]), p=r["command_delay_probabilities"]))
        self._set_sample({
            "cube_mass_scale": around_one(r["cube_mass_scale"]), "friction_scale": around_one(r["friction_scale"]),
            "actuator_gain_scale": around_one(r["actuator_gain_scale"]),
            "sag_rad_per_nm": k * float(rng.uniform(*r["sag_rad_per_nm"])),
            "command_delay_steps": delay if rng.random() < k else 0,
            "joint_bias": k * rng.normal(0.0, float(r["joint_bias_rad"]), 6),
        })
        self.perception_config.xy_bias_m = self._nominal_bias_std + k * (
            float(rng.uniform(*r["camera_bias_std_m"])) - self._nominal_bias_std)
        # 가림: 카메라 위치(광선 시작점)와 보여야 하는 윗면 비율. 기준값에서 k만큼 범위 쪽으로 넓힌다.
        nominal_camera, nominal_fraction, nominal_near = self._nominal_occlusion
        if nominal_camera is not None and "camera_position_m" in r:
            box = np.asarray(r["camera_position_m"], dtype=np.float64)
            self.perception_config.camera_position_m = nominal_camera + k * (rng.uniform(box[:, 0], box[:, 1]) - nominal_camera)
        if "min_visible_fraction" in r:
            self.perception_config.min_visible_fraction = nominal_fraction + k * (
                float(rng.uniform(*r["min_visible_fraction"])) - nominal_fraction)
        if "near_gripper_dropout" in r:
            self.perception_config.near_gripper_dropout = nominal_near + k * (
                float(rng.uniform(*r["near_gripper_dropout"])) - nominal_near)
        m, s, n, sample = self.scene.model, self.scene, self._nominal, self._sample
        m.body_mass[s.cube_body] = n["mass"] * sample["cube_mass_scale"]
        m.body_inertia[s.cube_body] = n["inertia"] * sample["cube_mass_scale"]
        m.geom_friction[:, 0] = n["friction"] * sample["friction_scale"]
        m.actuator_gainprm[s.actuator_ids, 0] = n["gain"] * sample["actuator_gain_scale"]
        m.actuator_biasprm[s.actuator_ids, 1] = n["bias"] * sample["actuator_gain_scale"]
        mujoco.mj_setConst(m, s.data)       # data를 작업 공간으로 쓴다. 시작 상태를 만들기 전이라 되돌릴 것이 없다

    def sag_offset(self) -> np.ndarray:
        """서보가 목표보다 모자라는 각도 (6,): 중력 토크 × 유연도. 팔꿈치 0.395 N·m에서 실물 처짐 3.2° ≈ 0.14 rad/N·m."""
        s = self.scene
        offset = self._sample["sag_rad_per_nm"] * s.data.qfrc_bias[s.dof_addr]
        offset[GRIPPER] = 0.0
        return offset

    def _measure_joints(self) -> None:
        """측정 관절각 = 실제 + 영점 오차 + 잡음. 관측·기구학·IK가 모두 이 값을 쓴다."""
        q = self.scene.joint_positions()
        if self.randomize:
            q = q + self._sample["joint_bias"] + self.np_random.normal(
                0.0, self.randomization_scale * float(self._randomization["joint_noise_rad"]), 6)
        self.controller.measure(q)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        options, s = options or {}, self.scene
        if seed is not None:        # 별도 난수열: 무작위화 여부와 관계없이 같은 Seed면 큐브 배치가 같다
            self._rng = np.random.default_rng([int(seed), 0x5EED])
        self._apply_randomization()
        stage = options.get("start_stage") or self._sample_stage()
        start: Optional[StartState] = self._start_pool.sample(stage, self.np_random) if stage != "full" else None
        if start is None:
            stage = "full"
            for _ in range(self._max_reset_attempts):
                pose = np.asarray(options["cube_pose"], dtype=np.float64) if "cube_pose" in options \
                    else self.np_random.uniform(self._spawn_low, self._spawn_high)
                mujoco.mj_resetData(s.model, s.data)
                s.set_robot(self._ready_qpos)
                mujoco.mj_forward(s.model, s.data)
                s.place_cube(pose[:2], pose[2])
                mujoco.mj_forward(s.model, s.data)
                if not s.cube_has_invalid_contact():
                    break
            else:
                raise RuntimeError(f"no valid reset in {self._max_reset_attempts} attempts")
            self._measure_joints()
            self.controller.reset(self.controller.measured_joints())
            self._start_pose = pose.copy()
        else:
            self._measure_joints()
            self._start_pose = np.array([*s.cube_position()[:2], s.cube_yaw()])
        held = start is not None and start.held

        self._stage = stage
        s.data.time = 0.0
        self.judge.reset(time_limit=None if stage == "full" else self._time_limits[stage])
        if start is not None:
            self.judge.preset(lifted=start.lifted, carried=start.carried)
        self._contacts = s.contacts()
        self._judge_result = self.judge.update(self._snapshot())

        detection = self.detector.reset(self.np_random)
        if held:
            self._cube_estimate = self.tracker.reset_held(np.array([*detection.xy, s.cube_position()[2]]),
                                                          detection.yaw, self.controller.grasp_point(), 0.0)
        else:
            self._cube_estimate = self.tracker.reset(detection)

        self._previous_action = np.zeros(ACTION_SIZE)
        if held:
            self._previous_action[4] = 1.0
        self._pending = deque([self.controller.commanded_joints()] * int(self._sample["command_delay_steps"]))
        self._elapsed_steps, self._return = 0, 0.0
        observation = self._observation(reset=True)
        return observation, ({} if self.lean_info else self._info({}, 0.0, None))

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (ACTION_SIZE,) or not np.all(np.isfinite(action)):
            raise ValueError(f"action must be {ACTION_SIZE} finite values, got {action}")
        action = np.clip(action, -1.0, 1.0)
        s, c = self.scene, self.controller

        previous_grasp = c.grasp_point(s.data)
        control = c.apply(action)
        # 실물 통신·서보 지연: 지금 측정값으로 계산한 관절 목표가 0~2 step 뒤에 서보에 도착한다.
        self._pending.append(c.commanded_joints())
        # 명령은 측정(영점 오차 포함) 좌표이므로 실제 서보 각도로 바꾸고, 처짐만큼 모자라게 한다.
        s.data.ctrl[s.actuator_ids] = self._pending.popleft() - self._sample["joint_bias"] - self.sag_offset()
        mujoco.mj_step(s.model, s.data, self._frame_skip)
        mujoco.mj_forward(s.model, s.data)
        self._elapsed_steps += 1
        self._measure_joints()
        c.update_grasp_estimate()
        now = float(s.data.time)
        self._cube_estimate = self.tracker.update(now, self.detector.detect(now), c.grasp_estimate(), c.grasp_point())
        if self.perception_config.mode == "ideal":
            self._cube_estimate = CubeEstimate(s.cube_position().copy(), s.cube_yaw(), True, c.grasp_estimate(), 0.0)

        self._contacts = s.contacts()
        result = self._judge_result = self.judge.update(self._snapshot())
        reward, terms = self._reward({
            "grasp_xyz": c.grasp_point(s.data), "previous_grasp_xyz": previous_grasp,
            "cube_xyz": s.cube_position(), "goal_xy": self._goal_xyz[:2],
            "judge": vars(result), "hold_time_s": self.judge.cfg.hold_time,
            "cube_yaw": s.cube_yaw(), "jaw_heading": c.jaw_heading(s.data),
            "jaw_closing_z": float(c.jaw_closing_axis()[2]), "gripper_opening": c.gripper_opening(s.data),
            "cube_speed": s.cube_linear_speed(), "joint_velocity": s.data.qvel[s.dof_addr],
            "action": action, "previous_action": self._previous_action,
            "cube_floor_force": self._contacts.cube_floor_force, "robot_floor_force": self._contacts.robot_floor_force,
            "ik_rejected": control.ik_rejected,
        })
        self._return += reward
        self._previous_action = action
        terminated, truncated = bool(result.success or result.failure), bool(result.timeout)
        if not self.lean_info:
            info = self._info(terms, reward, control)
        elif terminated or truncated:
            info = {"is_success": result.success, "termination_reason": result.reason, "stage": int(result.stage),
                    "start_stage": self._stage, "episode": {"r": self._return, "l": self._elapsed_steps, "t": 0.0}}
        else:
            info = {}
        return self._observation(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ observations
    def observed_cube_yaw(self) -> float:
        return self._cube_estimate.yaw

    def cube_estimate(self) -> CubeEstimate:
        """정책이 아는 큐브 상태 (scripted 환경 점검도 이것만 쓴다)."""
        return self._cube_estimate

    def _snapshot(self) -> JudgeSnapshot:
        s, c = self.scene, self.controller
        opened = not c.close_command and c.gripper_opening(s.data) >= 1.0 - 0.05 / (
            c.cfg.gripper_open_rad - c.cfg.gripper_closed_rad)
        return JudgeSnapshot(time=float(s.data.time), cube_corners=s.cube_corners(), cube_rotation=s.cube_rotation(),
                             cube_speed=s.cube_linear_speed(), cube_pinched=self._contacts.cube_pinched,
                             robot_cube_contact=self._contacts.cube_robot, gripper_fully_open=opened)

    def actor_observation(self) -> np.ndarray:
        c, e = self.controller, self._cube_estimate
        return self._builder.build_actor(
            joint_qpos=c.measured_joints(), joint_command=c.commanded_joints(), grasp_point=c.grasp_point(),
            jaw_heading=c.jaw_heading(), gripper_opening=c.gripper_opening(), gripper_load=c.gripper_load(),
            cube_xyz=e.xyz, cube_yaw=e.yaw, cube_estimate_age=e.age, grasp_estimate=c.grasp_estimate(),
            previous_action=self.controller.observed_action(self._previous_action))

    def privileged_observation(self) -> np.ndarray:
        s, c, r, d, x = self.scene, self.controller, self._judge_result, self.scene.data, self._sample
        dynamics = np.array([
            (x["cube_mass_scale"] - 1.0) / 0.5, (x["friction_scale"] - 1.0) / 0.5, (x["actuator_gain_scale"] - 1.0) / 0.5,
            x["sag_rad_per_nm"] / 0.15, x["command_delay_steps"] - 1.0, *(x["joint_bias"] / 0.03),
            *(self.detector._bias / 0.008)])
        return self._builder.build_privileged(
            grasp_point=c.grasp_point(d), jaw_heading=c.jaw_heading(d), cube_xyz=s.cube_position(),
            cube_yaw=s.cube_yaw(), cube_velocity=s.base_rotation().T @ d.qvel[s.cube_dof:s.cube_dof + 3],
            cube_pinched=self._contacts.cube_pinched, cube_on_floor=self._contacts.cube_floor,
            lifted=r.lifted, carried=r.carried, bottom_height=r.bottom_height,
            hold_progress=min(r.hold_time / self.judge.cfg.hold_time, 1.0),
            low_travel=min(r.low_travel_mm / (1000.0 * self.judge.cfg.max_low_travel), 1.0), dynamics=dynamics)

    def _observation(self, reset: bool = False) -> np.ndarray:
        frame = self.actor_observation()
        stack = self._history.reset(frame) if reset else self._history.push(frame)
        if self.observation_mode == "actor":
            return stack
        return np.concatenate((stack, self.privileged_observation()))

    def _info(self, terms: dict, reward: float, control) -> dict[str, Any]:
        s, c, r = self.scene, self.controller, self._judge_result
        return {
            "environment_version": self.environment_version,
            "is_success": bool(r.success), "is_failure": bool(r.failure), "termination_reason": r.reason,
            "stage": int(r.stage), "start_stage": self._stage, "judge": r.as_dict(),
            "sim_time": float(s.data.time), "elapsed_steps": int(self._elapsed_steps),
            "start_pose": self._start_pose.copy(),          # (x, y, yaw)
            "cube_position": s.cube_position().copy(), "cube_yaw": float(s.cube_yaw()),
            "grasp_point": c.grasp_point(s.data).copy(), "eef_position": s.eef_position().copy(),
            "gripper_qpos": float(s.data.qpos[s.qpos_addr[GRIPPER]]),
            "grasp_estimate": bool(c.grasp_estimate()), "gripper_load": float(c.gripper_load()),
            "cube_estimate": self._cube_estimate.as_dict(),
            "cube_estimate_error_m": float(np.linalg.norm(self._cube_estimate.xyz - s.cube_position())),
            "ik_error": float(control.ik_error) if control else 0.0,
            "ik_rejected": bool(control.ik_rejected) if control else False,
            "robot_floor_contact": bool(self._contacts.robot_floor),
            "cube_floor_force_n": float(self._contacts.cube_floor_force),
            "robot_floor_force_n": float(self._contacts.robot_floor_force),
            "cube_sink_m": float(max(s.surface_z - s.cube_corners()[:, 2].min(), 0.0)),
            "randomization": dict(self._sample), "reward_terms": dict(terms), "reward": float(reward),
            "coordinate_frame": "base_link",
        }

    # ------------------------------------------------------------------ render
    def render(self) -> Optional[np.ndarray]:
        return self.render_view(self.render_camera) if self.render_mode == "rgb_array" else None

    def render_view(self, camera: str) -> np.ndarray:
        width, height = self.render_size
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.scene.model, height=height, width=width)
        self._renderer.update_scene(self.scene.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
