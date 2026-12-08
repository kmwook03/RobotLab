"""Gymnasium environment: single-cube pick-and-place (Advanced Task).

    reset(seed)  -> 큐브를 X [0.270, 0.330], Y [-0.060, 0.060], yaw [-pi, pi]에 배치
    step(action) -> controller가 관절 목표 계산 -> frame_skip 만큼 물리 계산
                 -> 큐브 인식(perception) 갱신 -> judge 판정 -> reward / observation

정책 관측은 perception의 큐브 추정값만 쓰고 (실물과 같은 정보), 판정·보상은 실제 상태를 쓴다.

종료: judge.success 또는 judge.failure -> terminated, 물리 시간 30 s -> truncated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from . import ENVIRONMENT_VERSION
from .controller import ArmController, ControlConfig
from .judge import JudgeConfig, JudgeResult, JudgeSnapshot, PickPlaceJudge
from .observation import ObservationBuilder
from .perception import CubeEstimate, CubeTracker, PerceptionConfig, SimTopCameraDetector
from .reward import get_reward_function
from .scene import GRIPPER, WRIST_ROLL, Scene, project_directory


def load_config(path: Optional[str | Path] = None) -> dict:
    path = Path(path or project_directory() / "config" / "config.yaml")
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        reward_type: Optional[str] = None,
        render_mode: Optional[str] = None,
        render_camera: str = "demo_view",
        render_size: tuple[int, int] = (960, 720),
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.full_config = load_config(config_path)
        task = self.full_config["task"]
        self.task_config = task
        self.environment_version = ENVIRONMENT_VERSION
        self.render_mode = render_mode
        self.render_camera = render_camera
        self.render_size = render_size

        model_path = project_directory() / "models" / task["model_file"]
        self.scene = Scene(model_path, surface_z=task["surface_z_m"])
        self.controller = ArmController(self.scene, ControlConfig.from_config(task))
        self.judge = PickPlaceJudge(JudgeConfig.from_config(task))
        self.perception_config = PerceptionConfig.from_config(task)
        self.detector = SimTopCameraDetector(self.scene, self.perception_config)
        self.tracker = CubeTracker(task["surface_z_m"], float(self.scene.cube_half[2]))
        self._cube_estimate = self.tracker.estimate
        self.reward_type = reward_type or self.full_config["reward"]["type"]
        self._reward_function = get_reward_function(self.reward_type)

        spawn = task["cube"]["spawn"]
        self._spawn_low = np.asarray([spawn["x"][0], spawn["y"][0], spawn["yaw"][0]])
        self._spawn_high = np.asarray([spawn["x"][1], spawn["y"][1], spawn["yaw"][1]])
        self._max_reset_attempts = int(task["cube"]["max_reset_attempts"])
        self._goal_xyz = np.asarray([*task["goal"]["center_xy"], task["surface_z_m"]], dtype=np.float64)

        robot = task["robot"]
        self._ready_qpos = np.asarray(robot["ready_qpos"], dtype=np.float64)
        self._ready_qpos[GRIPPER] = float(task["gripper"]["open_rad"]) if robot.get("start_open", True) \
            else self._ready_qpos[GRIPPER]
        self._frame_skip = int(task["control"]["frame_skip"])
        self.control_dt = self.scene.model.opt.timestep * self._frame_skip
        self.metadata = dict(self.metadata, render_fps=max(1, round(1.0 / self.control_dt)))

        self._observation_builder = ObservationBuilder(
            self.scene.joint_range, task["workspace"], task["goal"]["center_xy"],
            age_scale_s=self.perception_config.age_scale_s,
        )
        self.observation_space = self._observation_builder.space
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        self._previous_action = np.zeros(4, dtype=np.float64)
        self._elapsed_steps = 0
        self._start_pose = np.zeros(3)
        self._judge_result = JudgeResult()
        self._renderer: Optional[mujoco.Renderer] = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        options = options or {}
        s = self.scene
        for attempt in range(1, self._max_reset_attempts + 1):
            if "cube_pose" in options:          # (x, y, yaw) 직접 지정 — 디버깅/실물 재현용
                pose = np.asarray(options["cube_pose"], dtype=np.float64)
            else:
                pose = self.np_random.uniform(self._spawn_low, self._spawn_high)
            mujoco.mj_resetData(s.model, s.data)
            s.set_robot(self._ready_qpos)
            mujoco.mj_forward(s.model, s.data)
            s.place_cube(pose[:2], pose[2])
            mujoco.mj_forward(s.model, s.data)
            if not s.cube_has_invalid_contact():
                break
        else:
            raise RuntimeError(f"no valid reset in {self._max_reset_attempts} attempts")

        s.data.time = 0.0
        self.controller.reset(self._ready_qpos)
        self.judge.reset()
        self._judge_result = self.judge.update(self._snapshot())
        first_detection = self.detector.reset(self.np_random)
        self._cube_estimate = self.tracker.reset(first_detection)
        if self.perception_config.mode == "ideal":
            self._cube_estimate = self._true_cube_estimate()
        self._previous_action[:] = 0.0
        self._elapsed_steps = 0
        self._start_pose = pose.copy()
        self._reset_attempts = attempt
        info = self._info({}, 0.0, None)
        return self._observation(), info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (4,):
            raise ValueError(f"action must have shape (4,), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or infinity")
        action = np.clip(action, -1.0, 1.0)
        s = self.scene

        before = self._positions()
        control = self.controller.apply(action, cube_yaw=self.observed_cube_yaw())
        for _ in range(self._frame_skip):
            mujoco.mj_step(s.model, s.data)
        mujoco.mj_forward(s.model, s.data)
        self._elapsed_steps += 1
        self.controller.update_grasp_estimate()
        self._update_cube_estimate()

        contacts = s.contacts()
        result = self.judge.update(self._snapshot(contacts))
        self._judge_result = result
        terminated = bool(result.success or result.failure)
        truncated = bool(result.timeout)

        reward, terms = self._reward_function({
            "before": before,
            "after": self._positions(),
            "action": action.copy(),
            "judge": result.as_dict(),
            "robot_floor_contact": contacts.robot_floor,
            "ik_rejected": control.ik_rejected,
        })
        self._previous_action = action.copy()
        return self._observation(), float(reward), terminated, truncated, self._info(terms, reward, control, contacts)

    # ------------------------------------------------------------------ helpers
    def observed_cube_yaw(self) -> float:
        """정책·손목 정렬에 쓰는 큐브 yaw (perception 추정값)."""
        return self._cube_estimate.yaw

    def cube_estimate(self) -> CubeEstimate:
        """정책이 아는 큐브 상태 (scripted 정책도 이것만 쓴다)."""
        return self._cube_estimate

    def _update_cube_estimate(self) -> None:
        if self.perception_config.mode == "ideal":
            self._cube_estimate = self._true_cube_estimate()
            return
        now = float(self.scene.data.time)
        detection = self.detector.detect(now)
        self._cube_estimate = self.tracker.update(
            now, detection, self.controller.grasp_estimate(), self.controller.grasp_point())

    def _true_cube_estimate(self) -> CubeEstimate:
        return CubeEstimate(xyz=self.scene.cube_position().copy(), yaw=self.scene.cube_yaw(),
                            visible=True, held=self.controller.grasp_estimate(), age=0.0)

    def _positions(self) -> dict[str, np.ndarray]:
        return {
            "grasp_xyz": self.controller.grasp_point().copy(),
            "cube_xyz": self.scene.cube_position().copy(),
            "goal_xyz": self._goal_xyz.copy(),
        }

    def _snapshot(self, contacts=None) -> JudgeSnapshot:
        s = self.scene
        contacts = contacts or s.contacts()
        return JudgeSnapshot(
            time=float(s.data.time),
            cube_corners=s.cube_corners(),
            cube_rotation=s.cube_rotation(),
            cube_speed=s.cube_linear_speed(),
            cube_pinched=contacts.cube_pinched,
            robot_cube_contact=contacts.cube_robot,
            gripper_fully_open=self.controller.gripper_fully_open(),
        )

    def _observation(self) -> np.ndarray:
        s, c = self.scene, self.controller
        return self._observation_builder.build(
            joint_qpos=s.joint_positions(),
            grasp_point=c.grasp_point(),
            gripper_opening=c.gripper_opening(),
            cube_xyz=self._cube_estimate.xyz,
            cube_yaw=self._cube_estimate.yaw,
            cube_estimate_age=self._cube_estimate.age,
            grasp_estimate=c.grasp_estimate(),
            previous_action=self._previous_action,
        )

    def _info(self, terms: dict, reward: float, control, contacts=None) -> dict[str, Any]:
        s, c, r = self.scene, self.controller, self._judge_result
        return {
            "environment_version": self.environment_version,
            "is_success": bool(r.success),
            "is_failure": bool(r.failure),
            "termination_reason": r.reason,
            "stage": int(r.stage),
            "judge": r.as_dict(),
            "sim_time": float(s.data.time),
            "elapsed_steps": int(self._elapsed_steps),
            "start_pose": self._start_pose.copy(),          # (x, y, yaw)
            "cube_position": s.cube_position().copy(),
            "cube_yaw": float(s.cube_yaw()),
            "grasp_point": c.grasp_point().copy(),
            "eef_position": s.eef_position().copy(),
            "gripper_qpos": float(s.data.qpos[s.qpos_addr[GRIPPER]]),
            "wrist_roll_qpos": float(s.data.qpos[s.qpos_addr[WRIST_ROLL]]),
            "grasp_estimate": bool(c.grasp_estimate()),
            "gripper_load": float(c.gripper_load()),
            "cube_estimate": self._cube_estimate.as_dict(),
            "cube_estimate_error_m": float(np.linalg.norm(self._cube_estimate.xyz - s.cube_position())),
            "ik_error": float(control.ik_error) if control else 0.0,
            "ik_rejected": bool(control.ik_rejected) if control else False,
            "robot_floor_contact": bool(contacts.robot_floor) if contacts else False,
            "reward_terms": dict(terms),
            "reward": float(reward),
            "reward_type": self.reward_type,
            "coordinate_frame": "base_link",
        }

    # ------------------------------------------------------------------ render
    def render(self) -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        return self.render_view(self.render_camera)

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
