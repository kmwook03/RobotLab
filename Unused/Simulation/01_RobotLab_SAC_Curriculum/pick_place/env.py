"""Gymnasium environment: single-cube pick-and-place.

    reset(seed)  -> 큐브를 X [0.270, 0.330], Y [-0.060, 0.060], yaw [-pi, pi]에 배치 (공식 시작 조건)
                    학습 중에는 set_curriculum()으로 정한 비율에 따라 커리큘럼 시작 상태를 쓸 수 있다.
    step(action) -> 정책이 낸 5차원 행동(EE xyz·yaw 이동, 그리퍼 개폐)을 IK로 추종
                 -> frame_skip 만큼 물리 계산 -> 큐브 인식(perception) 갱신 -> judge 판정 -> reward / observation

관측 모드
    student : perception 추정값과 서보·기구학 값만 (실물과 같은 정보, 배포용)
    teacher : student + 특권 정보 (시뮬레이션 학습 전용, observation.py 참고)
판정·보상은 실제 상태를 쓴다.

종료: judge.success 또는 judge.failure -> terminated, 물리 시간 제한 -> truncated.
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
from .curriculum import STAGES, StartState, StartStateGenerator
from .judge import JudgeConfig, JudgeResult, JudgeSnapshot, PickPlaceJudge
from .observation import ACTION_SIZE, OBSERVATION_MODES, ObservationBuilder, StudentHistory
from .perception import CubeEstimate, CubeTracker, PerceptionConfig, SimTopCameraDetector
from .reward import make_reward
from .scene import GRIPPER, WRIST_ROLL, ContactSummary, Scene, project_directory


def load_config(path: Optional[str | Path] = None) -> dict:
    path = Path(path or project_directory() / "config.yaml")
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        config_path: Optional[str | Path] = None,
        reward_type: Optional[str] = None,
        observation_mode: str = "student",
        randomize: bool = False,
        render_mode: Optional[str] = None,
        render_camera: str = "demo_view",
        render_size: tuple[int, int] = (960, 720),
        student_history: int = 1,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        if observation_mode not in OBSERVATION_MODES:
            raise ValueError(f"observation_mode must be one of {OBSERVATION_MODES}")
        self.full_config = load_config(config_path)
        task = self.full_config["task"]
        self.task_config = task
        self.environment_version = ENVIRONMENT_VERSION
        self.observation_mode = observation_mode
        self.randomize = bool(randomize)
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
        self._reward = make_reward(self.reward_type, float(self.full_config["training"]["gamma"]),
                                   float(task["judge"]["hold_time_s"]))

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
        self._student_history = StudentHistory(student_history)
        self.observation_space = ObservationBuilder.space(observation_mode, student_history)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACTION_SIZE,), dtype=np.float32)

        # Curriculum (training only; default = official start condition only)
        self._start_generator = StartStateGenerator(self)
        self._stage_probabilities: dict[str, float] = {"full": 1.0}
        self._time_limits = {k: float(v) for k, v in task["curriculum"]["time_limit_s"].items()}
        self._hold_times = {k: float(v) for k, v in task["curriculum"]["hold_time_s"].items()}
        self._stage = "full"

        # Domain randomization (training only)
        m = self.scene.model
        self._randomization = task["randomization"]
        self._randomization_rng = np.random.default_rng()
        self._nominal = {
            "mass": float(m.body_mass[self.scene.cube_body]),
            "inertia": m.body_inertia[self.scene.cube_body].copy(),
            "friction": m.geom_friction[:, 0].copy(),
            "gain": m.actuator_gainprm[self.scene.actuator_ids, 0].copy(),
            "bias": m.actuator_biasprm[self.scene.actuator_ids, 1].copy(),
        }
        self._joint_obs_bias = np.zeros(6)
        self._action_delay = False
        self._pending_action = np.zeros(ACTION_SIZE)
        self._randomization_sample: dict[str, float] = {}

        self._previous_action = np.zeros(ACTION_SIZE, dtype=np.float64)
        self._elapsed_steps = 0
        self._start_pose = np.zeros(3)
        self._judge_result = JudgeResult()
        self._contacts = ContactSummary()
        self._renderer: Optional[mujoco.Renderer] = None

    @property
    def student_history(self) -> int:
        return self._student_history.length

    def set_observation_mode(self, mode: str, student_history: Optional[int] = None) -> None:
        """Switch student/teacher observation and the student history length (평가 도구가 불러온 정책에 맞출 때).

        history를 바꾸면 다음 reset부터 적용된다."""
        if student_history is not None and int(student_history) != self.student_history:
            self._student_history = StudentHistory(student_history)
        self.observation_space = ObservationBuilder.space(mode, self.student_history)
        self.observation_mode = mode

    # ------------------------------------------------------------------ curriculum API
    def set_curriculum(self, probabilities: dict[str, float]) -> None:
        """Stage sampling probabilities for subsequent resets (called from train.py via env_method)."""
        unknown = set(probabilities) - set(STAGES)
        total = float(sum(probabilities.values()))
        if unknown or total <= 0 or any(p < 0 for p in probabilities.values()):
            raise ValueError(f"invalid curriculum probabilities {probabilities}")
        self._stage_probabilities = {k: float(v) / total for k, v in probabilities.items() if v > 0}

    def _sample_stage(self) -> str:
        if self._stage_probabilities == {"full": 1.0}:
            return "full"           # 난수를 쓰지 않아 공식 평가 Seed의 배치가 01과 같다
        names = list(self._stage_probabilities)
        return str(self.np_random.choice(names, p=[self._stage_probabilities[n] for n in names]))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict[str, Any]] = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        options = options or {}
        s = self.scene
        # 물리 무작위화를 시작 상태를 만들기 전에 적용한다: 쥔 상태의 검증(접촉·부하 추정)이 이 회차의 질량·마찰·
        # 서보 게인에서 이루어지도록. 별도 난수열을 써서 큐브 배치는 무작위화 여부와 관계없이 같은 Seed면 같다.
        if seed is not None:
            self._randomization_rng = np.random.default_rng([int(seed), 0x5EED])
        self._apply_randomization()
        stage = options.get("start_stage") or self._sample_stage()
        start: Optional[StartState] = None
        if stage != "full":
            start = self._start_generator.generate(stage, self.np_random)
            if start is None:
                stage = "full"
        attempt = 0
        if start is None:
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
            self.controller.reset(self._ready_qpos)
            self._start_pose = pose.copy()
        else:
            held = start.held
            self.controller.reset(s.joint_positions(), closed=held, grasped=held)
            position = s.cube_position()
            self._start_pose = np.array([position[0], position[1], s.cube_yaw()])

        self._stage = stage
        s.data.time = 0.0
        time_limit = None if stage == "full" else self._time_limits[stage]
        hold_time = None if stage == "full" else self._hold_times[stage]
        self.judge.reset(time_limit=time_limit, hold_time=hold_time)
        if hasattr(self._reward, "hold_time_s"):         # potential의 유지 시간 항도 같은 기준으로
            self._reward.hold_time_s = self.judge.cfg.hold_time if hold_time is None else hold_time
        if start is not None:
            self.judge.preset(lifted=start.lifted, carried=start.carried)
        self._contacts = s.contacts()
        self._judge_result = self.judge.update(self._snapshot(self._contacts))

        first_detection = self.detector.reset(self.np_random)
        if start is not None and start.held:
            xyz = np.array([*first_detection.xy, s.cube_position()[2]])
            self._cube_estimate = self.tracker.reset_held(xyz, first_detection.yaw,
                                                          self.controller.grasp_point(), 0.0)
        else:
            self._cube_estimate = self.tracker.reset(first_detection)
        if self.perception_config.mode == "ideal":
            self._cube_estimate = self._true_cube_estimate()

        self._previous_action[:] = 0.0
        if start is not None and start.held:
            self._previous_action[4] = 1.0
        self._pending_action = self._previous_action.copy()
        self._elapsed_steps = 0
        self._reset_attempts = attempt
        self._reward.reset(self._reward_step(self._positions(), self._positions(), self._previous_action,
                                             self._previous_action, self._judge_result, self._contacts, None))
        info = self._info({}, 0.0, None)
        return self._observation(reset=True), info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (ACTION_SIZE,):
            raise ValueError(f"action must have shape ({ACTION_SIZE},), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("action contains NaN or infinity")
        action = np.clip(action, -1.0, 1.0)
        s = self.scene

        executed = action
        if self._action_delay:                      # 실물 통신·서보 지연 모사: 직전 step의 행동이 적용됨
            executed, self._pending_action = self._pending_action, action.copy()

        before = self._positions()
        control = self.controller.apply(executed)
        for _ in range(self._frame_skip):
            mujoco.mj_step(s.model, s.data)
        mujoco.mj_forward(s.model, s.data)
        self._elapsed_steps += 1
        self.controller.update_grasp_estimate()
        self._update_cube_estimate()

        self._contacts = s.contacts()
        result = self.judge.update(self._snapshot(self._contacts))
        self._judge_result = result
        terminated = bool(result.success or result.failure)
        truncated = bool(result.timeout)

        reward, terms = self._reward(self._reward_step(before, self._positions(), action, self._previous_action,
                                                       result, self._contacts, control))
        self._previous_action = action.copy()
        return self._observation(), float(reward), terminated, truncated, self._info(terms, reward, control)

    # ------------------------------------------------------------------ randomization
    def _apply_randomization(self) -> None:
        m, s, nominal = self.scene.model, self.scene, self._nominal
        self._joint_obs_bias = np.zeros(6)
        self._action_delay = False
        self._randomization_sample = {}
        if not self.randomize:
            return
        r, rng = self._randomization, self._randomization_rng
        mass = float(rng.uniform(*r["cube_mass_scale"]))
        friction = float(rng.uniform(*r["friction_scale"]))
        gain = float(rng.uniform(*r["actuator_gain_scale"]))
        m.body_mass[s.cube_body] = nominal["mass"] * mass
        m.body_inertia[s.cube_body] = nominal["inertia"] * mass
        m.geom_friction[:, 0] = nominal["friction"] * friction
        m.actuator_gainprm[s.actuator_ids, 0] = nominal["gain"] * gain
        m.actuator_biasprm[s.actuator_ids, 1] = nominal["bias"] * gain
        # mj_setConst는 data를 작업 공간으로 쓰며 qpos를 qpos0(기본 자세, 큐브 (0.30, 0))로 덮어쓴다.
        # 이미 만든 시작 상태를 지키기 위해 상태를 저장했다가 되돌린다.
        d = s.data
        saved = {name: getattr(d, name).copy() for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")}
        time = float(d.time)
        mujoco.mj_setConst(m, d)
        for name, value in saved.items():
            getattr(d, name)[:] = value
        d.time = time
        mujoco.mj_forward(m, d)
        self._joint_obs_bias = rng.normal(0.0, float(r["joint_obs_bias_rad"]), 6)
        self._action_delay = bool(rng.random() < float(r["action_delay_prob"]))
        self._randomization_sample = {"cube_mass_scale": mass, "friction_scale": friction,
                                      "actuator_gain_scale": gain, "action_delay": float(self._action_delay)}

    def _observed_joints(self) -> np.ndarray:
        q = self.scene.joint_positions()
        if self.randomize:
            q = q + self._joint_obs_bias + self.np_random.normal(
                0.0, float(self._randomization["joint_obs_noise_rad"]), 6)
        return q

    # ------------------------------------------------------------------ helpers
    def observed_cube_yaw(self) -> float:
        """정책이 아는 큐브 yaw (perception 추정값)."""
        return self._cube_estimate.yaw

    def cube_estimate(self) -> CubeEstimate:
        """정책이 아는 큐브 상태 (scripted 검증 정책도 이것만 쓴다)."""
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

    def _reward_step(self, before, after, action, previous_action, result: JudgeResult,
                     contacts: ContactSummary, control) -> dict:
        return {
            "before": before,
            "after": after,
            "action": np.asarray(action, dtype=np.float64).copy(),
            "previous_action": np.asarray(previous_action, dtype=np.float64).copy(),
            "judge": result.as_dict(),
            "cube_yaw": self.scene.cube_yaw(),
            "jaw_heading": self.controller.jaw_heading(),
            "jaw_closing_z": float(self.controller.jaw_closing_axis()[2]),
            "robot_floor_contact": contacts.robot_floor,
            "cube_floor_force": float(contacts.cube_floor_force),
            "robot_floor_force": float(contacts.robot_floor_force),
            "ik_rejected": bool(control.ik_rejected) if control is not None else False,
        }

    def _snapshot(self, contacts: Optional[ContactSummary] = None) -> JudgeSnapshot:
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

    def student_observation(self) -> np.ndarray:
        c = self.controller
        return self._observation_builder.build_student(
            joint_qpos=self._observed_joints(),
            grasp_point=c.grasp_point(),
            jaw_heading=c.jaw_heading(),
            gripper_opening=c.gripper_opening(),
            cube_xyz=self._cube_estimate.xyz,
            cube_yaw=self._cube_estimate.yaw,
            cube_estimate_age=self._cube_estimate.age,
            grasp_estimate=c.grasp_estimate(),
            previous_action=self._previous_action,
        )

    def privileged_observation(self) -> np.ndarray:
        s, c, r = self.scene, self.controller, self._judge_result
        velocity = s.base_rotation().T @ s.data.qvel[s.cube_dof:s.cube_dof + 3]
        return self._observation_builder.build_privileged(
            grasp_point=c.grasp_point(),
            jaw_heading=c.jaw_heading(),
            true_cube_xyz=s.cube_position(),
            true_cube_yaw=s.cube_yaw(),
            true_cube_velocity=velocity,
            cube_pinched=self._contacts.cube_pinched,
            cube_on_floor=self._contacts.cube_floor,
            lifted=r.lifted,
            carried=r.carried,
            bottom_height=r.bottom_height,
        )

    def teacher_observation(self, student: Optional[np.ndarray] = None) -> np.ndarray:
        student = self.student_observation() if student is None else student
        return np.concatenate((student, self.privileged_observation())).astype(np.float32)

    def _observation(self, reset: bool = False) -> np.ndarray:
        student = self.student_observation()
        self._last_student_observation = student
        history = self._student_history
        self._last_student_stack = history.reset(student) if reset else history.push(student)
        if self.observation_mode == "student":
            return self._last_student_stack
        if self.observation_mode == "asymmetric":     # [학생 이력 | 특권]: 끝의 45개가 선생 관측과 같다
            return np.concatenate((self._last_student_stack, self.privileged_observation())).astype(np.float32)
        return self.teacher_observation(student)

    def judge_state(self):
        """현재(마지막 step 이후) 판정 상태 JudgeResult. DAgger가 구간별 가중치를 정할 때 쓴다."""
        return self._judge_result

    def last_observations(self) -> dict[str, np.ndarray]:
        """Both views of the most recent observation (DAgger: student acts, teacher labels).

        student는 학생 정책의 입력(이력 포함), teacher는 현재 학생 관측 + 특권 정보다."""
        student = self._last_student_observation
        return {"student": self._last_student_stack, "teacher": self.teacher_observation(student)}

    def _info(self, terms: dict, reward: float, control) -> dict[str, Any]:
        s, c, r = self.scene, self.controller, self._judge_result
        return {
            "environment_version": self.environment_version,
            "is_success": bool(r.success),
            "is_failure": bool(r.failure),
            "termination_reason": r.reason,
            "stage": int(r.stage),
            "start_stage": self._stage,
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
            "robot_floor_contact": bool(self._contacts.robot_floor),
            "cube_floor_force_n": float(self._contacts.cube_floor_force),
            "robot_floor_force_n": float(self._contacts.robot_floor_force),
            "cube_sink_m": float(max(s.surface_z - s.cube_corners()[:, 2].min(), 0.0)),
            "randomization": dict(self._randomization_sample),
            "reward_terms": dict(terms),
            "reward": float(reward),
            "reward_type": self.reward_type,
            "observation_mode": self.observation_mode,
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
