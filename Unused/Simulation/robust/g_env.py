"""Robust 12 mm scene with training-only physical randomization and rewards."""

from collections import deque
import numpy as np
import mujoco
from trial import Trial
from pick_place.train_million import ProgressTrainingEnv
from pick_place.benchmark import Sensor
from pick_place.sensor_history import Frames, initial_expert

N = 5
PHASES = [2_000_000, 5_000_000, 7_000_000, 9_000_000]


def smooth_bonus(mm):
    return float(
        np.interp(mm, [0, 1, 2, 3, 5, 7, 10, 14], [100, 100, 85, 65, 45, 25, 10, 0])
    )


class Robust(Trial):
    def __init__(self, router, settings, variant, rank):
        super().__init__(router, settings, variant, rank)
        self.bad = deque(maxlen=256)
        self.scene = self.env.scene
        self.floor = self.scene.model.geom_pos[self.scene.floor_geom, 2]
        self.surface = self.scene.surface_z
        self.latency = self.camera.cfg.latency_s
        self.half = self.scene.cube_half.copy()
        self.aabb = self.scene.model.geom_aabb[self.scene.cube_geom].copy()
        self.radius = self.scene.model.geom_rbound[self.scene.cube_geom]
        self.timestep = self.scene.model.opt.timestep
        self.path_weight = [1.0, 1.0, 1.65][variant]
        self.center_weight = [1.0, 1.25, 1.1][variant]

    def delayed(self, *args, **kwargs):
        s = self.scene
        ids = s.actuator_ids
        prev = s.data.ctrl[ids].copy()
        control = self.apply(*args, **kwargs)
        if self.rough:
            goal = s.data.ctrl[ids].copy()
            self.queue.append(goal)
            command = self.queue[0] + self.zero_error
            delta = command - prev
            move = np.sign(delta) * np.maximum(0.0, np.abs(delta) - self.play)
            s.data.ctrl[ids] = prev + (1 - self.lag) * move
            s.model.opt.timestep = self.timestep * (
                1 + self.rng.uniform(-self.jitter, self.jitter)
            )
        return control

    def reset(self, *, seed=None, options=None):
        self.episode += 1
        stage = int(np.searchsorted(PHASES, self.steps * N, side="right"))
        forced = options is not None and "case" in options
        if not forced:
            seed = 211000000 + self.episode * N + self.rank
        self.seed_used = seed
        rng = self.rng = np.random.default_rng(seed + 218)
        level = [0.20, 0.6, 1.0, 1.0, 0.65][stage]
        case = rng.choice(
            3,
            p=[
                [0.65, 0.3, 0.05],
                [0.30, 0.40, 0.30],
                [0.2, 0.25, 0.55],
                [0.20, 0.25, 0.55],
                [0.35, 0.35, 0.30],
            ][stage],
        )
        if forced:
            case = options["case"]
            level = 1.0
        pose = None
        if (
            not forced
            and stage >= 3
            and self.bad
            and rng.random() < (0.42 if stage == 3 else 0.15)
        ):
            pose = self.bad[rng.integers(len(self.bad))].copy()
            pose += rng.normal(0.0, [0.002, 0.003, 0.06])
            pose = np.clip(pose, self.env._spawn_low, self.env._spawn_high)
        self.case = case
        self.rough = case == 2
        intensity = level if self.rough else 0.0
        e, s, p = self.env, self.scene, self.physics
        m = s.model
        m.opt.timestep = self.timestep
        m.actuator_gainprm[:] = self.gain
        m.actuator_biasprm[:] = self.bias
        m.body_mass[p.body] = p.mass
        m.body_inertia[p.body] = p.inertia
        m.geom_friction[:, 0] = p.friction
        self.camera.cfg.latency_s = self.latency + rng.uniform(0, 0.06) * intensity
        e.detector = self.camera if case else self.normal
        self.camera.sensor = Sensor(seed)
        self.camera.start = rng.uniform(1, 10)
        self.camera.end = self.camera.start + rng.uniform(0.08, 0.35) * intensity
        height = rng.uniform(-0.0008, 0.0008) * intensity
        m.geom_pos[s.floor_geom, 2] = self.floor + height
        s.surface_z = e.judge.cfg.surface_z = self.surface + height
        scale = 1 + rng.uniform(-0.018, 0.018) * intensity
        m.geom_size[s.cube_geom] = self.half * scale
        m.geom_aabb[s.cube_geom, 3:] = self.aabb[3:] * scale
        m.geom_rbound[s.cube_geom] = self.radius * scale
        self.lag = rng.uniform(0.04, 0.38, 6) * intensity
        self.play = rng.uniform(0, 0.0008, 6) * intensity
        self.zero_error = rng.uniform(-0.0025, 0.0025, 6) * intensity
        self.jitter = 0.035 * intensity
        ids = s.actuator_ids[1:4]
        gains = 1 - rng.uniform(0.05, 0.60, 3) * intensity
        m.actuator_gainprm[ids, 0] *= gains
        m.actuator_biasprm[ids, 1] *= gains
        if case:
            p.apply(seed)
        if self.rough:
            m.body_mass[p.body] *= rng.uniform(0.9, 1.1)
            m.body_inertia[p.body] *= (
                m.body_mass[p.body] / (p.mass * p.factors(seed)[0]) * scale**2
            )
            m.geom_friction[:, 0] *= rng.uniform(0.88, 1.1)
            # Residual joint tracking error after field calibration, measured in radians.
            self.zero_error[1:3] += rng.uniform(-0.004, 0.004, 2) * level
        mujoco.mj_setConst(m, s.data)
        obs, info = e.reset(
            seed=seed, options={} if pose is None else {"cube_pose": pose}
        )
        delay = int(self.rough and rng.random() < 0.22 * level)
        self.queue = deque([s.data.ctrl[s.actuator_ids].copy()], maxlen=1 + delay)
        self.route = initial_expert(self.router, obs)
        self.frames = Frames(True, self.router["experts"][self.route]["memory"])
        self.potential = ProgressTrainingEnv.potential(e, info)
        self.closed = self.gripped = self.first = False
        self.attempts = 0
        self.awarded = set()
        self.xy_start = self.carry_z = self.landing = None
        self.approach = self.release_dist = self.push_origin = None
        self.last_delta = np.zeros(3)
        self.costs = {}
        self.max_lift = self.max_carry = self.max_lower = 0.0
        self.path_total = 0.0
        self.touch = False
        self.seed_pose = info["start_pose"].copy()
        return self.pack(obs), info

    def once(self, name, value):
        if name in self.awarded:
            return 0.0
        self.awarded.add(name)
        return value

    def charge(self, name, amount, limit):
        previous = self.costs.get(name, 0.0)
        cost = min(limit - previous, max(0.0, amount))
        self.costs[name] = previous + cost
        return cost

    def step(self, action):
        self.steps += 1
        e = self.env
        prev = e.scene.cube_position().copy()
        hand = e.controller.grasp_point().copy()
        obs, _, done, timeout, info = e.step(action)
        end = done or timeout
        j = info["judge"]
        cube = info["cube_position"]
        tip = info["grasp_point"]
        delta = 1000 * (tip - hand)
        distance = 1000 * np.linalg.norm(cube[:2] - e._goal_xyz[:2])
        phi = 0 if end else ProgressTrainingEnv.potential(e, info)
        reward = -0.02 + 0.99 * phi - self.potential
        self.potential = phi
        close = bool(action[3] > 0)
        contact = self.scene.contacts().cube_robot
        grounded = j["bottom_height"] <= 0.002
        if close and not self.closed:
            self.attempts += 1
            self.gripped = False
            self.preclose = 1000 * np.linalg.norm(hand[:2] - prev[:2])
        if self.closed and not close:
            if not self.gripped:
                reward -= 3
            if j["carried"]:
                self.release_dist = 1000 * np.linalg.norm(prev[:2] - e._goal_xyz[:2])
        self.closed = close
        if (
            not close
            and not j["lifted"]
            and tip[2] < 0.043
            and np.linalg.norm(tip[:2] - cube[:2]) < 0.012
        ):
            if self.approach is None:
                self.approach = hand[:2].copy()
            err = 1000 * np.linalg.norm(tip[:2] - self.approach)
            reward -= self.charge("approach", 0.1 * max(0, err - 2), 8)
        if j["grasped"]:
            self.gripped = True
            if self.xy_start is None:
                self.xy_start = prev[:2].copy()
            if close and j["lifted"] and self.attempts == 1 and not self.first:
                self.first = True
                reward += 15 + float(np.interp(self.preclose, [2, 4, 8], [5, 3, 0]))
            if self.carry_z is None:
                lateral = 1000 * np.linalg.norm(cube[:2] - self.xy_start)
                self.max_lift = max(self.max_lift, lateral)
                self.path_total += np.linalg.norm(delta[:2])
                if j["bottom_height"] >= 0.015:
                    self.carry_z = cube[2]
                    reward += self.once("lift", 10 * float(self.max_lift <= 2))
            elif self.landing is None:
                self.max_carry = max(self.max_carry, 1000 * abs(cube[2] - self.carry_z))
                self.path_total += abs(delta[2])
                if distance <= 20:
                    self.landing = cube[:2].copy()
                    reward += self.once("carry", 10 * float(self.max_carry <= 3))
            else:
                self.max_lower = max(
                    self.max_lower, 1000 * np.linalg.norm(cube[:2] - self.landing)
                )
                if grounded:
                    reward += self.once("lower", 10 * float(self.max_lower <= 2))
        else:
            self.xy_start = self.carry_z = self.landing = None
        misalignment = (
            self.max_lift + self.max_carry + self.max_lower + 0.15 * self.path_total
        )
        reward -= self.path_weight * self.charge(
            "drift", 0.30 * misalignment - self.costs.get("drift", 0.0), 15
        )
        if np.dot(delta, self.last_delta) < -1:
            reward -= self.charge("reverse", 0.15, 5)
        self.last_delta = delta
        if info["robot_floor_contact"]:
            reward -= self.charge("floor", 0.18, 15)
        if grounded and (contact or self.touch) and (not j["grasped"] or not close):
            if self.push_origin is None:
                self.push_origin = prev[:2].copy()
            movement = 1000 * np.linalg.norm(cube[:2] - self.push_origin)
            key = "push" if j["lifted"] else "prepush"
            reward -= self.charge(
                key,
                1.6 * (movement - 2) - self.costs.get(key, 0.0),
                50 if j["lifted"] else 20,
            )
        else:
            self.push_origin = None
        if self.release_dist is not None:
            reward -= self.charge(
                "outward",
                1.5 * (distance - self.release_dist) - self.costs.get("outward", 0.0),
                30,
            )
            if contact and not self.touch and not close:
                reward -= self.charge("recontact", 8, 30)
            if j["released"] and j["resting"] and j["in_goal"]:
                reward += self.once("release", 10)
        self.touch = contact
        if end:
            if info["is_success"]:
                reward += 200 + self.center_weight * smooth_bonus(distance)
            else:
                reward -= 30
                self.bad.append(self.seed_pose)
        result = dict(
            is_success=info["is_success"],
            first=self.first,
            mm=float(distance),
            case=int(self.case),
            lift=self.max_lift,
            carry=self.max_carry,
            lower=self.max_lower,
            reason=info["termination_reason"],
            seconds=info["sim_time"],
        )
        return self.pack(obs), float(reward), end, False, result

    def snapshot(self):
        return self.steps, self.episode, list(self.bad)

    def restore(self, snapshot):
        self.steps, self.episode, bad = snapshot
        self.bad = deque(bad, maxlen=256)
