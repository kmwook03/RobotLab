"""Simulation only. No ROS and no changes to the action or success definition."""

import numpy as np
import g_env
from g_env import Robust
from geometry import path_metrics

g_env.N = 1
norm = np.linalg.norm


class Field(Robust):
    def __init__(self, source, key):
        super().__init__(source.sub_router, source.observer_settings, 0, 0)
        self.field = key in ("G13", "G15")
        self.shaped = key in ("G14", "G15")
        # The compiled static world BVH does not follow the randomized floor.
        # Expand only broad-phase bounds. Geometry, forces and judge remain intact.
        m = self.scene.model
        assert m.body_bvhadr[0] == 0 and m.body_bvhnum[0] > 0
        self.world_z = m.bvh_aabb[: m.body_bvhnum[0], 5]
        self.initial_bounds = self.world_z.copy()
        self.raw = self.apply
        self.apply = self.servo

    def reset(self, *, seed=None, options=None):
        forced = options is not None
        if not forced:
            seed = 610000000 + self.episode + 1
            rng = np.random.default_rng(seed)
            case = int(rng.choice(3, p=[0.55, 0.35, 0.10]))
            options = {"case": case}
        self.mode = options.get("mode", "base")
        if not forced and self.field:
            self.mode = rng.choice(["base", "soft", "comp"], p=[0.35, 0.2, 0.45])
        self.last = None
        self.offset = np.zeros(4)
        self.err = 0.0
        obs, info = super().reset(seed=seed, options=options)
        self.world_z[:] = self.initial_bounds + (0.001 if self.rough else 0.0)
        self.factor = 1.0
        if self.mode != "base":
            # Assumed stiffness sweep. Keep gravity and existing force limits.
            self.factor = float(np.random.default_rng(seed + 71).uniform(0.065, 0.25))
            ids = self.scene.actuator_ids[1:3]
            m = self.scene.model
            m.actuator_gainprm[ids, 0] *= self.factor
            m.actuator_biasprm[ids, 1] *= self.factor
        self.start = 1000 * self.scene.cube_position().copy()
        self.goal = 1000 * self.env._goal_xyz[:2]
        self.push = self.low = self.slip = 0.0
        self.path = []
        self.release = None
        self.pinched = False
        self.stable = 0.0
        self.floor_steps = 0
        self.align = None
        return obs, info

    def servo(self, *args, **kwargs):
        result = self.raw(*args, **kwargs)
        s = self.scene
        ids = s.actuator_ids[:4]
        q = s.data.qpos[self.env.controller._ik_qpos]
        cmd = s.data.ctrl[ids].copy()
        if self.last is not None:
            e = self.last - q
            self.err = max(self.err, float(np.max(np.abs(e[1:3]))))
            if self.mode == "comp":
                self.offset = np.clip(self.offset + 0.3 * e, -0.10, 0.10)
                lim = self.env.controller._ik_range
                s.data.ctrl[ids] = np.clip(cmd + self.offset, lim[:, 0], lim[:, 1])
        self.last = cmd
        return result

    def step(self, a):
        p = 1000 * self.scene.cube_position().copy()
        closing = a[3] > 0 and not self.closed
        opening = a[3] <= 0 and self.closed
        obs, r, end, tr, info = super().step(a)
        c = 1000 * self.scene.cube_position().copy()
        j = self.env._judge_result
        dx = float(norm(c[:2] - p[:2]))
        dz = float(c[2] - p[2])
        d = float(norm(p[:2] - self.goal))
        bonus = 0.0
        if not self.pinched:
            moved = float(norm(c[:2] - self.start[:2]))
            cost = lambda x: float(
                np.interp(x, [0, 1, 2, 5, 10, 20, 30], [0, 0, 3, 12, 25, 45, 60])
            )
            bonus -= max(0, cost(moved) - cost(self.push))
            self.push = max(self.push, moved)
            if closing and self.attempts == 1:
                self.stable = float(
                    np.exp(-((self.preclose / 5) ** 2) - (dx / 1.5) ** 2)
                )
        if j.grasped and not self.pinched:
            self.pinched = True
            self.path.append(p)
        if self.first:
            bonus += self.once("stable", 12 * getattr(self, "stable", 0.0))
        if self.pinched:
            self.path.append(c)
            if j.grasped and j.lifted:
                if j.bottom_height < 0.010:
                    self.low += dx
                    bonus -= self.charge("low_xy", 0.9 * dx, 25)
                if self.scene.contacts().cube_floor:
                    self.floor_steps += 1
                bonus -= self.charge("cross", 0.7 * max(0, min(dx, abs(dz)) - 0.15), 25)
                if self.align is None and d < 25 and dz < -0.6 and p[2] > 24:
                    self.align = d
                    bonus += float(
                        20 * np.exp(-((d / 5) ** 2) - (dx / 2) ** 2) - min(15, d)
                    )
            if opening and j.carried and self.release is None:
                self.release = p[:2].copy()
            if self.release is not None:
                self.slip = max(self.slip, float(norm(c[:2] - self.release)))
        if end:
            up, flat, down = (
                path_metrics(self.path, self.goal) if self.path else (100.0,) * 3
            )
            if info["is_success"]:
                bonus += sum(15 / (1 + (v / 6) ** 2) for v in (up, flat, down))
                bonus -= min(25, 2 * max(0, self.slip - 1))
            info.update(
                mode=self.mode,
                kp_ratio=self.factor,
                peak_tracking_rad=self.err,
                push_mm=self.push,
                low_mm=self.low,
                drag_steps=self.floor_steps,
                descent_start_mm=self.align,
                release_shift_mm=self.slip if self.release is not None else None,
                up_mm=up,
                flat_mm=flat,
                down_mm=down,
                attempts=self.attempts,
            )
        return obs, float(r + (bonus if self.shaped else 0)), end, tr, info
