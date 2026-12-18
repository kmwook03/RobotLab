"""One optional retry after an empty pick. No inferred cube coordinates for restart."""
import numpy as np

from .placement import Placement
from .scene import GRIPPER


class RetryWindow:
    def __init__(self, started, spawn):
        self.started = started
        self.bounds = np.array([spawn["x"], spawn["y"]])
        self.samples = []

    def observe(self, now, detection):
        if detection is None or not self.started < detection.time <= now or now - detection.time > .25:
            return False
        if self.samples and detection.time <= self.samples[-1].time:
            return False
        xy = detection.xy
        if not np.all((self.bounds[:, 0] <= xy) & (xy <= self.bounds[:, 1])):
            self.samples.clear()
            return False
        if self.samples and (detection.time - self.samples[-1].time > .25 or
                             np.linalg.norm(xy - self.samples[0].xy) > .005):
            self.samples.clear()
        self.samples.append(detection)
        return len(self.samples) >= 3 and detection.time - self.samples[0].time >= .10


def empty_pick(runtime, q, load):
    c = runtime.controller
    return (runtime.placement.stage is None and runtime.pick.stage in ("closing", "vertical")
            and c.close_command and abs(c.gripper_ctrl - c.cfg.gripper_closed_rad) < .001
            and abs(q[GRIPPER] - c.cfg.gripper_closed_rad) <= .02 and abs(load) <= .50)


class Withdrawal:
    """Use the usual opening and clearance controller outside the actor episode."""
    def __init__(self, now, reason):
        self.reason = reason
        self.started = now
        self.motion = Placement()
        self.motion.stage = "opening"
        self.motion.started = now
        self.confirming = reason == "empty_pick"
        self.stamps = set()

    def step(self, rt, now, q, load, stamp):
        c, s = rt.controller, rt.scene
        rt._set_joints(q)
        if self.confirming:
            if not empty_pick(rt, q, load):
                raise RuntimeError("uncertain grasp, automatic recovery cancelled")
            self.stamps.add(stamp)
            if now - self.started > .4:
                raise RuntimeError("empty pick feedback timeout")
            if len(self.stamps) < 3 or now - self.started < .10:
                return q.copy()
            s.data.ctrl[s.actuator_ids] = q
            self.confirming = False
            self.motion.started = now
        if self.motion.stage == "opening" and not self.stamps:
            if q[GRIPPER] < rt.gripper_open - .05 or abs(load) > .6:
                raise RuntimeError("withdrawal requires open empty gripper")
        opened = q[GRIPPER] >= rt.gripper_open - .05 and not c.close_command
        if opened and abs(load) > .6:
            if self.motion.stage != "opening" or now - self.motion.started > 1.5:
                raise RuntimeError("withdrawal gripper load not settled")
            opened = False
        cmd = self.motion.command(now, np.array([0., 0., 0., -1.]), "recover",
                                  c.grasp_point(), False, opened, rt.goal_center,
                                  np.asarray(c.cfg.action_scale_m))
        info = c.apply(cmd, 0., hold_arm=self.motion.stage in ("opening", "verify"),
                       lock_roll=True, tilt_mode="off")
        if info.ik_rejected:
            raise RuntimeError("withdrawal IK rejected")
        return s.data.ctrl[s.actuator_ids].copy()
