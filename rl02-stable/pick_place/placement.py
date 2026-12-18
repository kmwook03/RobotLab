"""Field-only placement control. All distances in metres, times in seconds."""
import numpy as np


class ClearanceTimeout(RuntimeError):
    """Release completed but the intended camera viewpoint was not reached."""


class Placement:
    def __init__(self):
        self.stage = None
        self.release_time = None
        self.pick = None
        self.lifted = False
        self.filtered = None
        self.reason = "awaiting_pick"

    def command(self, now, action, phase, point, held, opened, goal, scale):
        """Latch only on a release after a measured lift and transport near the goal."""
        if self.stage is None:
            if held and self.pick is None:
                self.pick = point.copy()
            if held and point[2] >= self.pick[2] + .010:
                self.lifted = True
            distance = np.linalg.norm(point[:2] - goal)
            if action[3] > 0:
                if self.lifted and distance < .025 and phase in ("lower", "release"):
                    return self._slow(action, scale, point[2])
                self.filtered = None
                return action
            if not (self.lifted and distance <= .035 and
                    np.linalg.norm(point[:2] - self.pick[:2]) >= .025):
                self.pick = self.filtered = None
                self.lifted = False
                return action
            self.stage = "opening"
            self.release_time = now
            self.started = now

        # Never let the actor close again during release, clearance or verification.
        cmd = np.array([0., 0., 0., -1.])
        if self.stage == "opening":
            if not opened or held:
                if now - self.started > 1.5:
                    raise RuntimeError("placement: gripper did not open")
                return cmd
            self.stage = "rise"
            self.started = now
            self.anchor = point.copy()
        if not opened or held:
            raise RuntimeError("placement: open gripper feedback lost")
        if self.stage == "rise":
            clearance = np.clip(self.anchor[2] + .030, .055, .060)
            if point[2] >= clearance - .002:
                self.stage = "clear_view"
                self.started = now
                self.height = point[2]
            elif now - self.started > 3.0:
                raise ClearanceTimeout(f"placement: vertical clearance not reached (z={point[2]*1000:.1f} mm)")
            else:
                # Bound lateral drift correction and upward speed during withdrawal.
                cmd[:2] = np.clip(self.anchor[:2] - point[:2], -.001, .001) / scale[:2]
                # Do not push farther out to chase a drifting X coordinate at full reach.
                cmd[0] = min(0., cmd[0])
                if point[2] >= .035:
                    cmd[0] = -.0015 / scale[0]
                cmd[2] = min(.006, clearance - point[2]) / scale[2]
        if self.stage == "clear_view":
            # Clear the top camera after vertical withdrawal. Never descend here.
            if point[2] < .035:
                raise RuntimeError("placement: lost vertical clearance")
            dx = goal[0] - .065 - point[0]
            if dx >= -.002:
                self.stage = "verify"
            elif now - self.started > 2.5:
                raise ClearanceTimeout("placement: camera clearance not reached")
            else:
                cmd[0] = max(-.0025, dx) / scale[0]
                cmd[2] = np.clip(self.height - point[2], 0., .004) / scale[2]
        return cmd

    def _slow(self, action, scale, height):
        # Smooth only final approach. Never average grip commands or coast on reversal.
        down = -.002 if height <= .018 else -.006
        delta = np.clip(action[:3] * scale, [-.003, -.003, down], [.003, .003, .006])
        if self.filtered is not None:
            same = self.filtered * delta > 0
            delta = np.where(same, .7 * delta + .3 * self.filtered, delta)
        delta[np.abs(delta) < .0003] = 0.
        delta[2] = max(down, delta[2])
        self.filtered = delta
        return np.r_[delta / scale, action[3]]


class LiftTimeout(RuntimeError):
    """Height deadline expired while the grip estimate was still positive."""


class PickClearance:
    """Optional lab constraints on a closed grasp. Never change the grip decision."""

    def __init__(self):
        self.stage = None
        self.anchor = None
        self.height = None
        self.progress_grace = False
        self.allow_slow_lift = False
        self.stable_lift = False
        self._excursion = None
        self._align_started = None
        self._remaining = []
        self.lift_log = ""

    @property
    def realigning(self):
        return self.stage == "landing" and self._excursion is not None

    def _outside(self, now, distance, threshold):
        """Allow a brief overshoot. Reset only after a 1 mm recovery."""
        if not self.stable_lift:
            return distance > threshold
        if distance <= threshold - .001:
            self._excursion = None
        if self._excursion is None:
            if distance <= threshold:
                return False
            self._excursion = (now, distance)
        start, initial = self._excursion
        return (distance > threshold + .003 or distance > initial + .001
                or now - start >= .35)

    def command(self, now, action, phase, point, held, goal, scale):
        self.lift_log = ""
        if self.stable_lift and self.stage == "landing":
            delta = goal - point[:2]
            distance = float(np.linalg.norm(delta))
            if self._outside(now, distance, .016):
                raise RuntimeError(f"pick: left landing area {distance*1000:.1f} mm")
            if self._excursion is not None:
                if not held:
                    raise RuntimeError("pick: grip lost; transport stopped")
                if point[2] < .025:
                    raise RuntimeError("pick: left landing area too low to realign")
                # Pause descent and release. Correct at most 1 mm per cycle.
                self.lift_log = f"realign_mm={distance*1000:.1f}"
                return np.r_[delta * (.001 / distance) / scale[:2], 0., 1.]
        if action[3] <= 0:
            self._excursion = None
            self.stage = self.anchor = self.height = None
            return action
        if self.stage is None:
            self.stage = "closing"
            self.started = now
            self.anchor = point.copy()

        cmd = action.copy()
        if self.stage == "closing":
            if now - self.started > 1.5:
                raise RuntimeError("pick: no confirmed lift; inspect grasp and load")
            if not held or phase == "close" or action[2] <= 0:
                cmd[:3] = 0
                return cmd
            self._remaining.clear()
            self._align_started = None
            self.stage = "vertical"
            self.started = now
            self.anchor = point.copy()
            self.height = max(.035, point[2] + .025)
            if self.height > .075:
                raise RuntimeError("pick: insufficient vertical workspace")

        if not held:
            raise RuntimeError("pick: grip lost; transport stopped")
        if self.stage == "vertical":
            error = self.anchor[:2] - point[:2]
            drift = float(np.linalg.norm(error))
            if self._outside(now, drift, .012):
                raise RuntimeError(f"pick: excessive lateral drift {drift*1000:.1f} mm "
                                   f"(dx={error[0]*1000:.1f}, dy={error[1]*1000:.1f} mm)")
            elapsed = now - self.started
            gap = max(0., self.height - point[2])
            # Stable compares XY at the same 0.1 mm precision as the field log.
            xy = round(drift * 1000, 1) / 1000 if self.stable_lift else drift
            remaining = float(np.hypot(gap, max(0., xy - .004)))
            # A positive command does not prove motion. Require measured progress
            # toward both clearance constraints over a recent continuous window.
            if self._remaining and now - self._remaining[-1][0] > .15:
                self._remaining.clear()
            self._remaining = [(t, r) for t, r in self._remaining if now - t <= .45]
            self._remaining.append((now, remaining))
            first, initial = self._remaining[0]
            progress = initial - remaining
            self.lift_log = (f"lift_s={elapsed:.2f} z_mm={point[2]*1000:.1f} "
                             f"target_z_mm={self.height*1000:.1f} drift_mm={drift*1000:.1f} "
                             f"progress_mm={progress*1000:.1f}")
            soft, hard = (3., 4.) if self.stable_lift else (2., 3.)
            if self.stable_lift and gap == 0:
                # Height reached. Do not require further vertical progress.
                if self._align_started is None:
                    self._align_started = now
                align_s = now - self._align_started
                self.lift_log += f" align_s={align_s:.2f}"
                if remaining > 0 and align_s > 1.5:
                    raise RuntimeError(f"pick: horizontal alignment timeout {self.lift_log}")
            elif elapsed > soft:
                slow_lift = (self.allow_slow_lift and point[2] - self.anchor[2] >= .010
                             and gap <= .015 and drift <= .004)
                approaching = ((gap <= .008 or slow_lift) and drift <= .008 and now - first >= .25
                               and progress >= .001)
                if (not self.progress_grace or elapsed > hard
                        or (remaining > 0 and not approaching)):
                    raise LiftTimeout(f"pick: lift clearance timeout {self.lift_log}")
            if remaining > 0:
                # Ease off the ascent when XY tracking falls behind.
                correction = .45 * error
                limit = .001 + np.clip((drift - .003) * .4, 0., .002)
                correction = np.clip(correction, -limit, limit)
                if self._excursion is not None:
                    correction *= min(1., .001 / np.linalg.norm(correction))
                    self.lift_log += " drift_grace=True"
                cmd[:2] = correction / scale[:2]
                rate = np.clip((.009 - drift) / .006, 0., 1.)
                cmd[2] = np.clip(cmd[2], .5, 1.) * rate if point[2] < self.height else 0.
                return cmd
            self.stage = "transport"
            self.started = now

        distance = np.linalg.norm(goal - point[:2])
        if not self.stable_lift and self.stage == "landing" and distance > .016:
            raise RuntimeError("pick: left landing area")
        if self.stage == "transport" and distance <= .012:
            self.stage = "landing"
        if self.stage == "transport":
            if now - self.started > 5.:
                raise RuntimeError("pick: no approach to goal")
            # Block a retreat toward the arm and recover altitude before moving on.
            cmd[0] = max(0., cmd[0]) if point[0] < goal[0] else min(0., cmd[0])
            # Use continuous height feedback; slow XY before a low-clearance stop.
            floor = max(.030, self.anchor[2] + .018)
            speed = np.clip((point[2] - floor) / .006, 0., 1.)
            cmd[:2] = np.clip(cmd[:2] * scale[:2], -.0035, .0035) * speed / scale[:2]
            cmd[2] = np.clip((self.height - point[2]) / scale[2], -.25, 1.)
        elif self.stage == "landing" and phase in ("lower", "release") and point[2] < .020:
            cmd[:2] = 0.
        return cmd
