"""Field-only placement control. All distances in metres, times in seconds."""
import numpy as np


class Placement:
    def __init__(self):
        self.stage = None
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
            elif now - self.started > 2.0:
                raise RuntimeError("placement: vertical clearance not reached")
            else:
                # Bound lateral drift correction and upward speed during withdrawal.
                cmd[:2] = np.clip(self.anchor[:2] - point[:2], -.001, .001) / scale[:2]
                cmd[2] = min(.003, clearance - point[2]) / scale[2]
        if self.stage == "clear_view":
            # Clear the top camera after vertical withdrawal. Never descend here.
            if point[2] < .035:
                raise RuntimeError("placement: lost vertical clearance")
            dx = goal[0] - .065 - point[0]
            if dx >= -.002:
                self.stage = "verify"
            elif now - self.started > 2.5:
                raise RuntimeError("placement: camera clearance not reached")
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
