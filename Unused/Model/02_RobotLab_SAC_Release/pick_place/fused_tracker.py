"""Fuse time-stamped camera detections and measured gripper positions in base_link."""
from collections import deque
import numpy as np
from .perception import CubeEstimate,CubeTracker


class FusedCubeTracker(CubeTracker):
    def __init__(self,surface_z,half_size,free_gain=.45,held_gain=.55):
        self.history=deque(maxlen=24)
        self.free_gain=free_gain
        self.held_gain=held_gain
        super().__init__(surface_z,half_size)

    def reset(self,detection):
        self.history.clear()
        self.switch_time=float(detection.time)
        return super().reset(detection)

    def update(self,now,detection,held,grasp_point):
        point=np.asarray(grasp_point,dtype=np.float64)
        self.history.append((now,point.copy()))
        if held!=self._held:
            self.switch_time=now
            if held:self._offset=self._xyz-point
            else:self._xyz[2]=self.rest_z
        if held:self._xyz=point+self._offset
        if detection is not None:
            self._last_detection_time=max(self._last_detection_time,float(detection.time))
            if detection.time>=self.switch_time:
                if held:
                    # At image capture the hand was at an earlier position. Correct
                    # its cube offset using only detections captured during this grasp.
                    times=[t for t,_ in self.history]
                    points=np.array([q[:2] for _,q in self.history])
                    at_capture=np.array([np.interp(detection.time,times,points[:,j]) for j in range(2)])
                    error=detection.xy-at_capture-self._offset[:2]
                    self._offset[:2]+=self.held_gain*np.clip(error,-.015,.015)
                    self._xyz=point+self._offset
                else:
                    error=detection.xy-self._xyz[:2]
                    gain=.85 if np.linalg.norm(error)>.012 else self.free_gain
                    self._xyz[:2]+=gain*error
                    angle=np.angle(np.exp(4j*(detection.yaw-self._yaw)))/4
                    self._yaw+=gain*angle
        self._held=bool(held)
        self.estimate=CubeEstimate(self._xyz.copy(),self._yaw,detection is not None,
                                   self._held,max(0.,float(now)-self._last_detection_time))
        return self.estimate


def configure_observer(env,settings):
    if settings is not None:
        raw=env.unwrapped
        raw.tracker=FusedCubeTracker(raw.scene.surface_z,float(raw.scene.cube_half[2]),**settings)
