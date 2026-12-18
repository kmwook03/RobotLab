import gymnasium as gym
import numpy as np
from z12_candidate.setup_env import environment
from pick_place.benchmark import CombinedDetector, CombinedPhysics
from pick_place.fused_tracker import configure_observer


class Camera(CombinedDetector):
    def _capture(self, now):
        detection = super()._capture(now)
        if self.start <= now < self.end:
            return None
        return detection


class Trial(gym.Wrapper):
    def __init__(self, router, settings, variant, rank):
        super().__init__(environment())
        configure_observer(self.env, settings)
        self.router = router
        self.variant = variant
        self.rank = rank
        self.steps = 0
        self.episode = 0
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (172,), dtype=np.float32)
        s = self.env.scene
        self.physics = CombinedPhysics(s.model, s.data, s.cube_body)
        self.camera = Camera(s, self.env.perception_config)
        self.normal = self.env.detector
        self.gain = s.model.actuator_gainprm.copy()
        self.bias = s.model.actuator_biasprm.copy()
        self.apply = self.env.controller.apply
        self.env.controller.apply = self.delayed

    def delayed(self, *args, **kwargs):
        s = self.env.scene
        ids = s.actuator_ids[:4]
        old = s.data.ctrl[ids].copy()
        result = self.apply(*args, **kwargs)
        s.data.ctrl[ids] += self.lag * (old - s.data.ctrl[ids])
        return result

    def pack(self, obs):
        return np.append(self.frames.append(obs), np.float32(self.route / 8))
