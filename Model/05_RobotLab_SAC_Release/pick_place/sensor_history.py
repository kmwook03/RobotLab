"""Physical observation history and optional episode time for direct SAC actors."""
from collections import deque
from .learned_memory import LearnedMemory
import gymnasium as gym
import numpy as np

LAGS = (0, 1, 3, 7, 15, 31)
HISTORY_SIZE = 26 * len(LAGS)
TIME_SCALES = np.array([60., 200., 600.], dtype=np.float32)


def time_features(step):
    return 2 * np.minimum(np.asarray(step,dtype=np.float32)[...,None] / TIME_SCALES, 1) - 1


class Frames:
    def __init__(self, clock, memory=None):
        self.memory=LearnedMemory(memory) if memory is not None else None
        self.clock=clock
        self.data=deque(maxlen=max(LAGS)+1)
        self.step=0

    def reset(self):
        self.data.clear()
        if self.memory: self.memory.reset()
        self.step=0

    def append(self, obs):
        if self.data:
            self.step+=1
            self.data.append(obs)
        else:
            self.data.extend([obs]*(max(LAGS)+1))
        parts=[self.data[-(lag+1)] for lag in LAGS]
        if self.clock: parts.append(time_features(self.step))
        history=np.concatenate(parts)
        return self.memory.append(history) if self.memory else history


class HistoryActor:
    def __init__(self,model):
        self.model=model
        self.frames=Frames(model.observation_space.shape!=(HISTORY_SIZE,),getattr(model,'memory_weights',None))

    def reset(self):
        self.frames.reset()

    def __call__(self,observation):
        return self.model.predict(self.frames.append(observation),deterministic=True)[0]


class ObservationHistory(gym.Wrapper):
    def __init__(self, env, clock=False, memory=None):
        super().__init__(env)
        self.frames=Frames(clock,memory)
        size=HISTORY_SIZE + (len(TIME_SCALES) if clock else 0) + (12 if memory is not None else 0)
        self.observation_space=gym.spaces.Box(-1.,1.,shape=(size,),dtype=np.float32)

    def reset(self, **kwargs):
        obs,info=self.env.reset(**kwargs)
        self.frames.reset()
        return self.frames.append(obs),info

    def step(self, action):
        obs,reward,done,timeout,info=self.env.step(action)
        return self.frames.append(obs),reward,done,timeout,info

    def __getattr__(self,name):
        if name.startswith('_'): raise AttributeError(name)
        return getattr(self.env,name)
