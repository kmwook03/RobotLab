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
        self.height_adapter = memory.get("height_adapter_mm") if memory is not None else None
        self.clock=clock
        self.data=deque(maxlen=max(LAGS)+1)
        self.step=0

    def reset(self):
        self.data.clear()
        if self.memory: self.memory.reset()
        self.step=0

    def append(self, obs):
        if self.height_adapter is not None:
            # The 12..80 mm controller supplies heights in [-1, 1]. Map only
            # the policy inputs into its learned height coordinates.
            obs = obs.copy()
            hand = 46.0 + 34.0 * obs[8]
            separation = 100.0 * obs[17]
            cube = hand + separation
            low, high, held_cube = self.height_adapter
            fraction = np.clip((hand - 12.0) / 36.0, 0.0, 1.0)
            hand -= (1.0 - fraction) * low + fraction * high
            if obs[21] > 0:
                cube -= held_cube
            obs[8] = np.clip((hand - 40.0) / 40.0, -1., 1.)
            obs[12] = np.clip((cube - 40.0) / 40.0, -1., 1.)
            obs[17] = np.clip((cube - hand) / 100.0, -1., 1.)
        if self.data:
            self.step+=1
            self.data.append(obs)
        else:
            self.data.extend([obs]*(max(LAGS)+1))
        parts=[self.data[-(lag+1)] for lag in LAGS]
        if self.clock: parts.append(time_features(self.step))
        history=np.concatenate(parts)
        return self.memory.append(history) if self.memory else history


def initial_expert(router, observation):
    """Select SAC weights once using the first measured cube position and orientation."""
    features = observation[[10, 11, 13, 14]]
    scores = router["prior"].copy()
    for columns, limits, left, right, predictions in router["trees"]:
        node = 0
        while left[node] != -1:
            node = left[node] if features[columns[node]] <= limits[node] else right[node]
        scores += predictions[node]
    return int(np.argmax(scores))


class HistoryActor:
    def __init__(self,model):
        self.model=model
        self.router = getattr(model, "sub_router", None)
        self.pending_route = self.router is not None
        self.frames=Frames(model.observation_space.shape!=(HISTORY_SIZE,),getattr(model,'memory_weights',None))

    def reset(self):
        self.pending_route = self.router is not None
        self.frames.reset()

    def __call__(self,observation):
        if self.pending_route:
            expert = self.router["experts"][initial_expert(self.router, observation)]
            self.model.actor.load_state_dict(expert["actor"], strict=False)
            self.frames = Frames(self.frames.clock, expert["memory"])
            self.pending_route = False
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
