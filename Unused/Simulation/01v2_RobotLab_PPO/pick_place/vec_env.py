"""Vectorized environment with several environments per worker process (SB3 VecEnv).

SB3 SubprocVecEnv는 환경마다 프로세스를 하나씩 띄운다. 여기서는 CPU 스레드 수만큼만 띄우고 환경을 나눠 담는다.
"""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Optional

import numpy as np
from stable_baselines3.common.vec_env import VecEnv


def shared_context():
    """forkserver가 torch와 장면 모델을 한 번만 불러오고 자식들이 그 메모리를 공유한다."""
    context = mp.get_context("forkserver")
    context.set_forkserver_preload(["pick_place.preload"])
    return context


def release_memory() -> None:
    """모델을 읽을 때 쓰고 남은 힙을 운영체제에 돌려준다."""
    import ctypes
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _worker(connection, kwargs: dict, seeds: list[int]) -> None:
    import signal

    from .env import PickPlaceEnv
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    envs = [PickPlaceEnv(**kwargs) for _ in seeds]
    for env in envs[1:]:
        env._start_pool.share(envs[0]._start_pool)
    release_memory()
    try:
        connection.send((envs[0].observation_space, envs[0].action_space))
        while True:
            command, data = connection.recv()
            if command == "step":
                observations, rewards, dones, infos = [], [], [], []
                for env, action in zip(envs, data):
                    observation, reward, terminated, truncated, info = env.step(action)
                    if terminated or truncated:
                        # PPO가 시간 초과 회차의 가치를 이어 계산할 수 있게 마지막 관측을 넘긴다
                        info = {**info, "terminal_observation": observation,
                                "TimeLimit.truncated": truncated and not terminated}
                        observation, _ = env.reset()
                    observations.append(observation), rewards.append(reward)
                    dones.append(terminated or truncated), infos.append(info)
                connection.send((np.stack(observations), np.asarray(rewards, dtype=np.float32), np.asarray(dones), infos))
            elif command == "reset":
                connection.send(np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]))
            elif command == "schedule":
                for env in envs:
                    env.set_schedule(**data)
                connection.send(None)
            elif command == "close":
                break
    except EOFError:
        pass
    finally:
        connection.close()


class GroupedVecEnv(VecEnv):
    def __init__(self, n_envs: int, workers: int, seed: int, env_kwargs: Optional[dict[str, Any]] = None) -> None:
        if n_envs % workers:
            raise ValueError("n_envs must be a multiple of workers")
        context = shared_context()
        self._per_worker = n_envs // workers
        self._connections, self._processes = [], []
        for w in range(workers):
            parent, child = context.Pipe()
            seeds = [int(seed) * 1_000_003 + w * self._per_worker + i for i in range(self._per_worker)]
            process = context.Process(target=_worker, args=(child, dict(env_kwargs or {}), seeds), daemon=True)
            process.start()
            child.close()
            self._connections.append(parent), self._processes.append(process)
        spaces = [c.recv() for c in self._connections]
        super().__init__(n_envs, *spaces[0])

    def _all(self, command: str, data: list) -> list:
        for connection, item in zip(self._connections, data):
            connection.send((command, item))
        return [c.recv() for c in self._connections]

    def set_schedule(self, **schedule) -> None:
        self._all("schedule", [schedule] * len(self._connections))

    def reset(self):
        return np.concatenate(self._all("reset", [None] * len(self._connections)))

    def step_async(self, actions: np.ndarray) -> None:
        for connection, chunk in zip(self._connections, np.split(actions, len(self._connections))):
            connection.send(("step", chunk))

    def step_wait(self):
        observations, rewards, dones, infos = zip(*[c.recv() for c in self._connections])
        return (np.concatenate(observations), np.concatenate(rewards), np.concatenate(dones),
                [info for group in infos for info in group])

    def close(self) -> None:
        for connection in self._connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()

    # SB3가 요구하는 나머지 인터페이스 (환경 속성 접근은 쓰지 않는다)
    def get_attr(self, attr_name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
