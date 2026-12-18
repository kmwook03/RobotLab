"""AnchoredSAC: BC 항이 actor를 증류된 초기 actor 근처에 묶어 두는지 확인."""

import torch as th

from pick_place.anchored_sac import AnchoredSAC
from pick_place.env import PickPlaceEnv


def _drift(bc_weight: float) -> float:
    env = PickPlaceEnv(observation_mode="student")
    model = AnchoredSAC("MlpPolicy", env, bc_weight=bc_weight, learning_starts=100, batch_size=64,
                        learning_rate=3e-3, ent_coef=0.005, seed=0, device="cpu")
    model.set_anchor()
    model.learn(total_timesteps=400)
    observations = th.as_tensor(model.replay_buffer.observations[:400, 0])
    with th.no_grad():
        current, _, _ = model.actor.get_action_dist_params(observations)
        anchor, _, _ = model.anchor_actor.get_action_dist_params(observations)
    return float(((th.tanh(current) - th.tanh(anchor)) ** 2).mean())


def test_bc_anchor_limits_actor_drift():
    assert _drift(bc_weight=5.0) < 0.5 * _drift(bc_weight=0.0)


def test_anchor_is_not_saved(tmp_path):
    env = PickPlaceEnv(observation_mode="student")
    model = AnchoredSAC("MlpPolicy", env, bc_weight=0.4, device="cpu")
    model.set_anchor()
    model.save(tmp_path / "m")
    from stable_baselines3 import SAC
    loaded = SAC.load(tmp_path / "m", device="cpu")
    assert loaded.bc_weight == 0.4 and not hasattr(loaded, "anchor_actor")
