"""RL controller from scratch: linear function-approximation Q-learning.

Q(s, a) = phi(s) . W[:, a], where phi is a hand-designed feature vector
(continuous normalised estimates, one-hot bins, and a few physically
meaningful ratios such as current force over estimated required force).
Actions are the 5 grasp strategies x 8 target-force levels = 40 commands,
available at every step, so the agent learns both which grasp to choose and
how to react to measured slip by ramping force up (or backing off to avoid
crushing a fragile object).

Training is semi-gradient Q-learning with Watkins-style eligibility traces
(Q(lambda)), epsilon-greedy exploration with exponential decay, and a
decaying step size.  Pure NumPy; no RL library.
"""
from __future__ import annotations

import math

import numpy as np

from .environment import N_ACTIONS, GraspEnvironment, action_to_command
from .hand import GRAVITY, STRATEGIES, contact_quality
from .objects import SHAPES, sample_object

_PHASES = ("close", "lift", "hold")


def _one_hot(index: int, size: int, scale: float = 0.7) -> list[float]:
    vec = [0.0] * size
    if 0 <= index < size:
        vec[index] = scale
    return vec


def _bin(value: float, edges: tuple[float, ...]) -> int:
    return int(np.searchsorted(edges, value))


def encode_observation(obs: dict) -> np.ndarray:
    mass = max(obs["mass_est"], 1e-3)
    mu = max(obs["friction_est"], 0.03)
    crush = max(obs["crush_est"], 0.5)
    size = obs["size"]
    force = obs["current_force"]
    strategy_idx = obs["current_strategy"]

    # Estimated required force under the current (or default power) grasp.
    ref = STRATEGIES[strategy_idx if strategy_idx >= 0 else 0]
    q = contact_quality(ref, obs["shape"], size)
    req_est = mass * GRAVITY / (mu * ref.contacts * q)
    force_ratio = min(force / max(req_est, 1e-6), 2.5) if force > 0 else 0.0
    safety_ratio = min(force / crush, 2.5)

    features: list[float] = [
        1.0,                                        # bias
        math.log(mass) / 2.0,
        mu * 2.0 - 0.6,
        math.log(crush) / 3.0,
        size * 10.0 - 0.7,
        min(obs["slip_meas"], 0.5) * 3.0,
        force / 10.0,
        obs["step"] / 10.0,
        force_ratio / 1.5,
        safety_ratio / 1.5,
        math.log(max(req_est, 1e-3)) / 2.0,
        obs["contact_quality"],
        1.0 if crush < 12 else 0.0,                 # looks fragile
        1.0 if mass > 0.8 else 0.0,                 # looks heavy
        1.0 if mu < 0.30 else 0.0,                  # looks slippery
        1.0 if size < 0.045 else 0.0,               # looks small
        (math.log(mass) / 2.0) * (0.6 - mu),        # heavy-and-slippery
    ]
    features += _one_hot(SHAPES.index(obs["shape"]), len(SHAPES))
    features += _one_hot(_PHASES.index(obs["phase"]), len(_PHASES))
    features += _one_hot(_bin(mass, (0.12, 0.30, 0.55, 0.95)), 5)
    features += _one_hot(_bin(mu, (0.22, 0.38, 0.55)), 4)
    features += _one_hot(_bin(crush, (9.0, 16.0, 32.0)), 4)
    features += _one_hot(_bin(size, (0.045, 0.065, 0.090)), 4)
    features += _one_hot(_bin(obs["slip_meas"], (0.04, 0.15)), 3)
    features += _one_hot(_bin(force, (0.1, 4.0, 8.5)), 4)
    features += _one_hot(strategy_idx + 1, len(STRATEGIES) + 1)
    return np.asarray(features, dtype=np.float64)


FEATURE_DIM = len(encode_observation({
    "mass_est": 0.3, "friction_est": 0.4, "crush_est": 10.0, "size": 0.06,
    "shape": "sphere", "phase": "close", "step": 0, "slip_meas": 0.0,
    "current_force": 0.0, "current_strategy": -1, "contact_quality": 0.0,
}))


class LinearQAgent:
    def __init__(self, seed: int = 0, gamma: float = 0.97,
                 trace_decay: float = 0.8):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, 0.01, size=(FEATURE_DIM, N_ACTIONS))
        self.gamma = gamma
        self.trace_decay = trace_decay
        self.episodes_trained = 0

    def q_values(self, obs: dict) -> np.ndarray:
        return encode_observation(obs) @ self.W

    def greedy_action(self, obs: dict) -> int:
        return int(np.argmax(self.q_values(obs)))

    def act(self, obs: dict, rng: np.random.Generator,
            epsilon: float) -> tuple[int, bool]:
        if rng.random() < epsilon:
            return int(rng.integers(N_ACTIONS)), True
        return self.greedy_action(obs), False


def train_agent(episodes: int = 30000, seed: int = 7,
                randomised: bool = True,
                eval_every: int = 2500,
                eval_fn=None) -> tuple[LinearQAgent, list[dict]]:
    """Train one agent.  ``eval_fn(agent) -> success_rate`` is called
    periodically (including before training) to build the learning curve."""
    rng = np.random.default_rng(seed)
    agent = LinearQAgent(seed=seed)
    env = GraspEnvironment(randomised=randomised)
    curve: list[dict] = []
    if eval_fn is not None:
        curve.append({"episode": 0, "val_success": float(eval_fn(agent))})

    for ep in range(1, episodes + 1):
        epsilon = max(0.04, math.exp(-ep / (episodes * 0.28)))
        alpha = 0.030 / (1.0 + ep / 18000.0)
        obj = sample_object(rng, randomised=randomised)
        obs = env.reset(obj, rng)
        traces = np.zeros_like(agent.W)
        action, explored = agent.act(obs, rng, epsilon)
        done = False
        while not done:
            phi = encode_observation(obs)
            strategy_idx, target = action_to_command(action)
            next_obs, reward, done, _ = env.step(strategy_idx, target)
            q = float(phi @ agent.W[:, action])
            if done:
                target_q = reward
                next_action, next_explored = action, False
            else:
                next_action, next_explored = agent.act(next_obs, rng, epsilon)
                target_q = reward + agent.gamma * float(
                    np.max(encode_observation(next_obs) @ agent.W))
            delta = float(np.clip(target_q - q, -25.0, 25.0))
            if explored:
                traces[:] = 0.0  # Watkins Q(lambda): cut traces on explore
            traces[:, action] += phi
            agent.W += alpha * delta * traces
            traces *= agent.gamma * agent.trace_decay
            obs, action, explored = next_obs, next_action, next_explored
        agent.episodes_trained = ep
        if eval_fn is not None and ep % eval_every == 0:
            curve.append({"episode": ep,
                          "val_success": float(eval_fn(agent))})
    return agent, curve
