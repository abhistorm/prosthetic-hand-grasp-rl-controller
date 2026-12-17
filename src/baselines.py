"""Non-learning baseline controllers.

Every policy exposes ``reset(rng)`` (called once per episode) and
``command(obs) -> (strategy_idx, target_force)``.
"""
from __future__ import annotations

import numpy as np

from .agent import LinearQAgent
from .environment import action_to_command
from .hand import FORCE_LEVELS, GRAVITY, STRATEGIES


class AgentPolicy:
    """Greedy policy of a trained LinearQAgent."""

    def __init__(self, agent: LinearQAgent):
        self.agent = agent

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def command(self, obs: dict) -> tuple[int, float]:
        return action_to_command(self.agent.greedy_action(obs))


class FixedForcePolicy:
    """One grasp (power) and one force for every object, open loop."""

    def __init__(self, force: float = 9.0, strategy_idx: int = 0):
        self.force = force
        self.strategy_idx = strategy_idx

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def command(self, obs: dict) -> tuple[int, float]:
        return self.strategy_idx, self.force


class RandomPolicy:
    """Random strategy and force level, fixed for the whole episode."""

    def __init__(self):
        self.choice = (0, FORCE_LEVELS[0])

    def reset(self, rng: np.random.Generator) -> None:
        self.choice = (int(rng.integers(len(STRATEGIES))),
                       float(FORCE_LEVELS[rng.integers(len(FORCE_LEVELS))]))

    def command(self, obs: dict) -> tuple[int, float]:
        return self.choice


class PhysicsHeuristicPolicy:
    """Open-loop formula controller: power grasp, force from the estimated
    mass/friction with a safety factor, capped by the estimated crush limit.
    It uses the same noisy estimates as the RL agent but no slip feedback
    and no strategy selection."""

    def __init__(self, safety_factor: float = 1.45):
        self.safety_factor = safety_factor
        self.force: float | None = None

    def reset(self, rng: np.random.Generator) -> None:
        self.force = None

    def command(self, obs: dict) -> tuple[int, float]:
        if self.force is None:
            power = STRATEGIES[0]
            req = (obs["mass_est"] * GRAVITY
                   / (max(obs["friction_est"], 0.05) * power.contacts * 0.9))
            force = self.safety_factor * req
            force = min(force, 0.75 * obs["crush_est"])  # stay gentle
            self.force = float(np.clip(force, 2.0, 16.5))
        return 0, self.force
