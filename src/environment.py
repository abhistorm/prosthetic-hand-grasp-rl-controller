"""Grasp episode simulation: close, lift, hold -- with slip and crush.

An episode lasts ``HORIZON`` control steps.  At every step the controller
commands a grasp strategy and a per-finger target force.  The actual force
tracks the target with an actuator rate limit.  Switching strategy mid-grasp
is allowed but costs reward and momentarily weakens the grasp.

Dynamics (physics-lite, all synthetic):
  * If the applied force is below the friction-required force while the
    object is being lifted/held, the object slips; accumulated slip beyond
    ``DROP_SLIP`` means it is dropped.  Slip also degrades contact quality,
    so a slipping grasp gets worse unless force is increased.
  * If the peak local force exceeds the object's crush threshold, damage
    accumulates; enough damage (or one gross overload) crushes the object.
  * Random tug disturbances during lift/hold transiently raise the load.

The controller never sees the true object parameters.  It sees noisy
estimates of mass, friction and crush threshold (as a vision/tactile
estimator might produce), the shape and size, a noisy slip measurement, the
current force/strategy and the phase.
"""
from __future__ import annotations

import math

import numpy as np

from .hand import (FORCE_LEVELS, STRATEGIES, contact_quality, peak_local_force,
                   required_force)
from .objects import GraspObject

HORIZON = 10
DROP_SLIP = 0.35          # accumulated normalised slip that drops the object
SIGNIFICANT_SLIP = 0.15   # slip above this counts as a "slip event"
ACTUATOR_RATE = 4.0       # max force change per step (N)
STEP_SECONDS = 0.2

# Load borne by the hand per step: closing (supported), lift, hold.
LOAD_PROFILE = (0.15, 0.15, 0.55, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
PHASES = ("close", "close", "lift", "lift", "lift", "lift",
          "hold", "hold", "hold", "hold")


class GraspEnvironment:
    def __init__(self, randomised: bool = True):
        self.randomised = randomised
        self.obj: GraspObject | None = None
        self.rng = np.random.default_rng(0)
        self.step_count = 0
        self.force = 0.0
        self.strategy_idx: int | None = None
        self.slip = 0.0
        self.damage = 0.0
        self.energy = 0.0
        self.peak_force = 0.0
        self.done = True
        self.outcome = "not_started"
        self.estimates: dict = {}
        self.trace: list[dict] = []

    # ------------------------------------------------------------------ API
    def reset(self, obj: GraspObject, rng: np.random.Generator) -> dict:
        self.obj = obj
        self.rng = rng
        self.step_count = 0
        self.force = 0.0
        self.strategy_idx = None
        self.slip = 0.0
        self.damage = 0.0
        self.energy = 0.0
        self.peak_force = 0.0
        self.done = False
        self.outcome = "in_progress"
        self.trace = []
        sigma = 1.0 if self.randomised else 0.35
        self.estimates = {
            "mass_est": float(obj.mass * math.exp(rng.normal(0, 0.18 * sigma))),
            "friction_est": float(np.clip(
                obj.friction * math.exp(rng.normal(0, 0.20 * sigma)),
                0.05, 1.0)),
            "crush_est": float(obj.crush_force
                               * math.exp(rng.normal(0, 0.25 * sigma))),
        }
        return self._observation()

    def step(self, strategy_idx: int, target_force: float):
        if self.done:
            raise RuntimeError("episode is done; call reset()")
        obj = self.obj
        strategy = STRATEGIES[strategy_idx]
        t = self.step_count
        load = LOAD_PROFILE[t]
        reward = 0.0

        switched = (self.strategy_idx is not None
                    and strategy_idx != self.strategy_idx)
        if switched:
            reward -= 0.6
            if load > 0.3:
                self.slip += 0.03  # re-grasping a lifted object is risky
        self.strategy_idx = strategy_idx

        # Actuator: force tracks target with a rate limit; a strategy switch
        # momentarily halves the effective holding force.
        delta = float(np.clip(target_force - self.force,
                              -ACTUATOR_RATE, ACTUATOR_RATE))
        self.force = max(0.0, self.force + delta)
        effective_force = self.force * (0.5 if switched else 1.0)
        self.peak_force = max(self.peak_force, self.force)

        # Disturbance: occasional tug during lift/hold.
        disturbance = 1.0
        if load >= 1.0:
            tug_prob = 0.16 if self.randomised else 0.05
            if self.rng.random() < tug_prob:
                disturbance = float(self.rng.uniform(1.25, 1.70)
                                    if self.randomised
                                    else self.rng.uniform(1.10, 1.25))
            else:
                disturbance = float(math.exp(self.rng.normal(0, 0.06)))

        # Slip dynamics.
        f_req = required_force(obj, strategy, load * disturbance)
        # Contact degrades as the object slides.
        f_req /= max(0.45, 1.0 - 0.55 * self.slip)
        slip_inc = 0.0
        if load > 0.3 and effective_force < f_req:
            deficit = 1.0 - effective_force / f_req
            slip_inc = 0.28 * deficit ** 1.5
            self.slip += slip_inc
        reward -= 4.0 * slip_inc

        # Crush / damage dynamics.
        peak = peak_local_force(self.force, strategy, obj)
        damage_inc = 0.0
        if peak > obj.crush_force:
            damage_inc = 0.9 * (peak / obj.crush_force - 1.0)
            self.damage += damage_inc
        elif peak > 0.85 * obj.crush_force:
            damage_inc = 0.05 * (peak / obj.crush_force - 0.85)
            self.damage += damage_inc
        reward -= 3.0 * damage_inc

        # Energy proxy: actuator effort integrated over the step.
        step_energy = (self.force * strategy.contacts
                       * strategy.energy_factor * STEP_SECONDS)
        self.energy += step_energy
        reward -= 0.012 * self.force * strategy.energy_factor

        self.trace.append({
            "step": t, "phase": PHASES[t], "strategy": strategy.name,
            "target_force": float(target_force), "force": float(self.force),
            "required_force": float(f_req), "peak_local_force": float(peak),
            "slip": float(self.slip), "damage": float(self.damage),
            "disturbance": float(disturbance),
        })

        self.step_count += 1
        crushed = self.damage >= 1.0 or peak > 1.9 * obj.crush_force
        dropped = self.slip >= DROP_SLIP
        if crushed:
            self.done, self.outcome = True, "crushed"
            reward -= 12.0
        elif dropped:
            self.done, self.outcome = True, "dropped"
            reward -= 10.0
        elif self.step_count >= HORIZON:
            self.done, self.outcome = True, "success"
            reward += 12.0

        info = {
            "outcome": self.outcome,
            "success": self.outcome == "success",
            "dropped": self.outcome == "dropped",
            "crushed": self.outcome == "crushed",
            "slip": self.slip,
            "significant_slip": self.slip > SIGNIFICANT_SLIP,
            "damage": self.damage,
            "energy": self.energy,
            "peak_force": self.peak_force,
            "steps": self.step_count,
        }
        return self._observation(), reward, self.done, info

    # ------------------------------------------------------------- internal
    def _observation(self) -> dict:
        obj = self.obj
        t = min(self.step_count, HORIZON - 1)
        slip_noise = 0.02 if self.randomised else 0.008
        slip_meas = max(0.0, self.slip + float(self.rng.normal(0, slip_noise)))
        if self.strategy_idx is None:
            quality = 0.0
        else:
            quality = contact_quality(STRATEGIES[self.strategy_idx],
                                      obj.shape, obj.size, obj.compliance)
        return {
            **self.estimates,
            "shape": obj.shape,
            "size": obj.size,
            "phase": PHASES[t],
            "step": self.step_count,
            "slip_meas": slip_meas,
            "current_force": self.force,
            "current_strategy": (-1 if self.strategy_idx is None
                                 else self.strategy_idx),
            "contact_quality": quality,
        }


def action_to_command(action: int) -> tuple[int, float]:
    """Decode a discrete RL action into (strategy index, target force)."""
    n_forces = len(FORCE_LEVELS)
    if not 0 <= action < len(STRATEGIES) * n_forces:
        raise ValueError(f"action out of range: {action}")
    return action // n_forces, FORCE_LEVELS[action % n_forces]


N_ACTIONS = len(STRATEGIES) * len(FORCE_LEVELS)
