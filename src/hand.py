"""Five-finger prosthetic hand model: grasp strategies and contact physics.

This is a deliberately simple, physics-lite model.  A grasp strategy is
described by how many fingers make contact, how concentrated the force is
(a two-finger pinch concentrates force and can crush fragile objects; an
enveloping grasp spreads it), which object size it fits best, and how well
it matches each object shape.

Forces are per-finger averages in newtons.  The friction capacity of the
grasp scales with the number of contacts, the friction coefficient and the
contact quality, so the per-finger force required to hold an object is

    F_req = m * g * load / (mu * contacts * contact_quality)

The peak local force that can damage the object is

    F_peak = F * concentration * sqrt(contacts / 3) * (1 - 0.35 * compliance)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .objects import GraspObject

GRAVITY = 9.81


@dataclass(frozen=True)
class GraspStrategy:
    name: str
    contacts: int
    concentration: float     # >1 concentrates force (crush risk), <1 spreads it
    optimal_size: float      # metres
    size_tolerance: float    # metres
    energy_factor: float     # relative actuator effort
    shape_match: dict        # shape -> 0..1


STRATEGIES: tuple[GraspStrategy, ...] = (
    GraspStrategy(
        name="power_grasp", contacts=5, concentration=0.85,
        optimal_size=0.085, size_tolerance=0.035, energy_factor=1.00,
        shape_match={"sphere": 0.80, "cylinder": 0.90, "box": 1.00,
                     "irregular": 0.90},
    ),
    GraspStrategy(
        name="precision_pinch", contacts=2, concentration=2.30,
        optimal_size=0.025, size_tolerance=0.020, energy_factor=0.45,
        shape_match={"sphere": 0.80, "cylinder": 0.60, "box": 0.70,
                     "irregular": 1.00},
    ),
    GraspStrategy(
        name="tripod", contacts=3, concentration=1.55,
        optimal_size=0.050, size_tolerance=0.035, energy_factor=0.65,
        shape_match={"sphere": 1.00, "cylinder": 0.90, "box": 0.75,
                     "irregular": 0.90},
    ),
    GraspStrategy(
        name="lateral", contacts=3, concentration=1.35,
        optimal_size=0.060, size_tolerance=0.040, energy_factor=0.60,
        shape_match={"sphere": 0.60, "cylinder": 0.85, "box": 0.95,
                     "irregular": 0.75},
    ),
    GraspStrategy(
        name="enveloping", contacts=5, concentration=0.65,
        optimal_size=0.070, size_tolerance=0.030, energy_factor=1.10,
        shape_match={"sphere": 1.00, "cylinder": 1.00, "box": 0.80,
                     "irregular": 0.85},
    ),
)

STRATEGY_NAMES = tuple(s.name for s in STRATEGIES)

# Discrete per-finger target-force levels (N) available to the RL agent.
FORCE_LEVELS = (1.5, 2.5, 3.5, 5.0, 7.0, 9.5, 12.5, 16.5)


def contact_quality(strategy: GraspStrategy, shape: str, size: float,
                    compliance: float = 0.0) -> float:
    """0..1 quality of contact for this strategy/object pairing."""
    match = strategy.shape_match.get(shape, 0.5)
    size_fit = math.exp(-0.5 * ((size - strategy.optimal_size)
                                / strategy.size_tolerance) ** 2)
    quality = match * (0.35 + 0.65 * size_fit)
    if strategy.name in ("enveloping", "power_grasp"):
        quality *= 0.92 + 0.16 * compliance  # soft objects seat better
    return float(min(1.0, max(0.18, quality)))


def required_force(obj: GraspObject, strategy: GraspStrategy,
                   load_factor: float = 1.0) -> float:
    """Per-finger force (N) whose friction capacity just holds the weight."""
    q = contact_quality(strategy, obj.shape, obj.size, obj.compliance)
    return obj.mass * GRAVITY * load_factor / (obj.friction
                                               * strategy.contacts * q)


def peak_local_force(force: float, strategy: GraspStrategy,
                     obj: GraspObject) -> float:
    """Peak local force (N) applied to the object surface."""
    return (force * strategy.concentration
            * math.sqrt(strategy.contacts / 3.0)
            * (1.0 - 0.35 * obj.compliance))


def safe_force_limit(obj: GraspObject, strategy: GraspStrategy) -> float:
    """Per-finger force at which peak local force reaches the crush point."""
    denom = (strategy.concentration * math.sqrt(strategy.contacts / 3.0)
             * (1.0 - 0.35 * obj.compliance))
    return obj.crush_force / denom
