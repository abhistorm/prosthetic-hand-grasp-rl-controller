"""Object categories and sampling for the simulated grasping task.

All objects are synthetic.  Each category is a distribution over mass,
surface friction, crush threshold, size, shape and compliance.  Training
with ``randomised=True`` samples the full (wide) ranges -- domain
randomisation.  ``randomised=False`` shrinks every range towards its centre,
which is used for the no-randomisation ablation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("sphere", "cylinder", "box", "irregular")

# category -> dict of (low, high) ranges and possible shapes
CATEGORIES: dict[str, dict] = {
    "fragile_glass": dict(
        mass=(0.15, 0.45), friction=(0.25, 0.50), crush=(6.0, 11.0),
        size=(0.055, 0.090), compliance=(0.05, 0.20),
        shapes=("cylinder", "sphere"),
    ),
    "soft_fruit": dict(
        mass=(0.10, 0.30), friction=(0.50, 0.85), crush=(4.5, 9.0),
        size=(0.050, 0.085), compliance=(0.65, 0.95),
        shapes=("sphere",),
    ),
    "slippery_bottle": dict(
        mass=(0.40, 0.90), friction=(0.12, 0.28), crush=(18.0, 35.0),
        size=(0.055, 0.085), compliance=(0.20, 0.40),
        shapes=("cylinder",),
    ),
    "heavy_tool": dict(
        mass=(0.90, 1.80), friction=(0.35, 0.65), crush=(45.0, 80.0),
        size=(0.040, 0.100), compliance=(0.02, 0.12),
        shapes=("irregular", "box"),
    ),
    "rigid_box": dict(
        mass=(0.50, 1.20), friction=(0.40, 0.75), crush=(35.0, 65.0),
        size=(0.070, 0.130), compliance=(0.10, 0.30),
        shapes=("box",),
    ),
    "small_part": dict(
        mass=(0.03, 0.15), friction=(0.30, 0.60), crush=(10.0, 22.0),
        size=(0.015, 0.040), compliance=(0.08, 0.25),
        shapes=("irregular", "sphere", "box"),
    ),
}

CATEGORY_NAMES = tuple(CATEGORIES.keys())


@dataclass(frozen=True)
class GraspObject:
    category: str
    shape: str
    mass: float          # kg
    friction: float      # Coulomb coefficient mu (dimensionless)
    crush_force: float   # peak local force (N) at which damage starts
    size: float          # characteristic width (m)
    compliance: float    # 0 = rigid, 1 = very soft


def _sample_range(rng: np.random.Generator, lo: float, hi: float,
                  randomised: bool) -> float:
    if not randomised:
        centre = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * 0.25  # narrow band around the nominal value
        lo, hi = centre - half, centre + half
    return float(rng.uniform(lo, hi))


def sample_object(rng: np.random.Generator, category: str | None = None,
                  randomised: bool = True) -> GraspObject:
    if category is None:
        category = str(rng.choice(CATEGORY_NAMES))
    if category not in CATEGORIES:
        raise ValueError(f"unknown category: {category}")
    spec = CATEGORIES[category]
    shape = str(rng.choice(spec["shapes"]))
    return GraspObject(
        category=category,
        shape=shape,
        mass=_sample_range(rng, *spec["mass"], randomised),
        friction=_sample_range(rng, *spec["friction"], randomised),
        crush_force=_sample_range(rng, *spec["crush"], randomised),
        size=_sample_range(rng, *spec["size"], randomised),
        compliance=_sample_range(rng, *spec["compliance"], randomised),
    )


def sample_object_set(seed: int, per_category: int,
                      randomised: bool = True) -> list[GraspObject]:
    """A balanced, reproducible set: ``per_category`` objects of each kind."""
    rng = np.random.default_rng(seed)
    objects: list[GraspObject] = []
    for category in CATEGORY_NAMES:
        for _ in range(per_category):
            objects.append(sample_object(rng, category, randomised))
    return objects
