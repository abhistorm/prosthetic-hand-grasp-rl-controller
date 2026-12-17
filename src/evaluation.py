"""Paired evaluation of controllers on a fixed held-out object set.

Every policy faces the same objects, and the environment RNG for object i
is seeded identically for every policy, so disturbance/estimate draws are
paired across policies as far as episode lengths allow.
"""
from __future__ import annotations

import numpy as np

from .environment import GraspEnvironment
from .objects import CATEGORY_NAMES, GraspObject


def run_episode(policy, obj: GraspObject, seed: int,
                randomised: bool = True) -> tuple[dict, list[dict]]:
    env = GraspEnvironment(randomised=randomised)
    obs = env.reset(obj, np.random.default_rng(seed))
    policy.reset(np.random.default_rng(seed + 10_000_019))
    done, info, total_reward = False, {}, 0.0
    while not done:
        strategy_idx, target = policy.command(obs)
        obs, reward, done, info = env.step(strategy_idx, target)
        total_reward += reward
    info = {**info, "category": obj.category, "reward": total_reward}
    return info, env.trace


def _summarise(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"episodes": 0}
    return {
        "episodes": n,
        "success_rate": float(np.mean([r["success"] for r in records])),
        "drop_rate": float(np.mean([r["dropped"] for r in records])),
        "crush_rate": float(np.mean([r["crushed"] for r in records])),
        "significant_slip_rate": float(
            np.mean([r["significant_slip"] for r in records])),
        "mean_slip": float(np.mean([r["slip"] for r in records])),
        "mean_energy": float(np.mean([r["energy"] for r in records])),
        "mean_peak_force": float(
            np.mean([r["peak_force"] for r in records])),
        "mean_reward": float(np.mean([r["reward"] for r in records])),
    }


def evaluate_policy(policy, objects: list[GraspObject],
                    base_seed: int = 4242) -> dict:
    records = []
    for i, obj in enumerate(objects):
        info, _ = run_episode(policy, obj, seed=base_seed + i)
        records.append(info)
    by_category = {
        cat: _summarise([r for r in records if r["category"] == cat])
        for cat in CATEGORY_NAMES
    }
    # Crush rate restricted to the fragile categories is the safety headline.
    fragile = [r for r in records
               if r["category"] in ("fragile_glass", "soft_fruit")]
    result = _summarise(records)
    result["fragile_crush_rate"] = float(
        np.mean([r["crushed"] for r in fragile]))
    result["by_category"] = by_category
    return result
