"""Train the RL grasp controller, run the ablation and baselines, and
write results/results.json plus figures in docs/images/.

Usage:  python3 scripts/run_experiment.py [--episodes 30000]
Runtime is a few minutes on CPU (pure NumPy).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import train_agent                       # noqa: E402
from src.baselines import (AgentPolicy, FixedForcePolicy,  # noqa: E402
                           PhysicsHeuristicPolicy, RandomPolicy)
from src.evaluation import evaluate_policy, run_episode  # noqa: E402
from src.hand import STRATEGIES, safe_force_limit       # noqa: E402
from src.objects import sample_object_set               # noqa: E402
from src.plotting import (plot_force_traces, plot_learning_curve,  # noqa: E402
                          plot_slip_crush_tradeoff,
                          plot_success_by_category)

VAL_SEED, TEST_SEED = 555, 999


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30000)
    args = parser.parse_args()
    t0 = time.time()

    val_objects = sample_object_set(VAL_SEED, per_category=40)
    test_objects = sample_object_set(TEST_SEED, per_category=100)

    def val_success(agent) -> float:
        return evaluate_policy(AgentPolicy(agent), val_objects,
                               base_seed=777)["success_rate"]

    print(f"Training RL agent WITH domain randomisation "
          f"({args.episodes} episodes)...", flush=True)
    agent, curve = train_agent(episodes=args.episodes, seed=7,
                               randomised=True, eval_fn=val_success)
    print(f"  final validation success: {curve[-1]['val_success']:.4f}")

    print("Training ablation WITHOUT domain randomisation...", flush=True)
    agent_nodr, curve_nodr = train_agent(episodes=args.episodes, seed=7,
                                         randomised=False,
                                         eval_fn=val_success)
    print(f"  final validation success: {curve_nodr[-1]['val_success']:.4f}")

    policies = {
        "rl_domain_randomised": AgentPolicy(agent),
        "rl_no_randomisation": AgentPolicy(agent_nodr),
        "physics_heuristic": PhysicsHeuristicPolicy(),
        "fixed_force_9n": FixedForcePolicy(force=9.0),
        "random": RandomPolicy(),
    }
    results = {}
    for name, policy in policies.items():
        results[name] = evaluate_policy(policy, test_objects)
        r = results[name]
        print(f"{name:24s} success={r['success_rate']:.4f} "
              f"drop={r['drop_rate']:.4f} crush={r['crush_rate']:.4f} "
              f"energy={r['mean_energy']:.1f}")

    print("Fixed-force sweep...", flush=True)
    sweep = []
    for force in (3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 16.0):
        r = evaluate_policy(FixedForcePolicy(force=force), test_objects)
        sweep.append({"force": force, "success_rate": r["success_rate"],
                      "drop_rate": r["drop_rate"],
                      "crush_rate": r["crush_rate"]})

    # Example RL rollouts for the force-trace figure: pick the first
    # held-out object of three illustrative categories.
    examples = []
    for category in ("fragile_glass", "slippery_bottle", "heavy_tool"):
        obj = next(o for o in test_objects if o.category == category)
        info, trace = run_episode(AgentPolicy(agent), obj, seed=31337)
        strategy = next(s for s in STRATEGIES
                        if s.name == trace[-1]["strategy"])
        examples.append({
            "title": (f"{category.replace('_', ' ')}: {obj.mass:.2f} kg, "
                      f"mu={obj.friction:.2f}\n{trace[0]['strategy']}, "
                      f"outcome={info['outcome']}"),
            "trace": trace,
            "safe_limit": safe_force_limit(obj, strategy),
        })

    images = ROOT / "docs" / "images"
    images.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(
        {"domain randomisation": curve, "no randomisation": curve_nodr},
        str(images / "learning_curve.png"))
    plot_success_by_category(
        {k: results[k] for k in ("rl_domain_randomised",
                                 "physics_heuristic", "fixed_force_9n",
                                 "random")},
        str(images / "success_by_category.png"))
    plot_force_traces(examples, str(images / "force_traces.png"))
    plot_slip_crush_tradeoff(sweep, results["rl_domain_randomised"],
                             str(images / "slip_crush_tradeoff.png"))

    payload = {
        "config": {
            "training_episodes_per_agent": args.episodes,
            "train_seed": 7,
            "validation_objects": len(val_objects),
            "held_out_test_objects": len(test_objects),
            "test_seed": TEST_SEED,
            "note": "All objects and physics are synthetic simulations.",
        },
        "learning_curve_domain_randomised": curve,
        "learning_curve_no_randomisation": curve_nodr,
        "held_out_results": results,
        "fixed_force_sweep": sweep,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out} and 4 figures in {images} "
          f"({payload['runtime_seconds']}s total)")


if __name__ == "__main__":
    main()
