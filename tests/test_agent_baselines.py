import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import FEATURE_DIM, LinearQAgent, encode_observation, train_agent
from src.baselines import (AgentPolicy, FixedForcePolicy,
                           PhysicsHeuristicPolicy, RandomPolicy)
from src.environment import N_ACTIONS
from src.evaluation import evaluate_policy, run_episode
from src.objects import sample_object_set

OBS = {"mass_est": 0.3, "friction_est": 0.4, "crush_est": 10.0, "size": 0.06,
       "shape": "sphere", "phase": "close", "step": 0, "slip_meas": 0.0,
       "current_force": 0.0, "current_strategy": -1, "contact_quality": 0.0}


class TestFeaturesAndAgent(unittest.TestCase):
    def test_feature_dimension_stable(self):
        self.assertEqual(len(encode_observation(OBS)), FEATURE_DIM)
        other = {**OBS, "shape": "box", "phase": "hold", "step": 8,
                 "current_force": 9.0, "current_strategy": 2,
                 "slip_meas": 0.2}
        self.assertEqual(len(encode_observation(other)), FEATURE_DIM)

    def test_features_finite(self):
        extreme = {**OBS, "mass_est": 5.0, "friction_est": 0.05,
                   "crush_est": 1.0, "current_force": 16.5}
        self.assertTrue(np.all(np.isfinite(encode_observation(extreme))))

    def test_q_values_shape(self):
        agent = LinearQAgent(seed=0)
        self.assertEqual(agent.q_values(OBS).shape, (N_ACTIONS,))

    def test_greedy_action_in_range(self):
        agent = LinearQAgent(seed=1)
        self.assertTrue(0 <= agent.greedy_action(OBS) < N_ACTIONS)

    def test_epsilon_one_always_explores(self):
        agent = LinearQAgent(seed=0)
        rng = np.random.default_rng(0)
        flags = [agent.act(OBS, rng, 1.0)[1] for _ in range(20)]
        self.assertTrue(all(flags))

    def test_short_training_improves_validation(self):
        val = sample_object_set(555, per_category=15)

        def val_success(agent):
            return evaluate_policy(AgentPolicy(agent), val,
                                   base_seed=777)["success_rate"]

        _, curve = train_agent(episodes=2500, seed=3, randomised=True,
                               eval_every=2500, eval_fn=val_success)
        self.assertGreater(curve[-1]["val_success"],
                           curve[0]["val_success"] + 0.15)


class TestBaselinesAndEvaluation(unittest.TestCase):
    def test_fixed_force_policy(self):
        policy = FixedForcePolicy(force=9.0)
        policy.reset(np.random.default_rng(0))
        self.assertEqual(policy.command(OBS), (0, 9.0))

    def test_random_policy_fixed_within_episode(self):
        policy = RandomPolicy()
        policy.reset(np.random.default_rng(0))
        first = policy.command(OBS)
        self.assertEqual(first, policy.command(OBS))

    def test_heuristic_uses_more_force_for_heavy_slippery(self):
        light = PhysicsHeuristicPolicy()
        light.reset(np.random.default_rng(0))
        _, f_light = light.command({**OBS, "mass_est": 0.2,
                                    "friction_est": 0.6, "crush_est": 40})
        heavy = PhysicsHeuristicPolicy()
        heavy.reset(np.random.default_rng(0))
        _, f_heavy = heavy.command({**OBS, "mass_est": 1.2,
                                    "friction_est": 0.2, "crush_est": 60})
        self.assertGreater(f_heavy, f_light)

    def test_heuristic_respects_crush_cap(self):
        policy = PhysicsHeuristicPolicy()
        policy.reset(np.random.default_rng(0))
        _, force = policy.command({**OBS, "mass_est": 1.5,
                                   "friction_est": 0.15, "crush_est": 8.0})
        self.assertLessEqual(force, 0.75 * 8.0 + 1e-9)

    def test_evaluate_policy_structure(self):
        objects = sample_object_set(999, per_category=5)
        result = evaluate_policy(FixedForcePolicy(9.0), objects)
        self.assertEqual(result["episodes"], 30)
        self.assertEqual(len(result["by_category"]), 6)
        total = (result["success_rate"] + result["drop_rate"]
                 + result["crush_rate"])
        self.assertAlmostEqual(total, 1.0, places=6)
        self.assertTrue(0.0 <= result["fragile_crush_rate"] <= 1.0)

    def test_evaluation_is_paired_and_reproducible(self):
        objects = sample_object_set(999, per_category=5)
        a = evaluate_policy(RandomPolicy(), objects)
        b = evaluate_policy(RandomPolicy(), objects)
        self.assertEqual(a["success_rate"], b["success_rate"])
        self.assertEqual(a["mean_energy"], b["mean_energy"])

    def test_run_episode_returns_trace(self):
        obj = sample_object_set(999, per_category=1)[0]
        info, trace = run_episode(FixedForcePolicy(7.0), obj, seed=1)
        self.assertIn(info["outcome"], ("success", "dropped", "crushed"))
        self.assertGreaterEqual(len(trace), 1)


if __name__ == "__main__":
    unittest.main()
