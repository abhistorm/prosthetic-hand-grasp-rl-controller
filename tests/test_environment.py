import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.environment import (HORIZON, N_ACTIONS, GraspEnvironment,
                             action_to_command)
from src.hand import FORCE_LEVELS, STRATEGIES, required_force, safe_force_limit
from src.objects import GraspObject


def make_obj(**kw):
    base = dict(category="rigid_box", shape="box", mass=0.8, friction=0.5,
                crush_force=50.0, size=0.09, compliance=0.1)
    base.update(kw)
    return GraspObject(**base)


def run(env, obj, strategy, force, seed=0):
    obs = env.reset(obj, np.random.default_rng(seed))
    done, info, reward = False, {}, 0.0
    while not done:
        obs, r, done, info = env.step(strategy, force)
        reward += r
    return obs, reward, info


class TestEnvironment(unittest.TestCase):
    def test_observation_fields(self):
        env = GraspEnvironment()
        obs = env.reset(make_obj(), np.random.default_rng(0))
        for key in ("mass_est", "friction_est", "crush_est", "shape", "size",
                    "phase", "slip_meas", "current_force",
                    "current_strategy", "contact_quality"):
            self.assertIn(key, obs)
        self.assertEqual(obs["current_strategy"], -1)

    def test_estimates_are_noisy_but_close(self):
        env = GraspEnvironment()
        obj = make_obj(mass=1.0)
        ests = [env.reset(obj, np.random.default_rng(s))["mass_est"]
                for s in range(50)]
        self.assertTrue(0.7 < float(np.mean(ests)) < 1.4)
        self.assertGreater(float(np.std(ests)), 0.01)

    def test_adequate_force_succeeds(self):
        env = GraspEnvironment()
        obj = make_obj()
        force = required_force(obj, STRATEGIES[0]) * 1.6
        _, _, info = run(env, obj, 0, force)
        self.assertTrue(info["success"])
        self.assertEqual(info["steps"], HORIZON)

    def test_too_little_force_drops_heavy_object(self):
        env = GraspEnvironment()
        obj = make_obj(mass=1.8, friction=0.35, shape="irregular",
                       size=0.07)
        _, _, info = run(env, obj, 0, 1.5)
        self.assertTrue(info["dropped"])
        self.assertFalse(info["success"])

    def test_excessive_force_crushes_fragile_object(self):
        env = GraspEnvironment()
        obj = make_obj(category="fragile_glass", shape="cylinder", mass=0.3,
                       friction=0.4, crush_force=7.0, size=0.07,
                       compliance=0.1)
        _, _, info = run(env, obj, 0, 16.5)
        self.assertTrue(info["crushed"])

    def test_gentle_enveloping_grasp_spares_fragile_object(self):
        env = GraspEnvironment()
        obj = make_obj(category="fragile_glass", shape="cylinder", mass=0.3,
                       friction=0.4, crush_force=7.0, size=0.07,
                       compliance=0.1)
        force = min(required_force(obj, STRATEGIES[4]) * 1.5,
                    safe_force_limit(obj, STRATEGIES[4]) * 0.8)
        _, _, info = run(env, obj, 4, force)
        self.assertTrue(info["success"])

    def test_actuator_rate_limit(self):
        env = GraspEnvironment()
        env.reset(make_obj(), np.random.default_rng(0))
        obs, _, _, _ = env.step(0, 16.5)
        self.assertLessEqual(obs["current_force"], 4.0)

    def test_energy_and_peak_force_tracked(self):
        env = GraspEnvironment()
        _, _, info = run(env, make_obj(), 0, 7.0)
        self.assertGreater(info["energy"], 0)
        self.assertAlmostEqual(info["peak_force"], 7.0)

    def test_step_after_done_raises(self):
        env = GraspEnvironment()
        run(env, make_obj(), 0, 7.0)
        with self.assertRaises(RuntimeError):
            env.step(0, 7.0)

    def test_deterministic_given_seed(self):
        obj = make_obj()
        _, r1, i1 = run(GraspEnvironment(), obj, 0, 6.0, seed=123)
        _, r2, i2 = run(GraspEnvironment(), obj, 0, 6.0, seed=123)
        self.assertEqual(r1, r2)
        self.assertEqual(i1["outcome"], i2["outcome"])

    def test_switching_strategy_is_penalised(self):
        obj = make_obj()
        env1 = GraspEnvironment()
        _, steady, _ = run(env1, obj, 0, 7.0, seed=5)
        env2 = GraspEnvironment()
        obs = env2.reset(obj, np.random.default_rng(5))
        total, done = 0.0, False
        step = 0
        while not done:
            obs, r, done, _ = env2.step(step % 2, 7.0)  # switch every step
            total += r
            step += 1
        self.assertLess(total, steady)

    def test_trace_recorded(self):
        env = GraspEnvironment()
        run(env, make_obj(), 0, 7.0)
        self.assertEqual(len(env.trace), HORIZON)
        self.assertIn("required_force", env.trace[0])

    def test_action_decoding(self):
        self.assertEqual(N_ACTIONS, len(STRATEGIES) * len(FORCE_LEVELS))
        seen = {action_to_command(a) for a in range(N_ACTIONS)}
        self.assertEqual(len(seen), N_ACTIONS)
        with self.assertRaises(ValueError):
            action_to_command(N_ACTIONS)


if __name__ == "__main__":
    unittest.main()
