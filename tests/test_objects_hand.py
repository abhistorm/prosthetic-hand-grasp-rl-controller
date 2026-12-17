import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hand import (FORCE_LEVELS, STRATEGIES, contact_quality,
                      peak_local_force, required_force, safe_force_limit)
from src.objects import (CATEGORIES, CATEGORY_NAMES, GraspObject,
                         sample_object, sample_object_set)


def make_obj(**kw):
    base = dict(category="rigid_box", shape="box", mass=1.0, friction=0.5,
                crush_force=50.0, size=0.09, compliance=0.1)
    base.update(kw)
    return GraspObject(**base)


class TestObjects(unittest.TestCase):
    def test_six_categories(self):
        self.assertEqual(len(CATEGORY_NAMES), 6)

    def test_sampled_values_within_ranges(self):
        rng = np.random.default_rng(0)
        for cat, spec in CATEGORIES.items():
            for _ in range(50):
                o = sample_object(rng, cat)
                self.assertTrue(spec["mass"][0] <= o.mass <= spec["mass"][1])
                self.assertTrue(spec["friction"][0] <= o.friction
                                <= spec["friction"][1])
                self.assertTrue(spec["crush"][0] <= o.crush_force
                                <= spec["crush"][1])
                self.assertIn(o.shape, spec["shapes"])

    def test_unknown_category_raises(self):
        with self.assertRaises(ValueError):
            sample_object(np.random.default_rng(0), "nope")

    def test_object_set_balanced_and_reproducible(self):
        a = sample_object_set(42, 10)
        b = sample_object_set(42, 10)
        self.assertEqual(len(a), 60)
        self.assertEqual(a, b)
        for cat in CATEGORY_NAMES:
            self.assertEqual(sum(o.category == cat for o in a), 10)

    def test_no_randomisation_is_narrower(self):
        rng = np.random.default_rng(1)
        wide = [sample_object(rng, "heavy_tool", True).mass
                for _ in range(400)]
        narrow = [sample_object(rng, "heavy_tool", False).mass
                  for _ in range(400)]
        self.assertLess(np.std(narrow), np.std(wide))

    def test_fragile_categories_have_low_crush(self):
        rng = np.random.default_rng(2)
        glass = [sample_object(rng, "fragile_glass").crush_force
                 for _ in range(100)]
        tool = [sample_object(rng, "heavy_tool").crush_force
                for _ in range(100)]
        self.assertLess(max(glass), min(tool))


class TestHand(unittest.TestCase):
    def test_five_strategies(self):
        self.assertEqual(len(STRATEGIES), 5)
        self.assertEqual(len({s.name for s in STRATEGIES}), 5)

    def test_force_levels_sorted(self):
        self.assertEqual(list(FORCE_LEVELS), sorted(FORCE_LEVELS))

    def test_contact_quality_bounds(self):
        for s in STRATEGIES:
            for shape in ("sphere", "cylinder", "box", "irregular"):
                q = contact_quality(s, shape, 0.06, 0.3)
                self.assertTrue(0.18 <= q <= 1.0)

    def test_pinch_fits_small_objects_best(self):
        pinch = STRATEGIES[1]
        q_small = contact_quality(pinch, "irregular", 0.025)
        q_big = contact_quality(pinch, "irregular", 0.12)
        self.assertGreater(q_small, q_big)

    def test_required_force_scales_with_mass(self):
        power = STRATEGIES[0]
        light = required_force(make_obj(mass=0.5), power)
        heavy = required_force(make_obj(mass=1.0), power)
        self.assertAlmostEqual(heavy, 2 * light, places=6)

    def test_required_force_falls_with_friction(self):
        power = STRATEGIES[0]
        slippery = required_force(make_obj(friction=0.15), power)
        grippy = required_force(make_obj(friction=0.6), power)
        self.assertGreater(slippery, grippy)

    def test_more_contacts_need_less_per_finger_force(self):
        obj = make_obj(shape="irregular", size=0.05)
        power = required_force(obj, STRATEGIES[0])    # 5 contacts
        pinch = required_force(obj, STRATEGIES[1])    # 2 contacts
        self.assertLess(power, pinch)

    def test_pinch_concentrates_force(self):
        obj = make_obj()
        pinch_peak = peak_local_force(6.0, STRATEGIES[1], obj)
        envelop_peak = peak_local_force(6.0, STRATEGIES[4], obj)
        self.assertGreater(pinch_peak, 2 * envelop_peak)

    def test_safe_limit_consistent_with_peak(self):
        obj = make_obj(crush_force=20.0)
        for s in STRATEGIES:
            limit = safe_force_limit(obj, s)
            self.assertAlmostEqual(peak_local_force(limit, s, obj), 20.0,
                                   places=6)

    def test_compliance_reduces_peak_force(self):
        rigid = peak_local_force(8.0, STRATEGIES[0],
                                 make_obj(compliance=0.0))
        soft = peak_local_force(8.0, STRATEGIES[0],
                                make_obj(compliance=0.9))
        self.assertLess(soft, rigid)


if __name__ == "__main__":
    unittest.main()
