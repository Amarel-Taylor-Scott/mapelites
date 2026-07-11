"""mapelites tests: the archive, the QD loop, baselines, and scenarios."""

import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapelites import AntiArchive, Archive, hill_climb, map_elites  # noqa: E402
from mapelites import validate  # noqa: E402
from mapelites.validate import evaluate, init_solution, mutate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ArchiveTests(unittest.TestCase):
    def test_cell_binning(self):
        a = Archive([(0.0, 1.0), (0.0, 1.0)], 10)
        self.assertEqual(a.cell([0.05, 0.05]), (0, 0))
        self.assertEqual(a.cell([0.95, 0.95]), (9, 9))
        self.assertEqual(a.cell([2.0, -1.0]), (9, 0))     # clipped

    def test_elitism(self):
        a = Archive([(0.0, 1.0)], 4)
        self.assertTrue(a.add([1.0], 0.5, [0.1]))         # empty -> placed
        self.assertFalse(a.add([2.0], 0.4, [0.1]))        # worse -> rejected
        self.assertTrue(a.add([3.0], 0.9, [0.1]))         # better -> replaces
        self.assertEqual(a.cells[(0,)].fitness, 0.9)
        np.testing.assert_array_equal(a.cells[(0,)].genome, [3.0])

    def test_coverage_and_qd(self):
        a = Archive([(0.0, 1.0)], 4)
        a.add([1], 1.0, [0.1])
        a.add([1], 2.0, [0.6])
        self.assertEqual(a.coverage(), 0.5)               # 2 of 4 cells
        self.assertAlmostEqual(a.qd_score(), 3.0)
        self.assertEqual(a.best().fitness, 2.0)

    def test_bins_mismatch_raises(self):
        with self.assertRaises(ValueError):
            Archive([(0, 1), (0, 1)], [10])


class QDLoop(unittest.TestCase):
    def test_fills_and_optimizes(self):
        arch = Archive([(-1, 1), (-1, 1)], 8)
        res = map_elites(evaluate, init_solution, mutate, arch, iterations=3000,
                         init_batch=100, rng=np.random.default_rng(0), qd_offset=6)
        self.assertGreater(res.coverage, 0.85)
        self.assertGreater(res.mean_fitness, -0.05)       # near per-cell optimum 0

    def test_curves_monotone(self):
        arch = Archive([(-1, 1), (-1, 1)], 8)
        res = map_elites(evaluate, init_solution, mutate, arch, iterations=2000,
                         init_batch=50, rng=np.random.default_rng(1), qd_offset=6)
        for a, b in zip(res.coverage_curve, res.coverage_curve[1:]):
            self.assertGreaterEqual(b, a - 1e-12)
        for a, b in zip(res.qd_curve, res.qd_curve[1:]):
            self.assertGreaterEqual(b, a - 1e-9)

    def test_determinism(self):
        def run():
            arch = Archive([(-1, 1), (-1, 1)], 8)
            return map_elites(evaluate, init_solution, mutate, arch, iterations=500,
                              init_batch=20, rng=np.random.default_rng(3)).coverage
        self.assertEqual(run(), run())


class Baselines(unittest.TestCase):
    def test_hill_climb_one_cell_high_fitness(self):
        f, d = hill_climb(evaluate, init_solution, mutate, evals=2000,
                          rng=np.random.default_rng(0))
        self.assertGreater(f, -0.05)                      # optimizes fitness
        self.assertEqual(d.shape, (2,))                   # one behavior descriptor


class AntiArchiveTests(unittest.TestCase):
    def test_blocks_recorded_cells(self):
        aa = AntiArchive()
        aa.record((1, 2), "regressed")
        self.assertTrue(aa.is_blocked((1, 2)))
        self.assertFalse(aa.is_blocked((0, 0)))
        self.assertEqual(len(aa), 1)


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = validate.run_scenarios()

    def test_all_pass(self):
        self.assertTrue(self.r["all_pass"], self.r["controls"])

    def test_coverage_and_quality(self):
        me = self.r["map_elites"]
        self.assertGreater(me["coverage"], 0.85)
        self.assertGreater(me["mean_fitness"], self.r["random"]["mean_fitness"])


class Cli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "mapelites"] + args,
                              cwd=REPO, env=env, capture_output=True, text=True)

    def test_demo(self):
        r = self._run(["demo"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ALL CONTROLS PASS", r.stdout)

    def test_help(self):
        r = self._run([])
        self.assertEqual(r.returncode, 0)
        self.assertIn("mapelites", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
