import itertools
import json
from contextlib import redirect_stdout
from io import StringIO
from random import Random
import unittest
from fractions import Fraction
from delivery import (
    allocate,
    audit,
    completion,
    minimax,
    optimum,
    prefix_needed,
    switched,
)
from delivery.benchmarks import ROOT, evidence, results


class FigureOne(unittest.TestCase):
    def setUp(self):
        self.menu = json.loads((ROOT / "examples/three-blocks.json").read_text())[
            "blocks"
        ]
        self.t = switched(1, 10, 33)

    def test_first_prediction(self):
        self.assertEqual(completion(self.menu, "110", self.t), 466)
        self.assertEqual(completion(self.menu, "110", self.t, 6), 406)
        self.assertEqual(completion(self.menu, "110", self.t, 7), 396)
        self.assertEqual(audit(self.menu, "110", self.t, 400), (True, 7))

    def test_oracle_and_robust(self):
        self.assertEqual(optimum(self.menu, self.t), (348, tuple("001")))
        solution = minimax(self.menu, 1, 10)
        self.assertEqual((solution.regret, solution.plan), (82, tuple("101")))

    def test_full_file_still_needs_decoding(self):
        self.assertEqual(audit(self.menu, "110", self.t, 147), (False, None))
        self.assertIsNone(prefix_needed(self.menu, "110", self.t, 150, overhead=3))
        self.assertEqual(prefix_needed(self.menu, "110", self.t, 466), 0)

    def test_integer_boundary(self):
        menu = [{"a": (2, 0)}]
        self.assertEqual(prefix_needed(menu, "a", lambda y: 3 * y, 3), 1)
        self.assertEqual(prefix_needed(menu, "a", lambda y: 3 * y, 6), 0)

    def test_ties(self):
        self.assertEqual(
            allocate(
                [[0, Fraction(1, 2)], [0, Fraction(1, 2) + Fraction(1, 2**42)]], 1
            )[1],
            (0, 1),
        )
        self.assertEqual(allocate([[0, 2, 3], [0, 4, 4]], 2), (6, (1, 1)))
        self.assertEqual(allocate([[0, 1]], 0), (0, (0,)))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            minimax([], 0, 1)
        with self.assertRaises(ValueError):
            minimax([{"a": (0, 2)}], 0, 1)
        with self.assertRaises(ValueError):
            minimax(self.menu, 5, 4)
        with self.assertRaises(ValueError):
            completion(self.menu, "00", self.t)
        with self.assertRaises(ValueError):
            completion(self.menu, "110", self.t, -1)


class IndependentChecks(unittest.TestCase):
    def test_brute_force(self):
        rng = Random(15973)
        for i in range(80):
            menu = [
                {k: (rng.randint(1, 12), rng.randint(0, 30)) for k in "ab"}
                for _ in range(1 + i % 5)
            ]
            lo, hi = (0, 2) if i % 4 == 0 else (1, 1 + i % 6)
            plans = list(itertools.product(*menu))

            # Independent forward simulation of every integer switch position.
            def simulate(plan, cut, cache=0):
                size = finished = 0
                for block, tag in zip(menu, plan):
                    b, d = block[tag]
                    size += b
                    x = max(0, size - cache)
                    arrival = hi * min(x, cut) + lo * max(0, x - cut)
                    finished = max(finished, arrival) + d
                return finished

            costs = {p: 0 for p in plans}
            for cut in range(1 + sum(max(b for b, d in m.values()) for m in menu)):
                times = {p: simulate(p, cut) for p in plans}
                best = min(times.values())
                for p in plans:
                    costs[p] = max(costs[p], times[p] - best)
            r = minimax(menu, lo, hi)
            self.assertEqual(r.regret, min(costs.values()))
            self.assertEqual(r.regret, costs[r.plan])
            self.assertEqual(
                simulate(r.plan, r.switch_byte) - simulate(r.challenger, r.switch_byte),
                r.regret,
            )
            deadline = rng.randrange(80)
            p = plans[i % len(plans)]
            expected = next(
                (
                    n
                    for n in range(1 + sum(m[t][0] for m, t in zip(menu, p)))
                    if simulate(p, 10, n) <= deadline
                ),
                None,
            )
            self.assertEqual(
                audit(menu, p, switched(lo, hi, 10), deadline),
                (min(simulate(q, 10) for q in plans) <= deadline, expected),
            )

    def test_measured_results(self):
        with redirect_stdout(StringIO()):
            evidence()
        rec = list(results(True))
        self.assertEqual(len(rec), 12)
        self.assertEqual(
            sorted(
                round(r[-1], 1)
                for r in rec
                if r[0].startswith(("C10_192_", "C100_448_"))
            ),
            [45.4, 46.8],
        )
