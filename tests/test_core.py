"""Unit tests that need no data (python -m unittest discover tests)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fruit_tracking.config import methods, search_space  # noqa: E402
from fruit_tracking.data import TakeId  # noqa: E402
from fruit_tracking.evaluation import leave_one_plant_out, paired_difference  # noqa: E402
from fruit_tracking.matching import NewIdentities, assign, box_iou  # noqa: E402
from fruit_tracking.metrics import pool, score_take  # noqa: E402
from fruit_tracking.reference import Reference  # noqa: E402
from fruit_tracking.search import configurations  # noqa: E402


def toy_reference():
    """Fruit A in frames 1–4 (missing in 3, jumps 50 px between 1 and 2), fruit B in frames 1–2."""
    keys = {"f1:A": ("A", 1, (0, 0)), "f2:A": ("A", 2, (50, 0)), "f4:A": ("A", 4, (52, 0)),
            "f1:B": ("B", 1, (200, 0)), "f2:B": ("B", 2, (201, 0))}
    r = Reference(TakeId(2, 1, 2), {k: v[0] for k, v in keys.items()}, {k: v[1] for k, v in keys.items()},
                  {k: v[2] for k, v in keys.items()})
    r.reappearances = [("A", "f2:A", "f4:A", 1)]
    r.jumps = [("A", "f1:A", "f2:A", 50.0)]
    return r


class Metrics(unittest.TestCase):
    def test_perfect(self):
        c = score_take(toy_reference(), {"f1:A": "1", "f2:A": "1", "f4:A": "1", "f1:B": "2", "f2:B": "2"})
        self.assertEqual(pool([c])["IDF1"], 1.0)
        self.assertEqual((c["switches"], c["merges"], c["jumps_kept"], c["reappearances_kept"]), (0, 0, 1, 1))

    def test_switch_after_gap_and_unassigned(self):
        c = score_take(toy_reference(), {"f1:A": "1", "f2:A": "1", "f4:A": "3", "f1:B": "2"})
        self.assertEqual((c["switches"], c["unassigned"], c["reappearances_kept"]), (1, 1, 0))
        self.assertAlmostEqual(pool([c])["IDF1"], 2 * 3 / (5 + 4))

    def test_merge(self):
        c = score_take(toy_reference(), {k: "1" for k in toy_reference().keys})
        self.assertEqual(c["merges"], 1)


class Matching(unittest.TestCase):
    def test_assign_respects_minimum(self):
        scores = np.array([[0.9, 0.1], [0.2, 0.05]])
        self.assertEqual(assign(scores, 0.15), {0: 0})

    def test_iou(self):
        self.assertAlmostEqual(box_iou(np.array([[0, 0, 10, 10]]), np.array([[5, 0, 15, 10]]))[0, 0], 1 / 3)

    def test_new_identities_never_reused(self):
        new = NewIdentities()
        first, births = new.fill({}, 2)
        second, _ = new.fill({0: first[1]}, 2)
        self.assertEqual(len(births), 2)
        self.assertNotIn(second[1], set(first.values()))


class Search(unittest.TestCase):
    def test_budget_default_first_and_deterministic(self):
        budget = search_space()["configurations_per_method"]
        for method in methods():
            configs = configurations(method)
            self.assertLessEqual(len(configs), budget, method)
            self.assertEqual(configs[0], {k: v["default"] for k, v in search_space()["methods"][method].items()})
            self.assertEqual(configs, configurations(method))
            for c in configs:
                for name, value in c.items():
                    self.assertIn(value, search_space()["methods"][method][name]["values"] + [search_space()["methods"][method][name]["default"]])

    def test_every_method_has_a_search_space(self):
        self.assertEqual(set(methods()), set(search_space()["methods"]))


class Evaluation(unittest.TestCase):
    def counts(self, idtp, n=10):
        return {"n": n, "n_predicted": n, "idtp": idtp, "switches": 0, "merges": 0, "unassigned": 0,
                "reappearances": 0, "reappearances_kept": 0, "jumps": 0, "jumps_kept": 0}

    def test_held_out_plant_never_chooses_its_own_winner(self):
        # Configuration "a" is best everywhere except on plant 3, where "b" is perfect.
        per_config = {"a": {1: self.counts(9), 2: self.counts(9), 3: self.counts(1)},
                      "b": {1: self.counts(5), 2: self.counts(5), 3: self.counts(10)}}
        held_out, winners = leave_one_plant_out(per_config, [1, 2, 3])
        # Holding out plant 3, the choice is made on plants 1 and 2 only, where "a" wins,
        # so plant 3 is scored with "a" even though "b" would have been perfect there.
        self.assertEqual(winners[2], "a")
        self.assertEqual(held_out[3]["idtp"], 1)

    def test_paired_difference_detects_clear_gap(self):
        a = {p: self.counts(9) for p in range(10)}
        b = {p: self.counts(5) for p in range(10)}
        self.assertTrue(paired_difference(a, b)["real"])


if __name__ == "__main__":
    unittest.main()
