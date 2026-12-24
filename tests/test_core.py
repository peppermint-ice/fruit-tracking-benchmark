"""Unit tests that need no data (python -m unittest discover tests)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fruit_tracking.config import methods, search_space  # noqa: E402
from fruit_tracking.data import TakeId  # noqa: E402
from fruit_tracking import search  # noqa: E402
from fruit_tracking.evaluation import cross_validate, paired_difference  # noqa: E402
from fruit_tracking.matching import NewIdentities, assign, box_iou  # noqa: E402
from fruit_tracking.metrics import pool, score_take  # noqa: E402
from fruit_tracking.reference import Reference  # noqa: E402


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


class FakeScores:
    """A unimodal score surface over SORT's settings; a configuration "has results" once it was proposed."""
    best = {"max_age": 20, "min_hits": 1, "iou_threshold": 0.01}

    def __init__(self):
        self.ran = set()

    def take_counts(self, method, settings):
        return {} if search.settings_id(settings) in self.ran else None

    def idf1(self, method, settings, plants):
        order = {k: sorted(set(v["values"]) | {v["default"]}) for k, v in search_space()["methods"][method].items()}
        return -sum(abs(order[k].index(settings[k]) - order[k].index(self.best[k])) for k in self.best)


class Search(unittest.TestCase):
    def run_search(self, folder):
        line = search.SearchLine.__new__(search.SearchLine)
        line.method, line.fixed, line.path = "sort", {}, Path(folder) / "sort.json"
        line.state = {"configurations": [], "stopped_folds": [], "round": 0, "finished": False}
        scores = FakeScores()
        for _ in range(50):
            new = search.propose(line, scores)
            scores.ran |= {search.settings_id(c) for c in new}
            if line.state["finished"]:
                break
        return line, scores

    def test_local_search_finds_optimum_within_budget(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            line, scores = self.run_search(folder)
        self.assertTrue(line.state["finished"])
        self.assertLessEqual(len(line.configurations), search_space()["budget_per_method"]["cpu"])
        for fold in range(4):
            self.assertEqual(search.fold_best(line, fold, scores)["settings"], FakeScores.best)

    def test_folds_only_use_shared_or_own_configurations(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            line, _ = self.run_search(folder)
        for c in line.configurations:
            self.assertTrue(set(c["used_by"]) <= {"shared", "fold0", "fold1", "fold2", "fold3"})
        self.assertEqual(sum("shared" in c["used_by"] for c in line.configurations), search_space()["start_points"])

    def test_neighbours_move_one_setting_one_step(self):
        default = {"max_age": 1, "min_hits": 3, "iou_threshold": 0.3}
        got = search.neighbours("sort", default, {})
        self.assertIn({**default, "max_age": 5}, got)
        self.assertNotIn({**default, "max_age": 10}, got)
        self.assertTrue(all(sum(n[k] != default[k] for k in default) == 1 for n in got))

    def test_every_method_has_a_search_space(self):
        self.assertEqual(set(methods()), set(search_space()["methods"]))


class Evaluation(unittest.TestCase):
    def counts(self, idtp, n=10):
        return {"n": n, "n_predicted": n, "idtp": idtp, "switches": 0, "merges": 0, "unassigned": 0,
                "reappearances": 0, "reappearances_kept": 0, "jumps": 0, "jumps_kept": 0}

    def test_held_out_plant_never_chooses_its_own_winner(self):
        # Configuration "a" is best on plants 1 and 2; "b" is perfect on plant 3 only.
        counts = {"a": {1: self.counts(9), 2: self.counts(9), 3: self.counts(1)},
                  "b": {1: self.counts(5), 2: self.counts(5), 3: self.counts(10)}}
        configs = [{"id": "a"}, {"id": "b"}]
        folds = [({1, 2}, {3})]
        held_out, choices = cross_validate([configs], lambda c: counts[c["id"]], folds)
        # The choice for plant 3 is made on plants 1 and 2, so plant 3 is scored with "a".
        self.assertEqual(choices, ["a"])
        self.assertEqual(held_out[3]["idtp"], 1)

    def test_fold_cannot_choose_a_configuration_it_may_not_use(self):
        counts = {"a": {1: self.counts(5), 2: self.counts(5)}, "b": {1: self.counts(10), 2: self.counts(10)}}
        _, choices = cross_validate([[{"id": "a"}]], lambda c: counts[c["id"]], [({1}, {2})])
        self.assertEqual(choices, ["a"])

    def test_paired_difference_detects_clear_gap(self):
        a = {p: self.counts(9) for p in range(10)}
        b = {p: self.counts(5) for p in range(10)}
        self.assertTrue(paired_difference(a, b)["real"])



class TakeNames(unittest.TestCase):
    def test_split_view_names(self):
        from fruit_tracking.data import TakeId
        plain, split = TakeId.parse("p002_r01_t02"), TakeId.parse("p035_r02_part1_t05")
        self.assertEqual((plain.part, plain.name), (0, "p002_r01_t02"))
        self.assertEqual((split.plant, split.view, split.take, split.part), (35, 2, 5, 1))
        self.assertEqual(split.name, "p035_r02_part1_t05")
        self.assertNotEqual(split.view_key, TakeId.parse("p035_r02_part2_t10").view_key)
        with self.assertRaises(ValueError):
            TakeId.parse("p35_r02_t05")


class RipeRule(unittest.TestCase):
    def test_depends_on_the_plant(self):
        import cv2
        from fruit_tracking.selection import colour_evidence, rule_for_plant, select

        self.assertEqual([rule_for_plant("by_plant", p) for p in (8, 21)], ["yellow", "yellow"])
        self.assertEqual(rule_for_plant("by_plant", 14), "red_shade")
        self.assertEqual(rule_for_plant("combined", 14), "combined")

        def kept(hsv, plant):
            image = cv2.cvtColor(np.full((60, 60, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)
            mask = np.zeros((60, 60), bool)
            mask[15:45, 15:45] = True
            return len(select("f", [[15, 15, 45, 45]], [(0, mask)], image, rule_for_plant("by_plant", plant))[0])

        red, orange, green = (2, 220, 180), (18, 220, 200), (45, 200, 150)
        self.assertEqual([kept(c, 14) for c in (red, orange, green)], [1, 0, 0])
        self.assertEqual([kept(c, 8) for c in (orange, green)], [1, 0])
        with self.assertRaises(ValueError):          # must be resolved to a plant's rule first
            colour_evidence(np.ones((5, 5), bool), np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5)), "by_plant")


if __name__ == "__main__":
    unittest.main()
