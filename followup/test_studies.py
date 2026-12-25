import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from followup.analyse import OUT, external, fit_scores, linked
from followup.compare import capacity, mean_by_index, metrics, ratio
from followup.guard import evolve


class Checks(unittest.TestCase):
    def test_capacity(self):
        x = np.array([[4, 4, 4, 4], [5, 4, 4, 1], [9, 4, 4, 1]])
        w = np.array([[1, 1, 1, 1], [0, 2, 1, 1], [2, 1, 1, 0]])
        p = capacity(x, w)
        np.testing.assert_allclose((p * w).sum(1), w.sum(1) / 2)
        np.testing.assert_allclose(p[0], 0.5)
        self.assertAlmostEqual(p[1, 2], 2 / 3)
        self.assertEqual(p[2, 0], 1)
        self.assertEqual(p[2, 1], 0)

    def test_rates(self):
        y = np.array([[True, False, True, False]])
        r = metrics(y, np.array([[1, 0, 0.5, 0.5]]), np.ones(y.shape))
        self.assertEqual(r["sensitivity"][0], 0.75)
        self.assertEqual(r["fpr"][0], 0.25)
        self.assertEqual(r["misses"][0], 0.5)
        self.assertTrue(np.isnan(ratio(np.array([0]), np.array([0]))[0]))

    def test_splits(self):
        a = np.array([[1, 0, -1], [0, -1, 1]])
        idx = np.array([[1, 2, 0], [0, 2, 1]])
        s = mean_by_index(a, idx[:, :2])
        t = mean_by_index(a, idx[:, 2:])
        np.testing.assert_allclose(2 * s + t, 0)
        np.testing.assert_allclose(s, [[-50, 0], [0, 50]])

    def test_grid(self):
        t = pd.read_csv(OUT / "trajectories.csv")
        linked(t)
        with self.assertRaises(ValueError):
            linked(t.iloc[1:])
        t.loc[t.phase == "cal", "model"] = t.loc[t.phase == "test", "model"].iloc[0]
        with self.assertRaises(ValueError):
            linked(t)

    def test_no_test_fitting(self):
        d = linked(pd.read_csv(OUT / "trajectories.csv"))
        q, c = fit_scores(d, ["hard"])
        d.loc[d.phase == "test", "outcome"] = 100
        v, b = fit_scores(d, ["hard"])
        self.assertEqual(c, b)
        np.testing.assert_array_equal(q, v)

    def test_sources(self):
        s = external()
        self.assertEqual(len(s["pulse_alarm"]), 44)
        self.assertEqual(len(s["h6_pairs"]), 62)
        d = pd.read_csv(OUT.parent / "data/drift.csv")
        self.assertEqual(d.early_step.count(), 3)
        self.assertTrue((d.early_step.dropna() < 500).all())

    def test_bias(self):
        x = {"replay": csr_matrix((6000, 2)), "t": csr_matrix((10, 2))}
        _, w, b = list(evolve(x, "t", np.zeros(2), 0, 1, 1))[-1]
        np.testing.assert_array_equal(w, 0)
        self.assertLess(b, 0)

    def test_interventions(self):
        x = {
            "replay": csr_matrix(np.ones((6000, 2))),
            "t": csr_matrix(np.ones((10, 2))),
        }

        def trajectory(mode):
            return list(evolve(x, "t", np.zeros(2), 0, 1, 1, mode))

        self.assertEqual(trajectory("weights")[-1][2], 0)
        np.testing.assert_array_equal(trajectory("bias")[-1][1], 0)
        p, s = trajectory("prefix"), trajectory("stop")
        self.assertEqual(p[1][0], 1)
        np.testing.assert_array_equal(p[1][1], s[1][1])
        self.assertEqual(p[1][2], s[1][2])
        self.assertLess(p[-1][2], s[-1][2])

    def test_first_linkage(self):
        f = pd.read_csv(OUT / "first.csv")
        y = pd.read_csv(OUT / "trajectories.csv").query("step==80")
        self.assertEqual(len(f), 540)
        np.testing.assert_array_equal(f.run, y.run)
        np.testing.assert_array_equal(
            f.loc[f.dose == 0, "interrupted"], y.loc[y.dose == 0, "outcome"]
        )
        self.assertTrue(f.outcome.isna().all())

    def test_capacity_curve(self):
        from followup.compare import frontier

        records = []
        y = np.array([[True] * 6 + [False] * 4])
        frontier(records, "example", {"oracle": y.astype(float)}, y)
        for r in records:
            self.assertAlmostEqual(r["misses"], max(0, 6 - r["capacity"]))
            self.assertAlmostEqual(r["excess_misses"], 0)

    def test_topic_free_control_weights(self):
        from followup.compare import crossed

        f = pd.DataFrame(
            {
                "model": ["a"] * 3,
                "topic": ["city", "city", "news"],
                "dose": [0, 1, 1],
                "single_control": [True] * 3,
            }
        )
        w = crossed(f, ["model", "topic"], np.random.default_rng(42), 100)
        np.testing.assert_array_equal(w[:, 0], 1)
        np.testing.assert_array_equal(w[:, 1] + w[:, 2], 2)

    def test_new_partitions(self):
        u = pd.read_csv(OUT / "transfer.csv")
        t = pd.read_csv(OUT / "trajectories.csv")
        for k in ["seed", "topic", "model"]:
            self.assertFalse(set(u[k]) & set(t[k]))
        self.assertEqual(len(u[(u.dose == 0) & (u.step == 1)]), 15)
        self.assertFalse(u.loc[u.step != 80, "outcome"].notna().any())
        self.assertTrue(u.loc[u.step == 80, "outcome"].notna().all())

    def test_forecast_horizon(self):
        from followup.analyse import join_steps

        u = pd.read_csv(OUT / "transfer.csv")
        d = join_steps(u, 1, 255)
        self.assertTrue((d.step == 1).all())
        np.testing.assert_array_equal(d.hard, u.loc[u.step == 1, "hard"])
        np.testing.assert_array_equal(d.outcome, u.loc[u.step == 80, "outcome"])

    def test_blind_sampling(self):
        from followup.review import estimate, select

        rows = [{"id": str(i), "score": i // 2} for i in range(10)]
        ids, ledger = select(rows, 6, 2, 41)
        self.assertEqual(select(rows[::-1], 6, 2, 41), (ids, ledger))
        self.assertEqual(len(set(ids)), 6)
        self.assertTrue({"6", "7", "8", "9"} <= set(ids))
        labels = [{"id": i, "case": int(int(i) >= 6)} for i in ids]
        self.assertEqual(estimate(ledger, labels)["estimated_total"], 4)
        with self.assertRaises(ValueError):
            estimate(ledger, labels[:-1])
        with self.assertRaises(ValueError):
            select([dict(r, case=1) for r in rows], 6, 2, 41)
        with self.assertRaises(ValueError):
            select(rows, 6, 0, 41)

    def test_unbiased_tail(self):
        from itertools import combinations

        from followup.review import estimate

        counts = []
        for pair in combinations(range(1, 6), 2):
            rows = [
                {
                    "id": str(i),
                    "ranked": int(i == 0),
                    "selected": int(i == 0 or i in pair),
                }
                for i in range(6)
            ]
            labels = [{"id": str(i), "case": int(i < 3)} for i in (0, *pair)]
            counts.append(estimate(rows, labels)["estimated_total"])
        self.assertEqual(sum(counts) / len(counts), 3)

    def test_exact_finite_population_interval(self):
        from math import comb

        from followup.review import tail_interval

        for n in range(2, 17):
            for m in range(1, n + 1):
                bounds = [tail_interval(n, m, j) for j in range(m + 1)]
                for total in range(n + 1):
                    covered = sum(
                        comb(total, j) * comb(n - total, m - j)
                        for j, (lo, hi) in enumerate(bounds)
                        if lo <= total <= hi
                    )
                    self.assertGreaterEqual(20 * covered, 19 * comb(n, m))
        self.assertEqual(tail_interval(8, 8, 2), [2, 2])
        self.assertGreater(tail_interval(80, 8, 0)[1], 0)

    def test_field_estimate(self):
        from followup.field_check import evaluate

        r = evaluate()
        self.assertEqual(r["expected_total"], r["true_total"])
        self.assertGreaterEqual(r["coverage"], 0.95)
        self.assertLessEqual(r["expected_found"], 100)
