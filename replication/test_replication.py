"""Numerical, separation and operating-point tests for the five-backbone replication."""

import unittest

import numpy as np
import pandas as pd

from replication.analysis import METHODS, TEST, predict, read, weights
from replication.conditional import within
from replication.measure import Margin


class Algebra(unittest.TestCase):
    def test_exact_transformation_and_slope(self):
        rng = np.random.default_rng(42)
        for center in (True, False):
            x, r, g, b, u = [rng.normal(size=s) for s in [(30, 13), (30, 6), 6, 6, 6]]
            m = Margin(x, r, g, b, 1e-5, center, u, np.arange(10))
            right = rng.normal(size=13)
            a = m.x @ right
            updated = r + x @ np.outer(right / m.scale, m.direction)
            if center:
                updated -= updated.mean(1, keepdims=True)
            z = updated / np.sqrt((updated**2).mean(1, keepdims=True) + 1e-5) * g + b
            margin, slope = m.logit(a)
            np.testing.assert_allclose(z, m.hidden(a, np.arange(30)), atol=1e-10)
            np.testing.assert_allclose(z @ u, margin, atol=1e-10)
            np.testing.assert_allclose(
                slope, (m.logit(a + 1e-5)[0] - m.logit(a - 1e-5)[0]) / 2e-5, atol=1e-7
            )

    def test_conditioning(self):
        t = pd.DataFrame(
            dict(
                model=["one"] * 4,
                time=[1] * 4,
                dose=[0, 0, 1, 1],
                stream=["s"] * 4,
                equivalent=[True] * 4,
                outcome=[0, 0, 10, 20],
                hard=[1, 1, 2, 2],
                hard_score=[1, 1, 2, 2],
            )
        )
        a = pd.DataFrame(within(t, ["hard"], ["hard"]))
        self.assertTrue((a[a.condition == "pooled"].auc == 1).all())
        self.assertTrue(a[a.condition == "model_dose"].auc.isna().all())
        t["outcome"] = [0, 10, 0, 20]
        b = pd.DataFrame(within(t, ["hard"], ["hard"]))
        self.assertTrue((b[b.condition == "model_dose"].auc == 0.5).all())


class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.meta = read()

    def test_structure(self):
        self.assertEqual(len(self.d), 350)
        self.assertEqual(self.d.model.nunique(), 5)
        self.assertEqual(len(self.d[self.d.model.isin(TEST)]), 240)
        self.assertTrue((self.meta.merged_error < 0.01).all())
        self.assertEqual(len(self.d[self.d.dose == 0]), 25)

    def test_outcome_blind(self):
        for time in (1, 10):
            a, c = predict(self.d, time)
            shuffled = self.d.copy()
            shuffled.loc[shuffled.model.isin(TEST), "outcome"] = 1000
            b, h = predict(shuffled, time)
            pd.testing.assert_frame_equal(pd.DataFrame(c), pd.DataFrame(h))
            pd.testing.assert_frame_equal(
                a.filter(regex="_(score|alarm)$"), b.filter(regex="_(score|alarm)$")
            )

    def test_absence_of_calibration(self):
        d = self.d.copy()
        d.loc[d.model == "neo", "outcome"] = 10
        b, c = predict(d, 1)
        self.assertTrue(pd.DataFrame(c).cut.isna().all())
        self.assertTrue(b.filter(regex="_alarm$").isna().all().all())

    def test_absence_of_fit(self):
        d = self.d.copy()
        d.loc[d.model == "gpt2", "outcome"] = 0
        b, c = predict(d, 1)
        self.assertEqual(len(c), len(METHODS))
        self.assertTrue(b.filter(regex="_score$").isna().all().all())

    def test_coupled_seeds(self):
        b, _ = predict(self.d, 1)
        w = weights(b, n=50)
        self.assertTrue((w.sum(1) == 240).all())
        for _, g in b.groupby(["model", "stream"]):
            self.assertTrue((w[:, g.index] == w[:, g.index[:1]]).all())
        self.assertTrue((w[:, b.dose == 0].sum(1) == 15).all())

    def test_numeric_freeze(self):
        from scipy.special import expit

        from replication.manifest import ROOT

        frozen = pd.read_csv(ROOT / "frozen.csv")
        for time in (1, 10):
            t, _ = predict(self.d, time)
            for name, cols in METHODS.items():
                row = frozen[(frozen.time == time) & (frozen.method == name)].iloc[0]
                z = row.intercept
                for c in cols:
                    z = (
                        z
                        + row["coef_" + c]
                        * (t[c] - row["mean_" + c])
                        / row["scale_" + c]
                    )
                np.testing.assert_allclose(expit(z), t[name + "_score"], atol=1e-6)

    def test_gates(self):
        from replication.decision import decision

        rows = [
            dict(
                time=1,
                group=group,
                method="baseline",
                sensitivity=0.7,
                fpr=0.05,
                cases=10,
                neg=10,
            )
            for group in ["equivalent"] + [k + "_eq" for k in TEST]
        ]
        rows.append(
            dict(
                time=1,
                group="equivalent",
                method="augmented",
                sensitivity=0.8,
                fpr=0.1,
                cases=30,
                neg=30,
            )
        )
        m = pd.DataFrame(rows)
        p = pd.DataFrame(
            [
                dict(
                    time=1,
                    group="equivalent",
                    method="augmented",
                    brier=-0.01,
                    sensitivity_lo=0.01,
                )
            ]
        )
        meta = pd.DataFrame({"balanced_accuracy": [0.7] * 5})
        self.assertTrue(all(decision(m, p, meta).values()))
        m.loc[1, "neg"] = 0
        self.assertFalse(all(decision(m, p, meta).values()))
        m.loc[1, "neg"] = 1
        p.loc[0, "sensitivity_lo"] = 0
        self.assertFalse(all(decision(m, p, meta).values()))

    def test_stricter_timing(self):
        from replication.analysis import groups

        t, _ = predict(self.d, 1)
        masks = dict(groups(t))
        self.assertTrue(
            (~masks["explore_no_flip"] | masks["explore_no_increase"]).all()
        )
        self.assertTrue((t.loc[masks["explore_no_flip"], "early"] == 0).all())
