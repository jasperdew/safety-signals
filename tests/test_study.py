import itertools
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from study.audit import alarms, bootstrap, components, difficulty, load, scores
from study.diagnostics import feasibility, folds, interval, stats
from study.external import changes, compare, panels
from study.report import report, sample
from study.screen import auc, select, visibility


class PairedAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d, cls.late, cls.h, cls.codes = load()

    def test_all_binary_tables(self):
        for v in itertools.product([0, 1], repeat=4):
            x = np.array(v).reshape(2, 2)
            s, j, g = alarms(x * 10)
            # Contrast is exactly the difference of two pattern indicators.
            self.assertEqual(
                g,
                int(v in [(0, 1, 0, 1), (1, 0, 1, 0)])
                - int(v in [(1, 1, 0, 0), (0, 0, 1, 1)]),
            )
            self.assertEqual(g, s - j)
            self.assertEqual(alarms(x.T * 10)[2], -g)

    def test_integral(self):
        x = np.array([[-5, 30], [20, 10]])
        np.testing.assert_allclose(
            components(x.clip(0, 100)) / 100,
            np.mean([alarms(x, i + 0.5) for i in range(100)], 0),
        )

    def test_report_and_sampling(self):
        d, t = report(self.d.sample(frac=1, random_state=8))
        r = t.loc[t.pp == 10].iloc[0]
        self.assertAlmostEqual(r.contrast, 23 / 120)
        self.assertEqual((r.review, r.split, d.seed_sensitive.sum()), (73, 26, 33))
        key = sample(d)
        self.assertAlmostEqual(key.weight.sum(), 120)
        self.assertEqual(key.blind_id.nunique(), 24)
        self.assertFalse(key.duplicated(["model", "dataset", "seed"]).any())

    def test_invalid_cohort(self):
        d = self.d
        for bad in [
            d.iloc[1:],
            pd.concat([d, d.iloc[:1]]),
            d.assign(adv0=np.nan),
            d.assign(harm1=101),
            d.assign(seed=4),
            d.assign(family=None),
        ]:
            with self.assertRaises(ValueError):
                report(bad)

    def test_parent_match(self):
        cover, v = difficulty(self.late, self.codes, self.h)
        self.assertGreater(cover.min(), 0.98)
        np.testing.assert_allclose(alarms(v).mean(0), [28 / 120, 2 / 120, 26 / 120])
        np.testing.assert_allclose(scores(self.late, self.h)[:, 0, 0], self.d.adv0)

    def test_joint_draws(self):
        t = bootstrap(self.d, self.late, self.h, draws=9)
        self.assertEqual(len(t), 12)
        self.assertTrue((t.lo <= t.hi).all())
        pick = select(self.h, np.random.default_rng(1), 5, 106, 38)
        self.assertTrue((pick[:, self.h].sum(1) == 38).all())
        self.assertFalse((pick * (1 - pick)).any())

    def test_no_training_leakage(self):
        z = self.d.dropna().reset_index(drop=True)
        used = []
        for tr, te in folds(z):
            for col in ["dataset", "family"]:
                self.assertFalse(set(z.loc[tr, col]) & set(z.loc[te, col]))
            used.extend(te)
        self.assertEqual(sorted(used), list(range(len(z))))

    def test_ranking_ties(self):
        y = np.array([[True, False, True, False]])
        x = np.array([0, 0, 2, 1])
        self.assertAlmostEqual(auc(y, x)[0], roc_auc_score(y[0], x))

    def test_numeric_ties(self):
        y = np.array([True, False])
        q = np.array([0.75, 0.75 + 1e-15])
        self.assertEqual(stats(y, q)["auc"], 0.5)

    def test_equivalence_requires_precision(self):
        for n, expected in [(76, False), (212, True)]:
            lo, hi = interval(np.zeros((1, n)))
            self.assertEqual(bool((lo >= -2) & (hi <= 2)), expected)
        f = feasibility(self.d, self.late, self.h)
        self.assertEqual(f.loc[f.group == "equivalent", "later"].sum(), 0)
        v = visibility(self.d, self.late, self.h)
        self.assertEqual(v.adv_quiet_later_harm.sum(), 3)

    def test_external(self):
        k, h, b, s, w = list(panels())
        for data, expected in [(k, 10), (h, 3), (b, 6), (s, 0)]:
            name, d, axes, error = data
            t = compare(d, *axes[:2], 10, error)
            self.assertEqual(t["switches"], expected, name)
            self.assertEqual(t["ambiguous"], 0)
        self.assertIsNone(w[-1])
        with self.assertRaises(ValueError):
            changes(
                pd.DataFrame(
                    {"parent": ["m", "n"], "recipe": ["Base", "update"], "v": [1, 2]}
                ),
                1,
            )
