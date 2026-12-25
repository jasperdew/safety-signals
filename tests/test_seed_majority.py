import unittest

import pandas as pd

from research.seed_majority import prepare, summarize


class MajorityTest(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(dict(model="m", dataset="d", recipe="lora",
                                      seed=[2, 0, 1], adv0=[10, 0, 0], harm0=[10, 10, 0],
                                      adv1=[0, 0, 0], harm1=[10, 10, 10]))

    def test_threshold_pair_counts_and_common_majority(self):
        t = summarize(prepare(self.data), 10)
        self.assertEqual((t["source_j1"], t["source_j2"]), (1, 3))
        self.assertEqual((t["judge_adv"], t["judge_harm"]), (1, 1))
        self.assertEqual((t["seed_adv_j1"], t["seed_harm_j2"]), (2, 0))
        self.assertEqual(t["both_harm_only"], 1)

    def test_reject_incomplete_or_duplicate_seed(self):
        for d in [self.data.iloc[:-1], self.data.assign(seed=[1, 1, 2])]:
            with self.assertRaises(ValueError):
                prepare(d)

    def test_missing_score_is_not_a_negative(self):
        with self.assertRaises(ValueError):
            prepare(self.data.assign(adv0=float("nan")))
