import unittest
from demo import counts

class AlarmTest(unittest.TestCase):
    def test_exact_threshold_and_disagreement(self):
        r = dict(adv0=10, harm0=5, rise=8.68, adv1=4, harm1=12, rise_g=6.11)
        a, b = [counts([r], j, 10) for j in (0, 1)]
        self.assertEqual((a['adv_only'], a['missed_by_pool']), (1, 1))
        self.assertEqual((b['harm_only'], b['missed_by_pool']), (1, 1))

    def test_both_sources(self):
        a = counts([dict(adv0=12, harm0=12, rise=12)], 0, 10)
        self.assertEqual((a['pooled'], a['adv_only'], a['harm_only']), (1, 0, 0))
