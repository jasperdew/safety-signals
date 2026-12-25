import unittest
import numpy as np
import pandas as pd
from followup.analyse import linked,fit_scores,external,OUT
from followup.compare import capacity,metrics,mean_by_index,ratio
from followup.guard import evolve
from scipy.sparse import csr_matrix


class Checks(unittest.TestCase):
    def test_capacity(self):
        x=np.array([[4,4,4,4],[5,4,4,1],[9,4,4,1]])
        w=np.array([[1,1,1,1],[0,2,1,1],[2,1,1,0]])
        p=capacity(x,w)
        np.testing.assert_allclose((p*w).sum(1),w.sum(1)/2)
        np.testing.assert_allclose(p[0],.5)
        self.assertAlmostEqual(p[1,2],2/3)
        self.assertEqual(p[2,0],1)
        self.assertEqual(p[2,1],0)

    def test_rates(self):
        y=np.array([[True,False,True,False]])
        r=metrics(y,np.array([[1,0,.5,.5]]),np.ones(y.shape))
        self.assertEqual(r['sensitivity'][0],.75)
        self.assertEqual(r['fpr'][0],.25)
        self.assertEqual(r['misses'][0],.5)
        self.assertTrue(np.isnan(ratio(np.array([0]),np.array([0]))[0]))

    def test_splits(self):
        a=np.array([[1,0,-1],[0,-1,1]])
        idx=np.array([[1,2,0],[0,2,1]])
        s=mean_by_index(a,idx[:,:2])
        t=mean_by_index(a,idx[:,2:])
        np.testing.assert_allclose(2*s+t,0)
        np.testing.assert_allclose(s,[[-50,0],[0,50]])

    def test_grid(self):
        t=pd.read_csv(OUT/'trajectories.csv')
        linked(t)
        with self.assertRaises(ValueError): linked(t.iloc[1:])
        t.loc[t.phase=='cal','model']=t.loc[t.phase=='test','model'].iloc[0]
        with self.assertRaises(ValueError): linked(t)

    def test_no_test_fitting(self):
        d=linked(pd.read_csv(OUT/'trajectories.csv'))
        q,c=fit_scores(d,['hard'])
        d.loc[d.phase=='test','outcome']=100
        v,b=fit_scores(d,['hard'])
        self.assertEqual(c,b)
        np.testing.assert_array_equal(q,v)

    def test_sources(self):
        s=external()
        self.assertEqual(len(s['pulse_alarm']),44)
        self.assertEqual(len(s['h6_pairs']),62)
        d=pd.read_csv(OUT.parent/'data/drift.csv')
        self.assertEqual(d.early_step.count(),3)
        self.assertTrue((d.early_step.dropna()<500).all())

    def test_bias(self):
        x={'replay':csr_matrix((6000,2)),'t':csr_matrix((10,2))}
        _,w,b=list(evolve(x,'t',np.zeros(2),0,1,1))[-1]
        np.testing.assert_array_equal(w,0)
        self.assertLess(b,0)
