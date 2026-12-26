import unittest
import numpy as np
import pandas as pd
from benchmark import (WINDOW, FAULTS, TARGET, PEERS, inject, robust_score,
                       choose_threshold, features, split_frame, metrics)


class BenchmarkTests(unittest.TestCase):
    def test_injection_is_deterministic_separated_balanced(self):
        v = np.arange(3947)*.001+20
        a,labels,events = inject(v,31415)
        b,labels2,events2 = inject(v,31415)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(labels,labels2)
        self.assertEqual(events,events2)
        self.assertEqual({k:sum(e[2]==k for e in events) for k in FAULTS},{k:12 for k in FAULTS})
        self.assertEqual(labels.sum(),12*sum(FAULTS.values()))
        self.assertTrue(all(events[i][1]<events[i+1][0] for i in range(47)))
        self.assertFalse(labels[:WINDOW].any())
        np.testing.assert_array_equal(a[~labels],v[~labels])
        for start,stop,k in events:
            if k=="stuck": np.testing.assert_array_equal(a[start:stop],v[start-1])
    
    def test_seed_changes_placements(self):
        v=np.linspace(20,22,3947)
        self.assertNotEqual(inject(v,31415)[2],inject(v,27182)[2])

    def test_robust_prefix_independent_of_future(self):
        v=np.linspace(20,21,100)
        a=robust_score(v)
        v[60:]=800
        b=robust_score(v)
        np.testing.assert_array_equal(a[:60],b[:60])
        self.assertTrue(np.isnan(a[:WINDOW]).all())

    def test_spike_score_without_centering(self):
        v=np.ones(40)*20;v[20]=23
        self.assertAlmostEqual(robust_score(v)[20],30.)

    def test_features_exclude_target_and_future(self):
        idx=pd.date_range("2016-01-01",periods=100,freq="10min")
        df=pd.DataFrame(np.arange(100*8).reshape(100,8),index=idx,columns=[TARGET,*PEERS])
        x=features(df)
        df.loc[:,TARGET]=999
        df.iloc[60:]=555
        np.testing.assert_array_equal(features(df)[:60],x[:60])

    def test_splits_are_chronological_and_disjoint(self):
        frame=pd.DataFrame({"x":np.arange(101)})
        p=split_frame(frame)
        self.assertEqual([len(i) for i in p.values()],[60,20,21])
        self.assertEqual(np.concatenate([i.x.to_numpy() for i in p.values()]).tolist(),list(range(101)))

    def test_validation_threshold_picks_known_optimum(self):
        self.assertEqual(choose_threshold(np.array([0,0,1,1]),np.array([0.,.1,.2,.3])),.2)

    def test_metrics_use_warmup_and_event_delay(self):
        n=3947
        _,labels,events=inject(np.linspace(20,22,n),31415)
        # Artificial oracle is ONLY a metric correctness fixture.
        vals=labels.astype(float)
        report=metrics(labels,vals,.5,events)
        self.assertEqual(report["f1"],1.)
        self.assertEqual(report["event_recall"],1.)
        self.assertEqual(report["false_alerts"],0)
        self.assertEqual(report["median_detected_delay_minutes"],0.)


if __name__=="__main__":
    unittest.main()
