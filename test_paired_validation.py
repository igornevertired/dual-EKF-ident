"""Fast checks, no cached flights required. Run python -m unittest test_paired_validation."""
import unittest
from validation_eval import ACTIVE, CASES, MODES, ekf, np, prior, setup
from validation_flights import atmosphere
from validation_report import paired_stats


class PairedValidationTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(CASES)), 140)
        self.assertEqual(len(MODES), 6)
        self.assertEqual(len(set(k for _, k, _ in CASES[:100])), 100)
        self.assertEqual(set(w for w, _, _ in CASES[:100]), set(range(1,6)))

    def test_atmosphere(self):
        self.assertFalse(atmosphere(0,100).any())
        np.testing.assert_array_equal(atmosphere(1,100),atmosphere(1,100))
        self.assertFalse(np.array_equal(atmosphere(1,100),atmosphere(2,100)))

    def test_no_initial_prediction_or_true_fixed_values(self):
        ref = setup()[2]
        params = prior(ref,0)
        np.testing.assert_allclose(abs(params[ACTIVE]/ref[ACTIVE]-1),.3)
        self.assertNotEqual(params[19],ref[19])
        x = ekf.initial_state(params)
        p = ekf.initial_covariance(params)
        nis = []
        for dt in (0.,.2):
            x,p,*_ = ekf.ekf_step(x,p,da=.001,dq=.0002,dv=.01,dde=.001,dt=dt,
                param_fixed=params,freeze_thrust=True,innovation_stats=nis)
            if not dt:
                np.testing.assert_array_equal(x[:20],params)
                self.assertEqual(len(nis),0)
            self.assertEqual(x[19],params[19])
            self.assertFalse(p[19].any())
        self.assertEqual(len(nis),1)

    def test_cluster_interval(self):
        groups = np.repeat(np.arange(5),20)
        stats = paired_stats(np.full(100,10.),np.full(100,8.),groups)
        np.testing.assert_allclose(stats,[100,10,8,20,100,2,2,2,5])


if __name__ == '__main__':
    unittest.main()
