import unittest
from classic_weather import *
from classic_run import setup,propagate
from src.model_python_port.filtering.ofk2_theory import _long_rates


class Weather(unittest.TestCase):
    def test_force_rotation(self):
        m = setup()[0]
        x = m['x0'].copy()
        a = x[8]
        axes = [[-np.sin(a),-np.cos(a),0],[np.cos(a),-np.sin(a),0]]
        for j,axis in enumerate(axes):
            def physical(t):
                x[19:22] = np.asarray(axis)*t
                return np.array(_long_rates(x,m['u0'],m['la']))
            grad = (physical(.01)-physical(-.01))/.02
            s = np.zeros((1,7))
            s[0,4+j] = 1
            g = rates(ref[None],s,np.zeros((1,2)),np.zeros(1))[0,:4]
            np.testing.assert_allclose(g,grad,atol=2e-6)

    def test_zero_and_decay(self):
        x = np.zeros((2,N))
        x[:,:20] = ref
        x[:,20:24] = .01
        h = np.random.default_rng(42).normal(size=(2,21,2))*.01
        np.testing.assert_allclose(dynamics(x,h)[:,:4],propagate(x[:,:24],h)[:,20:],atol=1e-12)
        x[:,24:27] = 1
        new,f = predict(x,h,np.eye(4)*.5)
        np.testing.assert_allclose(new[:,24:26],np.exp(-DT/TAU),atol=1e-10)
        np.testing.assert_allclose(new[:,26],1.)
        np.testing.assert_allclose(f[:,25,25],np.exp(-DT/TAU),atol=1e-8)

    def test_shared_identical(self):
        # Equality is an invariant for any identical inputs. No dependence on an
        # on-disk campaign or its navigation-cache version.
        rng = np.random.default_rng(6000)
        z = rng.normal(size=(300,2,4))*[1e-5,2e-5,1e-3,1e-5]
        u = rng.normal(size=(6001,2))*[1e-5,1e-4]
        with np.load(DOC/'calibration.npz') as cfg:
            x,p,v = replay(np.stack([z[:,0]]*2),np.stack([u]*2),np.stack([prior(ref,6000)]*2),
                           np.arange(2),cfg,'shared','dip')
        for a in (x,p,v):
            np.testing.assert_allclose(a[0],a[1],atol=1e-11)


if __name__=='__main__':
    unittest.main()
