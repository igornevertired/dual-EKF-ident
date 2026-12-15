"""Numerical cross-checks against mechanization and the scalar longitudinal model."""
import unittest
from still_check import *
from paired_inputs import nav_filter
from src.model_python_port.filtering.nav_linearization import matrices,skew,NAV as state_map,NED
from src.model_python_port.navigation.bins_common import _navigation,_orientation,_quat_to_cbn
from src.model_python_port.filtering.bins_ofk_2ch import build_bins_ofk_6ch_matrices

class Audit(unittest.TestCase):
    def setUp(self):
        self.q=np.array([.95,.09,-.13,.19])
        self.q/=np.linalg.norm(self.q)
        self.c=_quat_to_cbn(self.q)
        self.nav=np.array([75.,3.,15.,500.,.87,1.1])
        self.a=np.array([1.7,9.3,-.4])
        self.f,self.g,self.h,self.r=matrices(self.a,self.c,self.nav,.1)

    def test_innovation_order(self):
        err=np.arange(15)*.01
        gps=self.nav[[4,5,3,0,2,1]]
        actual=nav_filter.build_innovation(self.nav+err[state_map],gps)
        np.testing.assert_allclose(actual,self.h@err,atol=1e-12)
        np.testing.assert_allclose(nav_filter.correct_nav_output(self.nav+err[state_map],err),self.nav)
        np.testing.assert_allclose(np.diag(nav_filter.build_measurement_covariance(np.arange(1,7))),np.array([1,2,4,5,6,3])**2)

    def test_navigation_jacobian(self):
        for j in range(15):
            e=np.eye(15)[j]*(.5 if j==14 else 1e-5)
            def rhs(d):
                n=self.nav+d[state_map]
                c=(np.eye(3)+skew(NED.T@d[:3]))@self.c
                return _navigation(self.a+d[7:10],c,n,1.)-n
            np.testing.assert_allclose((rhs(e)-rhs(-e))/(2*e[j]),self.f[state_map,j],atol=2e-8)

    def test_gyro_noise_and_transform(self):
        np.testing.assert_allclose(self.g[state_map[:3],:3],self.c)
        self.assertFalse(self.g[state_map[:3],3:].any())
        self.assertFalse(self.g[:3,:3].any())
        for axis in np.eye(3):
            def step(w):
                return _orientation(w,self.q,self.c,self.nav,1e-5)[0]
            m=(step(.1*axis)-step(-.1*axis))@self.c.T/2e-6
            np.testing.assert_allclose(m,skew(NED.T@self.g[:3,3:]@axis),atol=1e-8)

    def test_nav_isolation(self):
        args=(self.nav,np.ones(3),self.c,self.a)
        a=nav_filter.consumer_outputs(*args,np.zeros(15),feedback=False)
        b=nav_filter.consumer_outputs(*args,np.ones(15),feedback=False)
        for i,j in zip(a,b):
            np.testing.assert_array_equal(i,j)
        self.assertFalse(np.array_equal(a[0],nav_filter.consumer_outputs(*args,np.ones(15),feedback=True)[0]))

    def test_newton(self):
        cols=ACTIVE+list(range(20,24))
        h=hist()[50:52]
        x=np.tile(np.r_[ref,.015,.02,.1,-.005],(2,1))
        xp,j=jac(x,h,cols)
        for i in range(2):
            v,J=ekf._predict(x[i],.2,0.,dde_hist=h[i,:,0],ddt_hist=h[i,:,1],estimated=np.array(ACTIVE))
            np.testing.assert_allclose(xp[i],v,atol=1e-10)
            np.testing.assert_allclose(j[i],J[20:,cols],atol=2e-6)

    def test_production_filter(self):
        for lhs,rhs in zip(nav_filter.ofk_matrices(self.a,self.c,self.nav,.1),
                           (self.f,self.g,self.h,self.r)):
            np.testing.assert_array_equal(lhs,rhs)
        np.testing.assert_allclose(self.g,self.f[:,7:13])
        self.assertTrue(np.all(np.linalg.eigvalsh(self.r)>0))

    def test_corrected_records(self):
        from audit_compare import load,TEST,DIP_CAL,history
        for c in TEST+DIP_CAL:
            a,b=load(c,'legacy'),load(c,'fixed')
            np.testing.assert_array_equal(a[:,0],b[:,0])
            self.assertGreater(np.linalg.norm(a[:,1]-b[:,1]),1e-8)
            self.assertFalse(np.array_equal(b[:,0],b[:,1]))
        np.testing.assert_allclose(history(0),hist())
        self.assertGreater(np.linalg.norm(history(0)-history(9100)),.01)

    def test_same_input(self):
        z=np.stack([truth(0)]*2)
        p0=np.stack([prior(ref,14000)]*2)
        from audit_compare import calibration_set,history
        e,p,nis=solve(z,p0,np.arange(2),'paired',u=history(0),cal_errors=calibration_set('legacy'))
        for v in (e,p,nis):
            np.testing.assert_allclose(v[0],v[1],atol=1e-10)
        np.testing.assert_allclose(abs(e[:,0]/target),.30)
        np.linalg.cholesky(p)

if __name__=='__main__':
    unittest.main()
