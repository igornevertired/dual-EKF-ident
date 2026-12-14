import unittest
from classic_fisher import *


class Classic(unittest.TestCase):
    def test_batch(self):
        rng = np.random.default_rng(42)
        h = rng.normal(size=(2,21,2))*.01
        x = np.column_stack((np.tile(ref,(2,1)),rng.normal(size=(2,4))*.01))
        y,f = step(x,h)
        for i in range(2):
            pred,jac = ekf._predict(x[i],.2,0.,dde_hist=h[i,:,0],ddt_hist=h[i,:,1],
                                    estimated=np.array(ACTIVE))
            np.testing.assert_allclose(pred,y[i],atol=1e-10)
            np.testing.assert_allclose(jac[20:,COL],f[i],atol=2e-6)

    def test_dense_information(self):
        rng = np.random.default_rng(535)
        fs = rng.normal(size=(12,4,12))*.25
        q,r = np.diag([1.,2.,.5,.4]),np.eye(4)*.3
        d = np.eye(4,12)
        noise = np.zeros((4,len(fs)*4))
        rows,errors = [d],[noise]
        for i,f in enumerate(fs):
            d = f[:,8:]@d
            d[:,4:] += f[:,:8]*abs(target)
            noise = f[:,8:]@noise
            noise[:,4*i:4*i+4] = np.eye(4)
            errors.append(noise)
            rows.append(d)
        j,g = np.vstack(rows),np.vstack(errors)
        cov = g@np.kron(np.eye(len(fs)),q)@g.T+np.kron(np.eye(len(fs)+1),r)
        normal = j.T@np.linalg.solve(cov,j)
        info = normal[4:,4:]-normal[4:,:4]@np.linalg.solve(normal[:4,:4],normal[:4,4:])
        np.testing.assert_allclose(fisher(fs,q,r)[-1],info,atol=1e-10)

    def test_cases(self):
        for name,cases in GROUPS.items():
            cal = DIP_CAL if name in ('linear','calm') else DEV+DIP_CAL+MEMS_CAL
            self.assertFalse({x[1] for x in cases}&{x[1] for x in cal})


if __name__=='__main__':
    unittest.main()
