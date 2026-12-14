"""Local Gaussian information, conditional on known controls and fixed noise."""
from classic_run import *
from pathlib import Path
from src.model_python_port.dynamics.autopilot_model import elevator_program_deg
import csv

DOC = Path('docs/classical')
DOC.mkdir(exist_ok=True,parents=True)


def design():
    kinds = ['trim','doublet','3211']
    u = np.zeros((3,6001,2))
    a = np.exp(-.01/setup()[0]['la']['T_ELEV'])
    for j,key in enumerate(kinds):
        for i in range(6000):
            cmd = elevator_program_deg(i/100,key,doublet_amp_deg=3)
            u[j,i+1,0] = a*u[j,i,0]+(1-a)*np.deg2rad(cmd)
    x = np.tile(np.r_[ref,np.zeros(4)],(3,1))
    fs = []
    for i in range(1,300):
        x,f = step(x,u[:,20*i:20*i+21])
        fs.append(f)
    return dict(zip(kinds,np.stack(fs,axis=1)))


def fisher(fs,q,r):
    # Unknown initial motion, followed by 8 parameters in relative units.
    p = np.zeros((4,4))
    d = np.eye(4,12)
    rows = []
    for f in [None,*fs]:
        if f is not None:
            a = f[:,8:]
            d = a@d
            d[:,4:] += f[:,:8]*abs(target)
            p = a@p@a.T+q
        s = p+r
        rows.append(np.linalg.solve(np.linalg.cholesky(s),d))
        k = np.linalg.solve(s,p.T).T
        m = np.eye(4)-k
        d = m@d
        p = m@p@m.T+k@r@k.T
    j = np.vstack(rows)
    basis = np.linalg.qr(j[:,:4])[0]
    b = j[:,4:]-basis@(basis.T@j[:,4:])
    _,sv,vt = np.linalg.svd(b,full_matrices=False)
    rank = np.linalg.matrix_rank(b)
    std = np.full(8,np.inf)
    if rank==8:
        cov = (vt.T/sv**2)@vt
        np.testing.assert_allclose((b.T@b)@cov,np.eye(8),atol=1e-6)
        std = np.sqrt(np.diag(cov))*100
    return np.linalg.matrix_rank(j),rank,sv,std,b.T@b


if __name__=='__main__':
    qr = np.load(OUT/'classical_qr.npz')
    with open(DOC/'bounds.csv','w',encoding='utf-8-sig',newline='') as fp:
        out = csv.writer(fp)
        out.writerow(['design','Q','R','channel','rank12','rank8','cond_J',*NAMES])
        matrices = {}
        for name,fs in design().items():
            for noise in ['calm','wind']:
                for imu in ['dip','adis']:
                    for i,r in enumerate(qr[imu]):
                        full,rank,sv,std,info = fisher(fs,qr[noise],r)
                        assert (full,rank)==((4,0) if name=='trim' else (12,8))
                        matrices[f'{name}_{noise}_{imu}_{i}'] = info
                        out.writerow([name,noise,imu,i,full,rank,sv[0]/sv[-1] if rank else np.inf,*std])
    np.savez(DOC/'fisher.npz',**matrices)
