"""Classical EKF. No learned drift or correction of state dynamics."""
from classic_inputs import *
from validation_eval import np, setup, prior, ACTIVE, ekf, TIME, NAMES
from validation_flights import sim
from identify import controls_from

COL = ACTIVE + list(range(20,24))
GROUPS = dict(calm=CALM, wind=WIND, adis=MEMS, seq=SEQUENCE, linear=CALM, common=WIND, rins=WIND, rdual=WIND)
_,trim,ref = setup()
target = ref[ACTIVE]


def read(case):
    with np.load(OUT/f'obs_{tag(case)}.npz') as f:
        return f['samples'],f['controls']


def truth(w):
    x = np.load(OUT/f'flight{w}.npz')['states'][1020::20]
    vel = np.array([sim.c_gb(s[8],s[6],s[7]).T@s[:3] for s in x])
    theta = np.arctan2(vel[:,1],np.hypot(vel[:,0],vel[:,2]))
    return np.column_stack((-np.arctan2(x[:,1],x[:,0])-trim['alpha0'],x[:,5]-trim['q0'],
                            np.linalg.norm(x[:,:3],axis=1)-trim['v0'],theta-trim['theta0']))


def segments(u):
    # Shift the encoder history by one tick, holding the last available sample.
    a = u[:,np.arange(1,300)[:,None]*20+np.arange(21)]
    return a[:,:,list(range(1,21))+[20]]


def propagate(x,h):
    return ekf._propagate_hist_batch(x,.2,h[:,:,0].T,h[:,:,1].T)


def step(x,h):
    eps = 1e-6*np.maximum(1,abs(x[:,COL]))
    pack = np.repeat(x[:,None],25,axis=1)
    j = np.arange(12)*2
    pack[:,1+j,COL] += eps
    pack[:,2+j,COL] -= eps
    y = propagate(pack.reshape(-1,24),np.repeat(h,25,axis=0)).reshape(pack.shape)
    f = (y[:,1::2,20:]-y[:,2::2,20:])/(2*eps[:,:,None])
    return y[:,0].copy(),f.transpose(0,2,1)


def moment(e):
    v = e.reshape(-1,4)
    return v.T@v/len(v)


def calibrate():
    result = {}
    for key,cases in [('dip',DIP_CAL),('adis',MEMS_CAL)]:
        e = np.stack([read(c)[0] for c in cases])-truth(0)[None,:,None]
        result[key] = np.stack([moment(e[:,:,i]) for i in range(2)])
    for key,cases in [('calm',DIP_CAL),('wind',DEV)]:
        y = np.stack([truth(c[0]) for c in cases])
        h = segments(np.stack([read(c)[1] for c in cases]))
        x = np.column_stack((np.tile(ref,(len(cases)*299,1)),y[:,:-1].reshape(-1,4)))
        err = y[:,1:].reshape(-1,4)-propagate(x,h.reshape(-1,21,2))[:,20:]
        result[key] = moment(err)
    for k,v in result.items():
        assert np.linalg.eigvalsh(v).min()>0
        print(k,np.sqrt(np.diagonal(v,axis1=-1,axis2=-2)),flush=True)
    np.savez(OUT/'classical_qr.npz',**result)


def linear_truth():
    u = controls_from(np.load(OUT/'flight0.npz')['states'][1000:],trim)
    x = np.r_[ref,truth(0)[0]][None]
    y = [x[0,20:].copy()]
    for i in range(1,300):
        x = propagate(x,u[None,i*20:i*20+21])
        y.append(x[0,20:].copy())
    return np.array(y)


def run(name):
    cases = GROUPS[name]
    n = len(cases)
    z,u = map(np.stack,zip(*(read(c) for c in cases)))
    if name=='linear':
        z += (linear_truth()-truth(0))[None,:,None]
    qr = np.load(OUT/'classical_qr.npz')
    q = qr['calm' if name in ('linear','calm') else 'wind']
    r = qr['adis' if name=='adis' else 'dip']
    if name=='common':
        r[:] = r.mean(axis=0)
    if name in ("rins","rdual"):
        r[:] = r[int(name=="rdual")].copy()
    r = np.tile(r,(n,1,1))
    z = z.transpose(1,0,2,3).reshape(300,2*n,4)
    hist = np.repeat(segments(u),2,axis=0)
    initial = np.repeat([prior(ref,c[1]) for c in cases],2,axis=0)
    x = np.column_stack((initial,z[0]))
    p = np.stack([ekf.initial_covariance(a)[np.ix_(COL,COL)] for a in initial])
    p[:,8:,8:] = r
    f = np.tile(np.eye(12),(2*n,1,1))
    estimates,covs,innov = [],[],[]
    for i in range(300):
        if i:
            x,f[:,8:] = step(x,hist[:,i-1])
            pp = f@p@f.transpose(0,2,1)
            pp[:,8:,8:] += q
            s = pp[:,8:,8:]+r
            k = np.linalg.solve(s,pp[:,8:]).transpose(0,2,1)
            v = (z[i]-x[:,20:])[:,:,None]
            innov.append(np.linalg.solve(np.linalg.cholesky(s),v)[:,:,0])
            x[:,COL] += (k@v)[:,:,0]
            m = np.eye(12)-k@np.eye(12)[8:]
            p = m@pp@m.transpose(0,2,1)+k@r@k.transpose(0,2,1)
            p = (p+p.transpose(0,2,1))/2
        estimates.append(x[:,ACTIVE].copy())
        covs.append(p[:,:8,:8].copy())
    np.linalg.cholesky(np.array(covs))
    def reshape(a):
        return np.stack(a,axis=1).reshape(n,2,len(a),-1)
    err = reshape(estimates)-target
    assert np.isfinite(err).all()
    np.savez_compressed(OUT/f'classic_{name}.npz',err=err,p=reshape(covs).reshape(n,2,300,8,8),
                        v=reshape(innov))
    print(name,abs(err[:,:,-1]/target).mean(axis=(0,2))*100,flush=True)


if __name__=='__main__':
    calibrate()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,GROUPS))
