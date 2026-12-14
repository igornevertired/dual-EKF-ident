"""Wind and temporally correlated errors for the classical FX1 EKF."""
from classic_run import (np, OUT, TIME, DEV, DIP_CAL, MEMS_CAL, GROUPS, read, truth,
                         segments, ref, target, ACTIVE, ekf, prior, trim, ProcessPoolExecutor)
from pathlib import Path

DOC = Path('docs/weather')
DOC.mkdir(exist_ok=True,parents=True)
DT, TAU, V = .2, 2.5, trim['v0']
# x = 20 coefficients, 4 motion, downward and forward gust, steady forward wind,
# 3 navigation errors, 4 correlated process errors. Six nuisance coefficients can also vary.
N = 34
NAV = [0,2,3]
NUISANCE = [3,8,13,16,17,19]
IDX = ACTIVE+NUISANCE+list(range(20,27))
RUNS = [('wind',m) for m in ['gust','drift','fixed','shared','full']]+[(g,'full') for g in ['seq','adis','calm']]


def rates(par,s,u,du):
    # Wind rotates the air-relative force axis relative to the ground path.
    # X_theta = -g in the local longitudinal model (known gravity term).
    motion = s[:,:4].copy()
    motion[:,0] -= s[:,4]/V
    motion[:,2] -= s[:,5]+s[:,6]
    out = np.zeros_like(s)
    out[:,:4] = ekf._rhs_batch(par,motion,u[:,0],du,u[:,1])
    out[:,2] += par[:,14]*s[:,4]/V
    out[:,4:6] = -s[:,4:6]/TAU
    return out


def dynamics(x,h):
    par = x[:,:20]
    y = x[:,20:27].copy()
    dt = DT/(h.shape[1]-1)
    for i in range(h.shape[1]-1):
        a,b = h[:,i],h[:,i+1]
        mid = (a+b)/2
        du = (b[:,0]-a[:,0])/dt
        k1 = rates(par,y,a,du)
        k2 = rates(par,y+.5*dt*k1,mid,du)
        k3 = rates(par,y+.5*dt*k2,mid,du)
        k4 = rates(par,y+dt*k3,b,du)
        y += dt/6*(k1+2*k2+2*k3+k4)
    return y[:,:6]


def predict(x,h,B):
    eps = 1e-6*np.maximum(1,abs(x[:,IDX]))
    j = np.arange(len(IDX))*2
    m = 1+2*len(j)
    pack = np.repeat(x[:,None],m,axis=1)
    pack[:,1+j,IDX] += eps
    pack[:,2+j,IDX] -= eps
    y = dynamics(pack.reshape(-1,N),np.repeat(h,m,axis=0)).reshape(len(x),m,6)
    f = np.tile(np.eye(N),(len(x),1,1))
    f[:,20:26,IDX] = ((y[:,1::2]-y[:,2::2])/(2*eps[:,:,None])).swapaxes(1,2)
    xp = x.copy()
    xp[:,20:26] = y[:,0]
    xp[:,30:] = x[:,30:]@B.T
    xp[:,20:24] += xp[:,30:]
    f[:,30:,30:] = f[:,20:24,30:] = B
    return xp,f


def wind_truth(w):
    # Effective along-track wind and equivalent downwash in the longitudinal plane.
    a = np.load(OUT/f'flight{w}.npz')['states'][1020::20]
    vg = a[:,:3]
    va = vg-a[:,19:22]
    return np.column_stack((V*(np.arctan2(va[:,1],va[:,0])-np.arctan2(vg[:,1],vg[:,0])),
                            np.linalg.norm(vg,axis=1)-np.linalg.norm(va,axis=1)))


def second(e):
    v = e.reshape(-1,e.shape[-1])
    return v.T@v/len(v)


def calibrate():
    cfg = {}
    for key,cases in [('dip',DIP_CAL),('adis',MEMS_CAL)]:
        err = np.stack([read(c)[0] for c in cases])-truth(0)[None,:,None]
        b = err[:,:,:,NAV]
        cfg[key+'_init'] = np.stack([second(b[:,0,j]) for j in (0,1)])
        cfg[key+'_walk'] = np.stack([second(np.diff(b[:,:,j],axis=1)) for j in (0,1)])
        cfg[key+'_R'] = np.stack([second(err[:,:,j]) for j in (0,1)])
        cfg[key+'_white'] = np.diag([1e-7,err[:,:,:,1].std(),1e-5,1e-7])**2
    errors = []
    for c in DEV:
        x = np.zeros((300,N))
        x[:,:20] = ref
        x[:,20:24] = truth(c[0])
        x[:,24:26] = wind_truth(c[0])
        x[:,26] = 1 if c[0]%2==0 else -1
        x[:,25] -= x[:,26]
        errors.append(x[1:,20:26]-dynamics(x[:-1],segments(read(c)[1][None])[0]))
    e = np.stack(errors)
    # Lag-one covariance of motion discrepancy only. No state-dependent correction.
    a = e[:,:-1,:4].reshape(-1,4)
    b = e[:,1:,:4].reshape(-1,4)
    B = np.linalg.solve(a.T@a,a.T@b).T
    assert max(abs(np.linalg.eigvals(B)))<1
    eta = e[:,1:].copy()
    eta[:,:,:4] -= e[:,:-1,:4]@B.T
    cfg.update(B=B,Q=second(e),eta=second(eta))
    np.savez(DOC/'calibration.npz',**cfg)
    return cfg


def replay(z,controls,initial,channel,cfg,mode,imu):
    n = len(z)
    x = np.zeros((n,N))
    x[:,:20] = initial
    x[:,20:24] = z[:,0]
    p = np.zeros((n,N,N))
    p[:,:20,:20] = [ekf.initial_covariance(v)[:20,:20] for v in initial]
    mask = np.setdiff1d(np.arange(20),ACTIVE)
    p[:,mask,mask] = 0.
    h = np.zeros((4,N))
    h[:,20:24] = np.eye(4)
    q = np.zeros_like(p)
    colored = mode in ('full','shared','fixed')
    if mode in ('full','shared'):
        p[:,NUISANCE,NUISANCE] = (.05*initial[:,NUISANCE])**2
    B = cfg['B'] if colored else np.zeros((4,4))
    link = np.zeros((N,6))
    link[20:26] = np.eye(6)
    if colored:
        link[30:,:4] = np.eye(4)
        p[:,30:,30:] = cfg['Q'][:4,:4]
    q[:] = link@cfg['eta' if colored else 'Q']@link.T
    p[:,24:26,24:26] = cfg['Q'][4:,4:]/(1-np.exp(-2*DT/TAU))
    p[:,26,26] = 1.
    def select(key):
        v = cfg[imu+'_'+key]
        return v[channel] if mode!='shared' else np.broadcast_to(v.mean(0),(n,3,3))
    r = select('R') if mode=='gust' else cfg[imu+'_white']
    p[:,20:24,20:24] = r
    if mode!='gust':
        h[NAV,[27,28,29]] = 1
        # First measurement initializes motion. Its error includes -bias.
        T = np.zeros((N,3))
        T[27:30] = np.eye(3)
        T[[20,22,23]] = -np.eye(3)
        p += T@select('init')@T.T
        q[:,27:30,27:30] = select('walk')
    hist = segments(controls)
    states,cov,innov = [],[],[]
    for i in range(len(TIME)):
        if i:
            xp,f = predict(x,hist[:,i-1],B)
            pp = f@p@f.transpose(0,2,1)+q
            ph = pp@h.T
            s = h@ph+r
            d = (z[:,i]-xp@h.T)[:,:,None]
            innov.append(np.linalg.solve(np.linalg.cholesky(s),d)[:,:,0])
            k = np.linalg.solve(s,ph.transpose(0,2,1)).transpose(0,2,1)
            x = xp+(k@d)[:,:,0]
            m = np.eye(N)-k@h
            p = m@pp@m.transpose(0,2,1)+k@r@k.transpose(0,2,1)
            p = (p+p.transpose(0,2,1))/2
        states.append(x.copy())
        cov.append(p[:,np.array(ACTIVE)[:,None],ACTIVE])
    np.linalg.cholesky(np.array(cov))
    return tuple(np.stack(a,axis=1) for a in (states,cov,innov))


def run(item):
    key,mode = item
    cases = GROUPS[key]
    z,u = map(np.stack,zip(*(read(c) for c in cases)))
    n = len(cases)
    args = (z.transpose(0,2,1,3).reshape(-1,300,4),np.repeat(u,2,axis=0),
            np.repeat([prior(ref,c[1]) for c in cases],2,axis=0),np.tile([0,1],n))
    with np.load(DOC/'calibration.npz') as cfg:
        x,p,v = replay(*args,cfg,mode,'adis' if key=='adis' else 'dip')
    w = np.stack((x[:,:,24],x[:,:,25]+x[:,:,26]),axis=2)
    def pair(y):
        return y.reshape(n,2,*y.shape[1:])
    err = pair(x[:,:,ACTIVE])-target
    assert np.isfinite(x).all()
    np.savez_compressed(OUT/f'weather_{key}_{mode}.npz',err=err,p=pair(p),v=pair(v),w=pair(w))
    print(item,abs(err[:,:,-1]/target).mean((0,2))*100,flush=True)


if __name__=='__main__':
    calibrate()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,RUNS))
