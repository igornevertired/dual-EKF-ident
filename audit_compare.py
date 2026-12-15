"""Matched tests, held-out IMU/GNSS and priors, frozen settings before comparison."""
from still_check import *
from audit_inputs import SEEDS,TEST,tag
D=Path('docs/audit')
D.mkdir(exist_ok=True,parents=True)
CONFIGS=['paired','separate','white','white_individual','aux','bias_off']
GROUPS=[0,9100]


def load(c,version):
    name='obs' if version=='legacy' else 'checked'
    with np.load(OUT/f'{name}_{tag(c,True)}.npz') as f:
        return f['samples']


def calibration_set(version):
    return np.stack([load(c,version) for c in DIP_CAL])-truth(0)[None,:,None]


def history(w):
    with np.load(OUT/f'flight{w}.npz') as f:
        assert not f['wind'].any()
        u=controls_from(f['states'][1000:],trim)
    return u[20*np.arange(1,300)[:,None]+np.arange(21)]


def score(task):
    w,mode,version=task
    test=[c for c in TEST if c[0]==w]
    z=np.stack([load(c,version) for c in test]).transpose(0,2,1,3)
    y=truth(w)
    initial=np.stack([prior(ref,c[1]) for c in test])
    n=len(z)
    if mode=='ideal':
        z=np.broadcast_to(y,(n,2,300,4))
    if mode=='recenter':
        # Diagnostic only, offline truth for removing each record's constant offset.
        z=z-(z-y).mean(2,keepdims=True)
    cal=calibration_set('legacy' if mode=='frozen' else version)
    if mode=='white_cross':
        cal=cal[:,:,::-1].copy()
        mode_used='white_individual'
    else:
        mode_used=mode
    logs=[]
    e,p,nis=solve(z.reshape(-1,300,4),np.repeat(initial,2,axis=0),np.tile([0,1],n),
                  mode_used,u=history(w),cal_errors=cal,logs=logs)
    assert np.isfinite(e).all()
    def pairs(a):
        return a.reshape(n,2,*a.shape[1:])
    est,bias=[pairs(np.stack(v,axis=1)) for v in zip(*logs)]
    np.savez(OUT/f'audit_{w}_{mode}_{version}.npz',e=pairs(e),p=pairs(p)[:,:,-1],
             nis=pairs(nis).mean(-1),nav=z-y,post=est-y,b=bias)
    print(w,mode,version,abs(pairs(e)[:,:,-1]/target).mean((0,2))*100,flush=True)


def get(w,mode,version='fixed'):
    with np.load(OUT/f'audit_{w}_{mode}_{version}.npz') as d:
        return dict(d)


def jobs(which):
    return [(w,m,which) for w in GROUPS for m in (CONFIGS+['ideal','recenter','frozen','white_cross'] if which=='fixed' else ['paired','white_individual'])]


if __name__=='__main__':
    import sys
    versions=sys.argv[1:] or ['legacy','fixed']
    assert not set(SEEDS)&{k for w,k,s in DIP_CAL+CASES}
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(score,[j for v in versions for j in jobs(v)]))
