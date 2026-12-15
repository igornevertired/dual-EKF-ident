"""Direct call to repository EKF using identical initial information, 8 targets."""
from audit_compare import *


def native(c,freeze=True):
    w,k,_=c
    y=load(c,'fixed').transpose(1,0,2)
    u=history(w)
    par=prior(ref,k)
    result=[]
    for z in y:
        x=ekf.initial_state(par,*z[0])
        p=ekf.initial_covariance(par)
        stat=[]
        for i,h in enumerate(u,1):
            a,q,v,t=z[i]
            x,p,*_=ekf.ekf_step(x,p,da=a,dq=q,dv=v,dtheta=t,dde=h[-1,0],ddt=h[-1,1],
                dt=.2,dde_hist=h[:,0],ddt_hist=h[:,1],param_fixed=par,freeze_thrust=freeze,
                innovation_stats=stat)
        assert len(stat)==299
        result.append(x[ACTIVE]-target)
    return np.stack(result)


if __name__=='__main__':
    from functools import partial
    import sys
    freeze='--free' not in sys.argv
    with ProcessPoolExecutor(7) as pool:
        out=np.stack(list(pool.map(partial(native,freeze=freeze),TEST)))
    np.save(OUT/('native_check.npy' if freeze else 'native_free.npy'),out)
    for i,w in enumerate(GROUPS):
        a,b=(abs(out[i::2]/target)*100).mean(-1).T
        print(w,a.mean(),b.mean(),np.sum(a>b),flush=True)
