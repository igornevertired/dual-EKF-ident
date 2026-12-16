from thesis_validation import *
from time import perf_counter_ns
import json
d=np.load(D/'detail.npz')
a=np.load(D/'results.npz')['runs']
ref=d['ref']
t=np.arange(1,301)/5-10
def replay(k):
    m,tr,_=setup()
    s=np.load(DATA/'confirm1.npz')['x']
    r=sim.theory_vector(sim.ofk2_jacobian_at_trim(s[0],m['u0'],m['la'],thetatr=float(m['thetatr'])))
    u=controls_from(s,tr)[20*np.arange(1,300)[:,None]+np.arange(21)]
    y=np.load(DATA/f'test{k}.npz')['z'][1,:,1,:4]
    par=r.copy();par[ACTIVE]=prior(r,k)[ACTIVE]
    x=ekf.initial_state(par,*y[0]);p=ekf.initial_covariance(par)
    nis=[];timing=[]
    for i,h in enumerate(u,1):
        alpha,q,v,theta=y[i]
        start=perf_counter_ns()
        x,p,*_=ekf.ekf_step(x,p,da=alpha,dq=q,dv=v,dtheta=theta,dde=h[-1,0],ddt=h[-1,1],
           dt=.2,dde_hist=h[:,0],ddt_hist=h[:,1],param_fixed=par,freeze_thrust=True,innovation_stats=nis)
        timing.append((perf_counter_ns()-start)/1e6)
    diff=x[ACTIVE]-ref
    np.testing.assert_allclose(100*diff/abs(ref),a[k-7900,3,-1,0],atol=1e-8)
    return timing,nis,float(diff@np.linalg.solve(p[np.ix_(ACTIVE,ACTIVE)],diff))
if __name__=='__main__':
    times,nis,nees=zip(*(replay(k) for k in SEEDS))
    report=dict(count=np.size(times),mean=np.mean(times),p99=np.percentile(times,99),maximum=np.max(times),nis=np.mean(nis),nees=np.mean(nees))
    print(report)
    (D/'timing.json').write_text(json.dumps(report,indent=2))
    names=np.load(D/'results.npz')['names']
    x=ref+abs(ref)*a[0,3,-1,0]/100
    print(np.c_[ref,x,a[0,3,-1,0],a[0,3,-1,1]].round(6))
    print('obs rms',np.sqrt(np.mean(d['errors']**2,0))*[180/np.pi,180/np.pi,1,180/np.pi])
    print('relative estimates',abs(a[:,3,[49,74,99,124,149,299],0]).mean((0,2)))
