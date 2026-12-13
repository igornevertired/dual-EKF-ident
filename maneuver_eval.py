from maneuver_flights import CASES,ROOT,CACHE,setup,np,ProcessPoolExecutor
from identify import ACTIVE,ekf,controls_from,NAMES
import time
OUT=ROOT/'results'
def evaluate(name):
    _,trim,ref=setup()
    hold=CASES[name][-1]
    states=np.vstack((np.load(CACHE/'states120.npy')[11000:12000],np.load(ROOT/f'{name}.npz')['states']))
    u=controls_from(states,trim)
    z=np.stack([np.load(ROOT/f'{name}_{k}.npy') for k in range(200,220)],axis=1).reshape(300,40,4)
    est=ACTIVE if hold else ACTIVE+[ekf._I_XDT]
    assert set(est)==set(ekf._ESTIMATED)-({ekf._I_XDT} if hold else set())
    cols=np.array(est+[20,21,22,23])
    initial=ref.copy()
    initial[est]*=1.3
    x=np.array([ekf.initial_state(initial,*obs) for obs in z[0]])
    p0=ekf.initial_covariance(initial,scale_ref=ref)
    _,p0=ekf._pin_frozen(x[0],p0,ref,[i for i in range(20) if i not in est])
    p=np.broadcast_to(p0,(40,24,24)).copy()
    r=ekf.measurement_covariance(sigma_q=5.7e-5)
    q=ekf.process_noise(.2)
    h=ekf._meas_jacobian()
    track=[];sd=[]
    for i in range(300):
        if i:
            hist=u[i*20:(i+1)*20+1]
            eps=1e-6*np.maximum(1,abs(x[:,cols]))
            idx=np.arange(len(cols))
            xb=np.repeat(x[:,None,:],1+2*len(cols),axis=1)
            xb[:,1+2*idx,cols]+=eps
            xb[:,2+2*idx,cols]-=eps
            y=ekf._propagate_hist_batch(xb.reshape(-1,24),.2,hist[:,0],hist[:,1]).reshape(xb.shape)
            f=np.broadcast_to(np.eye(24),p.shape).copy()
            f[:,:,cols]=((y[:,1::2]-y[:,2::2])/(2*eps[:,:,None])).swapaxes(1,2)
            xp=y[:,0,:]
            pp=f@p@f.swapaxes(1,2)+q
            pp=(pp+pp.swapaxes(1,2))*.5
            ph=pp@h.T
            s=h@ph+r
            s=.5*(s+s.swapaxes(1,2))
            gain=np.linalg.solve(s,ph.swapaxes(1,2)).swapaxes(1,2)
            delta=z[i]-xp[:,20:]
            x=xp+(gain@delta[...,None])[...,0]
            ik=np.eye(24)-gain@h
            p=ik@pp@ik.swapaxes(1,2)+gain@r@gain.swapaxes(1,2)
            p=(p+p.swapaxes(1,2))*.5
        track.append(x[:,ACTIVE])
        sd.append(np.sqrt(p[:,ACTIVE,ACTIVE]))
    a=np.array(track).reshape(300,20,2,8)
    b=np.array(sd).reshape(a.shape)
    assert np.isfinite(a).all() and (b>0).all()
    if name in ('d3','d5','auto3'):
        x=ekf.initial_state(initial,*z[0,1])
        p=ekf.initial_covariance(initial,scale_ref=ref)
        for i,obs in enumerate(z[:,1]):
            hist=u[i*20:(i+1)*20+1]
            x,p,*_=ekf.ekf_step(x,p,da=obs[0],dq=obs[1],dv=obs[2],dtheta=obs[3],dde=hist[-1,0],ddt=hist[-1,1],dt=.2 if i else 0.,dde_hist=hist[:,0],ddt_hist=hist[:,1],param_fixed=ref,freeze_thrust=hold,r=r)
            np.testing.assert_allclose(x[ACTIVE],a[i,0,1],rtol=1e-6,atol=1e-8)
            np.testing.assert_allclose(np.sqrt(p[ACTIVE,ACTIVE]),b[i,0,1],rtol=1e-6,atol=1e-8)
    np.savez_compressed(OUT/f'{name}.npz',estimate=a,sigma=b,ref=ref[ACTIVE],names=NAMES,t=110+np.arange(1,301)/5)
    return name,abs(a[-1]/ref[ACTIVE]-1).mean(axis=(0,2))*100
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        jobs=[]
        for name in CASES:
            while not all((ROOT/f'{name}_{k}.npy').exists() for k in range(200,220)):
                time.sleep(2)
            jobs.append(pool.submit(evaluate,name))
        for job in jobs:
            print(job.result(),flush=True)
