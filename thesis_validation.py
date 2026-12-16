"""Paired validation with the stock 24-component identifier. Run from repository root."""
from delay_flights import DATA,segment,ProcessPoolExecutor,np,setup,sim,controls_from,prior,ACTIVE,NAMES,ekf
from pathlib import Path
import csv
D=Path('docs/thesis_validation')
D.mkdir(parents=True,exist_ok=True)
SEEDS=range(7900,7920)
def flight(pair):
    original=sim.autopilot
    def control(x,dx,t,u0,*args,**kwargs):
        u=original(x,dx,t,u0,*args,**kwargs)
        if pair and 20<=t<25:
            u[1]=u0[1]+(-5 if t<22.5 else 5)
        return u
    sim.autopilot=control
    try:return segment(1200,'doublet',5.,file=DATA/f'confirm{pair}.npz')
    finally:sim.autopilot=original
def trial_pair(k):
    from delay_run import trial
    trial(k,[(1200,DATA/f'confirm{i}.npz') for i in range(2)],DATA/f'test{k}.npz')
    m,tr,_=setup()
    z=np.load(DATA/f'test{k}.npz')['z']
    output=[]
    for i in range(2):
        s=np.load(DATA/f'confirm{i}.npz')['x']
        ref=sim.theory_vector(sim.ofk2_jacobian_at_trim(s[0],m['u0'],m['la'],thetatr=float(m['thetatr'])))
        par=ref.copy()
        par[ACTIVE]=prior(ref,k)[ACTIVE]
        hist=controls_from(s,tr)[20*np.arange(1,300)[:,None]+np.arange(21)]
        for y in z[i,:,:,:4].transpose(1,0,2):
            x=ekf.initial_state(par,*y[0])
            p=ekf.initial_covariance(par)
            rows=[]
            for j,(a,q,v,t) in enumerate(y):
                if j:
                    h=hist[j-1]
                    x,p,*_=ekf.ekf_step(x,p,da=a,dq=q,dv=v,dtheta=t,dde=h[-1,0],ddt=h[-1,1],
                        dt=.2,dde_hist=h[:,0],ddt_hist=h[:,1],param_fixed=par,freeze_thrust=True)
                rows.append([100*(x[ACTIVE]-ref[ACTIVE])/abs(ref[ACTIVE]),300*np.sqrt(p.diagonal()[ACTIVE])/abs(ref[ACTIVE])])
            output.append(rows)
    return np.array(output)
if __name__=='__main__':
    from delay_run import check
    check()
    with ProcessPoolExecutor(9) as pool:
        for i in pool.map(flight,[0,1]):print(i,flush=True)
        a=np.array(list(pool.map(trial_pair,SEEDS)))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(abs(a[:,:,0,0]),30.)
    np.testing.assert_allclose(a[:,:2,:99],a[:,2:,:99],atol=1e-8)
    x=np.load(DATA/'confirm1.npz')['x']
    elevator=np.rad2deg(controls_from(x,setup()[1])[:,0])
    np.savez_compressed(D/'results.npz',runs=a,seeds=list(SEEDS),names=NAMES,elevator=elevator)
    e=abs(a[:,:,-1,0]);b=a[:,:,-1,1]
    print(e.mean(0),e.mean((0,2)),(e<=b).sum(0))
    with open(D/'results.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','doublets','filters','mean_abs_pct',*NAMES,'within_3sigma'])
        for j,k in enumerate(SEEDS):
            for i in range(4):writer.writerow([k,i//2+1,i%2+1,e[j,i].mean(),*e[j,i],(e[j,i]<=b[j,i]).sum()])

