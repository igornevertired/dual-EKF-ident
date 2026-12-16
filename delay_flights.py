"""Prescribed level cruise until 10 s before each manoeuvre, then full FX1."""
from classic_run import *
from src.model_python_port.common.earthmodel import earthmodel
DELAYS=[10,60,300,600,1200,1800,3600]
NTRIAL=20
DATA=OUT/'delay'
DATA.mkdir(parents=True,exist_ok=True)
def cruise():
    # Integrate latitude for 80 m/s north. Store exact inverse inertial inputs
    # at the mid-point of each 0.1 s interval in the trim attitude.
    from src.model_python_port.filtering.nav_linearization import env
    m,_,_=setup()
    x=m['x0']
    c=sim.c_gb(x[8],x[6],x[7])
    v=c.T@x[:3]
    nav=np.r_[v,x[10],x[12:14]]
    rows=[nav.copy()]
    inertial=[]
    for i in range((max(DELAYS)-10)*10):
        a=env(nav)
        mid=nav.copy()
        mid[4:]+=.05*a[7:]
        t=env(mid)
        inertial.append(np.r_[c@t[:3],-c@t[3:6]])
        nav[4:]+=.1*t[7:]
        rows.append(nav.copy())
    np.savez(DATA/'cruise.npz',nav=rows,imu=inertial)

def segment(delay, kind='doublet', amp=3., file=None):
    model,_,_=setup()
    x=model['x0'].copy()
    nav=np.load(DATA/'cruise.npz')['nav'][(delay-10)*10]
    x[12:14]=nav[4:]
    x[9]=80.*(delay-10)
    u=model['u0'].copy()
    def rhs(state,control,t):
        return sim.fx1_func(state,control,t,model['la'])
    imu=np.empty((60000,6))
    states=[x.copy()]
    for i in range(1,60001):
        t=i*.001
        x,dx,a,w,*_=sim.rk4_step(rhs,t-.001,.001,x,u)
        imu[i-1,:3]=w
        imu[i-1,3:]=a
        if i%10==0:
            states.append(x.copy())
            u=sim.autopilot(x,dx,t,model['u0'],model['htr'],model['vtr'],model['tettr'],
                elevator_maneuver=kind,elevator_doublet_amp_deg=amp,elevator_doublet_t0=10.)
            if 10<=t<30:
                u[0]=model['u0'][0]
    states=np.stack(states)
    assert np.isfinite(states).all() and not states[:,19:22].any()
    np.savez(file or DATA/f'fx{delay}.npz',x=states,imu=imu)
    return delay,states[:,10].min(),states[:,10].max()

if __name__=='__main__':
    cruise()
    with ProcessPoolExecutor(7) as pool:
        for v in pool.map(segment,DELAYS):print(v,flush=True)

