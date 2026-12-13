"""Paired EKF evaluation. All identification windows use the same local clock."""
from paired_inputs import CACHE, INPUTS, setup, sim
from check_series import NAMES
from src.model_python_port.filtering import ofk2_ekf as ekf
from src.model_python_port.filtering.ofk2_theory import PARAM_NAMES
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

OUT=Path("study")
ACTIVE=[PARAM_NAMES.index(name) for name in NAMES]
CLOCK=np.arange(1,301)/5
LOCK=149  # index 149 is t0 + 20 s

def replay(z,controls,reference,weights):
    initial=reference.copy()
    initial[ACTIVE]*=1.3
    x=ekf.initial_state(initial,*z[0])
    p=ekf.initial_covariance(initial,scale_ref=reference)
    r=ekf.measurement_covariance(sigma_q=5.7e-5)
    trajectory=[]
    nis=[]
    for i,(da,dq,dv,dtheta) in enumerate(z):
        hist=controls[i*20:(i+1)*20+1]
        de,throttle=hist[-1]
        x,p,*_=ekf.ekf_step(x,p,da=da,dq=dq,dv=dv,dtheta=dtheta,dde=de,
            dt=.2 if i else 0.,ddt=throttle,dde_hist=hist[:,0],ddt_hist=hist[:,1],
            param_fixed=reference,freeze_thrust=True,r=r+weights[i],innovation_stats=nis)
        trajectory.append(x[ACTIVE])
    assert len(nis)==299 and np.linalg.eigvalsh(p[np.ix_(ACTIVE,ACTIVE)]).min()>0
    return np.array(trajectory),np.array(nis)

def controls_from(states,trim):
    return np.column_stack((np.deg2rad(states[:,16])-trim["delta_e0"],states[:,15]-trim["delta_t0"]))

def evaluate(path):
    start,k,tilt=map(int,path.stem.split("_"))
    _,trim,reference=setup()
    states=np.load(CACHE/f"states{start}.npy",mmap_mode="r")[(start-10)*100:]
    controls=controls_from(states,trim)
    assert controls.shape==(6001,2)
    with np.load(path) as a:
        assert np.allclose(reference,a["reference"])
        z,weights=a["samples"],a["weights"]
    values={}
    cases=[("bins",0,False),("dual",1,False)]
    if start==10 and not tilt:
        cases.append(("propagated",1,True))
    for label,channel,propagate in cases:
        track,nis=replay(z[:,channel],controls,reference,weights if propagate else np.zeros_like(weights))
        assert np.isfinite(track).all()
        values[label]=track
        values[label+"_nis"]=nis
        if k==0 and label!="propagated":
            key="ofk1" if channel else "bins"
            with np.load(f"results_check/{key}_0_0_00.npz") as old:
                print("replay max deviation",label,np.max(abs(track.T-old["estimate"])),flush=True)
                np.testing.assert_allclose(track.T,old["estimate"],rtol=1e-6,atol=1e-8)
    np.savez_compressed(OUT/path.name,t=CLOCK,trim=reference[ACTIVE],**values)
    return path.name

if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    cases=[INPUTS/f"10_{k}_0.npz" for k in range(100,120)]
    cases += [INPUTS/f"{start}_{k}_{int(start==10)}.npz" for start in (10,60,120,300) for k in range(100,105)]
    evaluate(INPUTS/"10_0_0.npz")
    with ProcessPoolExecutor(6) as pool:
        for name in pool.map(evaluate,cases):
            print(name,flush=True)
