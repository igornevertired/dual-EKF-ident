"""One realization of IMU and GNSS per pair, shared deterministic flight."""
from flight_cache import sim, CACHE, DT, STARTS
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from check_series import DiplomaIMU, G
from src.model_python_port.filtering import loosely_coupled_ofk as nav_filter
from src.model_python_port.navigation.bins_common import _quat_to_cbn
import numpy as np

INPUTS = Path("paired_data")

def setup():
    model = sim.initsim()
    x = model["x0"]
    theory = sim.ofk2_jacobian_at_trim(x,model["u0"],model["la"],thetatr=float(model["thetatr"]))
    trim = {key:float(theory[key]) for key in ("alpha0","q0","delta_e0","v0","theta0","delta_t0","h0")}
    return model,trim,sim.theory_vector(theory)

def navigation(case):
    start,k,tilt = case
    model,trim,reference = setup()
    sensors=np.load(CACHE/f"sensors{start}.npy",mmap_mode="r")
    states=np.load(CACHE/f"states{start}.npy",mmap_mode="r")
    q=model["ivk"]["Qu"].copy()
    cbn=model["ivk"]["CBN0"].copy()
    x=states[0]
    velocity=sim.c_gb(x[8],x[6],x[7]).T @ x[:3]
    nav=np.r_[velocity,x[10],x[12],x[13]]
    imu=DiplomaIMU(1000+7*k,.01,50,start+50)
    rng=np.random.default_rng(5000+11*k)
    errors=nav_filter.initial_state()
    p=nav_filter.initial_covariance(sig_gyro=np.deg2rad(.011)/3600,sig_accel=54e-6*G)
    if tilt:
        # Navigation-frame small rotation with the stated initial attitude SD.
        angles=np.random.default_rng(83000+k).normal(size=3)*[1e-5,2e-5,1e-5]
        vector=angles/2
        q=np.r_[q[0]-vector@q[1:],q[1:]+q[0]*vector+np.cross(vector,q[1:])]
        q/=np.linalg.norm(q)
        cbn=_quat_to_cbn(q)
    density=np.repeat([2e-4,8.7e-7],3)
    process=np.diag(density**2/.1)
    samples=[]
    weights=[]
    for i,reading in enumerate(sensors,1):
        w,a=imu.generate(reading[:3],reading[3:])
        q,cbn,nav,last=sim.bins_step(a,w,nav,cbn,q,DT)
        if i%100:
            continue
        x=states[i//10]
        vn,vh,ve=sim.c_gb(x[8],x[6],x[7]).T @ x[:3]
        pos,sd=sim.gnss(x[12],x[13],x[10],vn,ve,vh,rng=rng)
        f,g,h,_=nav_filter.ofk_matrices(last,cbn,nav,.1)
        pred,cov=nav_filter.kf_predict(f,g,process,errors,p,.1)
        errors,p=nav_filter.kf_update(h,nav_filter.build_measurement_covariance(sd),pred,cov,sim.build_innovation(nav,pos))
        if i%200 or i <= (start-10)*1000:
            continue
        pair=[]
        for feedback in (False,True):
            nc,wc,cc,ac=sim.consumer_outputs(nav,w,cbn,a,errors,feedback=feedback)
            sig=sim.signals_from_sensors(nc,cc,wc,ac,x[16],trim,throttle=x[15])
            pair.append([sig.da,sig.dq,sig.dv,sig.dtheta])
        samples.append(pair)
        weights.append(sim._ofk1_meas_cov(nav,w,cbn,a,errors,p,x[16],trim,x[15],0))
    assert len(samples)==300 and np.isfinite(samples).all()
    name=f"{start}_{k}_{tilt}"
    np.savez(INPUTS/f"{name}.npz",samples=samples,weights=weights,reference=reference)
    return name

if __name__=="__main__":
    INPUTS.mkdir(exist_ok=True)
    cases=[(10,0,0)]+[(10,k,0) for k in range(100,120)]
    cases += [(10,k,1) for k in range(100,105)]
    cases += [(s,k,0) for s in reversed(STARTS[1:]) for k in range(100,105)]
    with ProcessPoolExecutor(7) as pool:
        for name in pool.map(navigation,cases):
            print(name,flush=True)
