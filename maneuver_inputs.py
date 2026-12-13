from maneuver_flights import CASES,ROOT,CACHE,DT,sim,setup,np,ProcessPoolExecutor
from paired_inputs import DiplomaIMU, G, nav_filter
from copy import deepcopy
import time

def advance(readings,states,offset,init,imu,rng,trim):
    q,cbn,nav,errors,p=init
    samples=[]
    process=np.diag(np.repeat([2e-4,8.7e-7],3)**2/.1)
    for i,reading in enumerate(readings,1):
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
        if i%200 or i+offset<=110000:
            continue
        pair=[]
        for feedback in (False,True):
            nc,wc,cc,ac=sim.consumer_outputs(nav,w,cbn,a,errors,feedback=feedback)
            sig=sim.signals_from_sensors(nc,cc,wc,ac,x[16],trim,throttle=x[15])
            pair.append([sig.da,sig.dq,sig.dv,sig.dtheta])
        samples.append(pair)
    return (q,cbn,nav,errors,p),samples

def inputs(k):
    model,trim,reference=setup()
    sensors=np.load(CACHE/"sensors120.npy",mmap_mode="r")
    states=np.load(CACHE/"states120.npy",mmap_mode="r")
    x=states[0]
    velocity=sim.c_gb(x[8],x[6],x[7]).T @ x[:3]
    nav=np.r_[velocity,x[10],x[12],x[13]]
    imu=DiplomaIMU(1000+7*k,.01,50,170)
    rng=np.random.default_rng(5000+11*k)
    p=nav_filter.initial_covariance(sig_gyro=np.deg2rad(.011)/3600,sig_accel=54e-6*G)
    init=(model["ivk"]["Qu"],model["ivk"]["CBN0"],nav,nav_filter.initial_state(),p)
    checkpoint,prefix=advance(sensors[:120000],states,0,init,imu,rng,trim)
    for name in CASES:
        path=ROOT/(name+".npz")
        while not path.exists():
            time.sleep(2)
        with np.load(path) as a:
            imu.k=120000
            _,tail=advance(a["sensors"],a["states"],120000,deepcopy(checkpoint),imu,deepcopy(rng),trim)
        samples=np.array(prefix+tail)
        assert samples.shape==(300,2,4) and np.isfinite(samples).all()
        old=CACHE.parent/f"paired_data/120_{k}_0.npz"
        if name=="d5" and old.exists():
            np.testing.assert_allclose(samples,np.load(old)["samples"],atol=1e-12)
        np.save(ROOT/f"{name}_{k}.npy",samples)
    return k
if __name__=="__main__":
    with ProcessPoolExecutor(7) as pool:
        for k in pool.map(inputs,range(200,220)):
            print(k,flush=True)
