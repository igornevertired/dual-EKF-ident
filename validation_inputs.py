"""Generate matched INS and corrected observations for each sensor draw."""
from validation_flights import CACHE, OUT, DT, sim, setup, np, ProcessPoolExecutor
from paired_inputs import DiplomaIMU, G, nav_filter, _quat_to_cbn
from identify import controls_from

CASES = [(i//20+1, i, 1) for i in range(100)]
CASES += [(0, i, 1) for i in range(20)] + [(1, i, 3) for i in range(20)]


def tag(case, historical=False):
    return ('' if historical else 'nhe_') + '_'.join(map(str, case))


def prepare(case, *, historical=False):
    from src.model_python_port.filtering.bins_ofk_2ch import legacy_bins_ofk_6ch_matrices
    build = legacy_bins_ofk_6ch_matrices if historical else nav_filter.ofk_matrices
    wind, k, scale = case
    model, trim, _ = setup()
    with np.load(OUT/f'flight{wind}.npz') as f:
        states, tail = f['states'], f['sensors']
    prefix = np.load(CACHE/'states120.npy', mmap_mode='r')
    sensors = np.vstack((np.load(CACHE/'sensors120.npy', mmap_mode='r')[:100000], tail))
    truth = np.vstack((prefix[:10000], states))
    rng = np.random.default_rng(43000+k)
    x = truth[0]
    nav = np.r_[sim.c_gb(x[8],x[6],x[7]).T @ x[:3], x[10], x[12], x[13]]
    nav += rng.normal(size=6)*[.02,.02,.02,1.,1.57e-7,1.57e-7]
    q = model['ivk']['Qu'].copy()
    v = rng.normal(size=3)*[1e-5,2e-5,1e-5]/2
    q = np.r_[q[0]-v@q[1:], q[1:]+q[0]*v+np.cross(v,q[1:])]
    q /= np.linalg.norm(q)
    cbn = _quat_to_cbn(q)
    adis = scale == 'adis'
    gb,ab = (1.,100.) if adis else (.01*scale,50*scale)
    gd,ad = (.8,3.2) if adis else (.005,20.)
    imu = DiplomaIMU(61000+k,gb,ab,170,adis=adis)
    gps = np.random.default_rng(71000+k)
    errors = nav_filter.initial_state()
    p = nav_filter.initial_covariance(sig_gyro=np.deg2rad(np.hypot(gb,gd))/3600,
                                      sig_accel=np.hypot(ab,ad)*1e-6*G)
    process = np.diag(np.repeat([2e-4,8.7e-7],3)**2/.1)
    if adis:
        process = np.diag(np.repeat([.008/60,np.deg2rad(.09)/60],3)**2/.1)
    samples, weights = [], []
    for i, reading in enumerate(sensors,1):
        w,a = imu.generate(reading[:3],reading[3:])
        q,cbn,nav,last = sim.bins_step(a,w,nav,cbn,q,DT)
        if i%100:
            continue
        x = truth[i//10]
        vn,vh,ve = sim.c_gb(x[8],x[6],x[7]).T @ x[:3]
        pos,sd = sim.gnss(x[12],x[13],x[10],vn,ve,vh,rng=gps)
        f,g,h,_ = build(last,cbn,nav,.1)
        pred,cov = nav_filter.kf_predict(f,g,process,errors,p,.1)
        errors,p = nav_filter.kf_update(h,nav_filter.build_measurement_covariance(sd),
                                         pred,cov,sim.build_innovation(nav,pos))
        if i%200 or i<=110000:
            continue
        pair = []
        for feedback in (False,True):
            nc,wc,cc,ac = sim.consumer_outputs(nav,w,cbn,a,errors,feedback=feedback)
            s = sim.signals_from_sensors(nc,cc,wc,ac,x[16],trim,throttle=x[15])
            pair.append([s.da,s.dq,s.dv,s.dtheta])
        samples.append(pair)
        weights.append(sim._ofk1_meas_cov(nav,w,cbn,a,errors,p,x[16],trim,x[15],0))
    # Encoder timestamps lag by one 100 Hz sample. Both estimators see identical inputs.
    controls = controls_from(truth[10999:-1],trim)
    controls += rng.normal(size=controls.shape)*[np.deg2rad(.02),.001]
    controls[:,0] += np.deg2rad(rng.normal(0,.01))
    assert controls.shape == (6001,2) and np.shape(samples)==(300,2,4)
    assert np.isfinite(samples).all() and np.isfinite(weights).all()
    np.savez(OUT/f'obs_{tag(case,historical)}.npz',samples=samples,weights=weights,controls=controls)
    return case


if __name__ == '__main__':
    with ProcessPoolExecutor(8) as pool:
        for i, case in enumerate(pool.map(prepare, CASES),1):
            if i%10==0:
                print(i, case, flush=True)
