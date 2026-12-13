"""Replay each matched observation history through the repository's EKF."""
from validation_inputs import CASES, OUT, tag, np, setup, ProcessPoolExecutor
from identify import ekf, ACTIVE, NAMES

MODES = ('ins', 'dual', 'dual_cov', 'ins_gust', 'dual_gust', 'dual_gust_cov')
TIME = 110 + np.arange(1,301)/5


def prior(ref, k):
    rng = np.random.default_rng(90000+k)
    initial = ref.copy()
    # Lq = 1 is kinematic. Near-zero structural terms stay fixed.
    uncertain = [3,8,13,16,17,19]
    initial[uncertain] *= 1 + rng.normal(0,.05,len(uncertain))
    initial[ACTIVE] *= 1 + .30*rng.choice([-1,1],len(ACTIVE))
    return initial


def replay(mode, initial, samples, controls, weights, v0):
    z = samples[:,int(mode.startswith('dual'))]
    x = ekf.initial_state(initial,*z[0])
    p = ekf.initial_covariance(initial)
    r = ekf.measurement_covariance(sigma_q=5.7e-5)
    gust = (.25,200.,v0) if 'gust' in mode else None
    estimate, sigma, nis = [], [], []
    for i, obs in enumerate(z):
        u = controls[i*20:(i+1)*20+1]
        x,p,*_ = ekf.ekf_step(
            x,p,da=obs[0],dq=obs[1],dv=obs[2],dtheta=obs[3],
            dde=u[-1,0],ddt=u[-1,1],dt=.2 if i else 0.,
            dde_hist=u[:,0],ddt_hist=u[:,1],param_fixed=initial,
            freeze_thrust=True,r=r+weights[i] if mode.endswith('cov') else r,
            innovation_stats=nis,gust=gust)
        estimate.append(x[ACTIVE])
        sigma.append(np.sqrt(p[ACTIVE,ACTIVE]))
    assert len(nis)==299 and np.isfinite(estimate).all() and np.isfinite(nis).all()
    assert np.all(np.array(sigma)>0)
    assert np.linalg.eigvalsh(p[np.ix_(ACTIVE,ACTIVE)]).min()>0
    return np.array(estimate), np.array(sigma), np.array(nis)


def evaluate(case):
    _,trim,ref = setup()
    initial = prior(ref,case[1])
    with np.load(OUT/f'obs_{tag(case)}.npz') as f:
        samples,controls,weights = f['samples'],f['controls'],f['weights']
    assert np.linalg.eigvalsh(weights).min() > -1e-12
    tracks,sd,nis = map(np.array,zip(*[
        replay(mode,initial,samples,controls,weights,trim['v0']) for mode in MODES]))
    np.testing.assert_allclose(tracks[:,0],np.tile(initial[ACTIVE],(len(MODES),1)))
    np.savez_compressed(OUT/f'result_{tag(case)}.npz', estimate=tracks,sigma=sd,nis=nis,
                        ref=ref[ACTIVE],initial=initial,t=TIME,names=NAMES,modes=MODES)
    return case, np.round(abs(tracks[:,-1]/ref[ACTIVE]-1).mean(axis=-1)*100,3)


if __name__ == '__main__':
    with ProcessPoolExecutor(7) as pool:
        for i, result in enumerate(pool.map(evaluate,CASES),1):
            if i%10==0:
                print(i,result,flush=True)
