"""FX1 trajectories for the paired validation. Local navigation axes N, up, E."""
from flight_cache import CACHE, DT, flight, sim, np, ProcessPoolExecutor, Path
from paired_inputs import setup

OUT = Path("validation_cache")
WIND_IDS = range(6)


def atmosphere(case, n, profile=(2.5, .30, .15, 1.0)):
    tau, north, up, mean = profile
    if case == 0:
        return np.zeros((n, 3))
    rng = np.random.default_rng(90700 + case)
    rho = np.exp(-DT / tau)
    w = rng.normal(size=(n, 3)) * [north, up, 0.]
    w[1:] *= np.sqrt(1 - rho**2)
    for i in range(1, n):
        w[i] += rho * w[i-1]
    w[:, 0] += mean
    return w * np.minimum(1., np.arange(n)*DT/5)[:, None]


def generate(case, profile=None, *, wind_seed=None, legacy=False, maneuver="doublet"):
    model, _, _ = setup()
    model["la"]["legacy_ground_q"] = legacy
    states = np.load(CACHE/'states120.npy')[10000:].copy()
    sensors = np.empty((70000, 6))
    wind = atmosphere(case, len(sensors)) if profile is None else atmosphere(case if wind_seed is None else wind_seed, len(sensors), profile)
    x = states[0].copy()
    def rhs(state, control, t):
        return sim.fx1_func(state, control, t, model['la'])
    derivative = rhs(x, model['u0'], 100)[0]
    for i in range(len(sensors)):
        t = (100000+i)*DT
        x[19:22] = sim.c_gb(x[8], x[6], x[7]) @ wind[i]
        if i % 10 == 0:
            u = sim.autopilot(x, derivative, t, model['u0'], model['htr'],
                              model['vtr'], model['tettr'], elevator_maneuver=maneuver, elevator_3211_t0=120, elevator_3211_unit=1.,
                              elevator_doublet_amp_deg=3, elevator_doublet_t0=120)
            if 120 <= t < 140:
                u[0] = model['u0'][0]
        x, derivative, a, w, *_ = sim.rk4_step(rhs, (100001+i)*DT-DT, DT, x, u)
        sensors[i] = np.r_[w, a]
        if (i+1) % 10 == 0:
            states[(i+1)//10] = x
    assert np.isfinite(states).all() and np.isfinite(sensors).all()
    np.savez(OUT/f'flight{case}.npz', states=states, sensors=sensors, wind=wind)
    return case, states[:,10].min(), states[:,10].max()


if __name__ == '__main__':
    from functools import partial
    import sys
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if not all((CACHE/f'{key}120.npy').exists() for key in ('states','sensors')):
        flight(120)
    with ProcessPoolExecutor(6) as pool:
        for result in pool.map(partial(generate, legacy='--legacy' in sys.argv), WIND_IDS):
            print(result, flush=True)
