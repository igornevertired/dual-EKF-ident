"""Deterministic FX1 flights shared by all noise realizations, without sensor feedback."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from src.model_python_port.simulation import bins_gnss_simulation as sim

CACHE = Path("flight_data")
DT = .001
STARTS = (10, 60, 120, 300)
# Primary endpoint: 8-coefficient MAPE at t0+50, 20 new pairs at t0=10.
# Secondary: mean over [t0,t0+20), error at t0+20, first time below 5% for 2 s,
# independent 3211 prediction, optional R propagation and scheduled parameter lock.
# Exploratory stress tests: 5 pairs per delay and initial alignment case.
def flight(start):
    validation = start == 0
    t0 = 10 if validation else start
    n = (30 if validation else t0+50)*1000
    model = sim.initsim()
    x, u = model["x0"].copy(), model["u0"].copy()
    def rhs(state, control, t):
        return sim.fx1_func(state,control,t,model["la"])
    sensors = np.empty((n,6))
    states = np.empty((n//10+1,len(x)))
    states[0]=x
    for i in range(1,n+1):
        t=i*DT
        x, derivative, accel, gyro, *_ = sim.rk4_step(rhs,t-DT,DT,x,u)
        sensors[i-1,:3]=gyro
        sensors[i-1,3:]=accel
        if i%10==0:
            states[i//10]=x
            u=sim.autopilot(x,derivative,t,model["u0"],model["htr"],model["vtr"],model["tettr"],
                elevator_maneuver="3211" if validation else "doublet",
                elevator_doublet_amp_deg=5.,elevator_doublet_t0=t0)
            if t0<=t<t0+20:
                u=u.copy()
                u[0]=model["u0"][0]
    assert np.isfinite(states).all()
    np.save(CACHE/f"sensors{start}.npy",sensors)
    np.save(CACHE/f"states{start}.npy",states)
    return start

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for i in pool.map(flight,[0,*STARTS]):
            print("FX1",i,flush=True)
