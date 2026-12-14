"""Paired 60 s simulations for the fixed-throttle diploma scenario."""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

DT = 0.001
G = 9.80665
COUNT = 20
NAMES = ("Lα", "Lδe", "Mα", "Mq", "Mδe", "Xα", "Xδe", "Θα")


class DiplomaIMU:
    def __init__(self, seed, gyro_bias_dph, accel_bias_ug, duration=60, *, adis=False):
        rng = np.random.default_rng(seed)
        steps = round(duration / DT)
        dph = np.pi / 180 / 3600
        ug = G * 1e-6
        self.matrices = []
        for scale in (10e-6, 50e-6):
            mis = np.eye(3)
            mis[~np.eye(3, dtype=bool)] = rng.normal(0, 2e-5, 6)
            np.fill_diagonal(mis, np.sqrt(1 - ((mis - np.eye(3))**2).sum(axis=1)))
            self.matrices.append(np.diag(1 + rng.normal(0, scale, 3)) @ mis)
        constant = rng.standard_normal(6) * np.repeat([gyro_bias_dph*dph, accel_bias_ug*ug], 3)
        stationary_sd = np.repeat([0.005*dph, 20*ug], 3)
        if adis:
            stationary_sd = np.repeat([.8*dph, 3.2*ug], 3)
        rho = np.exp(-DT/300)
        innovation_sd = stationary_sd * np.sqrt(-np.expm1(-2*DT/300))
        drift = rng.standard_normal((steps, 6)) * innovation_sd
        drift[0] = rng.standard_normal(6) * stationary_sd
        for k in range(1, steps):
            drift[k] += rho * drift[k-1]
        sample_sd = np.repeat([np.deg2rad(0.003)/60, 20*ug], 3) / np.sqrt(DT)
        if adis:
            sample_sd = np.repeat([np.deg2rad(.09)/60, .008/60], 3) / np.sqrt(DT)
        self.errors = constant + drift + rng.standard_normal((steps, 6))*sample_sd
        self.k = 0

    def generate(self, angular_rate, specific_force):
        e = self.errors[self.k]
        self.k += 1
        return self.matrices[0] @ angular_rate + e[:3], self.matrices[1] @ specific_force + e[3:]


def run(args):
    k, outdir, source, orient, weight = args
    sys.path.insert(0, str(Path.cwd()))
    from src.model_python_port.simulation import bins_gnss_simulation as sim
    from src.model_python_port.filtering.ofk2_theory import PARAM_NAMES
    from article.effective_ref import effective_reference
    from src.model_python_port.filtering import loosely_coupled_ofk as ofk1
    from src.model_python_port.filtering import ofk2_ekf as ofk2

    def initial_ofk1_covariance(**_):
        return ofk1.initial_covariance(
            sig_gyro=np.deg2rad(0.011) / 3600, sig_accel=54e-6 * G
        )

    def ofk1_step(a_body, cbn, nav, z, x, p, gnss_sd, dt):
        f, g, h, _ = ofk1.ofk_matrices(a_body, cbn, nav, dt)
        density = np.repeat([2e-4, 8.7e-7], 3)
        q = np.diag(density**2 / dt)
        x_pred, p_pred = ofk1.kf_predict(f, g, q, x, p, dt)
        return ofk1.kf_update(h, ofk1.build_measurement_covariance(gnss_sd), x_pred, p_pred, z)


    nis = []
    def ofk2_step(x, p, **kwargs):
        # Keep the optional propagated covariance when replacing the base R.
        extra = kwargs["r"]
        r = ofk2.measurement_covariance(sigma_q=5.7e-5)
        if extra is not None:
            r += extra - ofk2.measurement_covariance()
        kwargs["r"] = r
        return ofk2.ekf_step(x, p, freeze_thrust=True, innovation_stats=nis, **kwargs)

    sim.InsErrorGen = DiplomaIMU
    sim.ofk1_initial_covariance = initial_ofk1_covariance
    sim.ofk_step = ofk1_step
    sim.ofk2_step = ofk2_step
    data = sim.run_simulation(
        tmodel=60, dt=DT, dt_gnss=0.1, dt_ofk2=0.2, ofk2_input_hz=100,
        log_truth_rates=True, log_meas_err=True, throttle_hold=(10,30),
        elevator_doublet_amp_deg=5, seed_imu=1000+7*k, seed_gnss=5000+11*k,
        imu_gyro_bias_dph=0.01, imu_accel_bias_ug=50, verbose=False,
        ofk2_source=source, ofk1_cbn_correction=orient, ofk2_r_from_ofk1=weight)
    indices = [PARAM_NAMES.index(n) for n in NAMES]
    estimate = data["ofk2_params"][indices]
    trim = data["sp_theory_vec"][indices]
    p = data["ofk2_P_final"][np.ix_(indices,indices)]
    error = estimate[:,-1]-trim
    nees = float(error @ np.linalg.solve(p,error))
    assert len(nis)==299 and np.isfinite(estimate).all()
    assert np.isnan(data["ofk2_innov_prior"][:,0]).all()
    assert np.linalg.eigvalsh(p).min()>0
    assert np.allclose(estimate[:,0],1.3*trim)
    name = f"{source}_{orient}_{weight}_{k:02}"
    np.savez_compressed(outdir/(name+".npz"), names=NAMES, t=data["ofk2_time"],
        estimate=estimate, trim=trim, sd=data["ofk2_std"][indices],
        effective=effective_reference(data,10,30)[indices], nis=nis, nees=nees,
        meas=data["meas_err"], covariance=p)
    return name

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--out",type=Path,default=Path("results_check"))
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cases=[(k,args.out,s,0,0) for k in range(COUNT) for s in ("bins","ofk1")]
    cases.extend([(0,args.out,"truth",0,0),(0,args.out,"ofk1",1,0),(0,args.out,"ofk1",0,1)])
    with ProcessPoolExecutor(args.workers) as pool:
        for name in pool.map(run,cases):
            print(name,flush=True)
