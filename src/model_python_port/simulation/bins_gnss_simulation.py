"""
Цикл 1 мс. Читать этот файл сверху вниз: на каждом этапе написано, что пришло и что получили.

  FX1 ──идеал ω,a──► ДУС/ДЛУ ──сырые w_m,a_m──► БИНС ──NP, Cbn──►
        │                                                      │
        │ истинные φ,λ,h,V ──► ГНСС ──NP_гнсс──►               │
        │                              ε=БИНС−ГНСС ──► ОФК-1   │
        │                              ◄── x̂,P (не в БИНС)     │
        └── δe ──┐                                             │
                 └── NP−δ, ω−Δω̂, Cbn с БИНС, a−Δâ, δe ──► ОФК-2

Что лежит в переменных
----------------------
x          состояние FX1 (истина ЛА). x[16] = δe, град
u          рули автопилота
wbi_b, af_bi_b   идеальные ДУС, ДЛУ из FX1
w_m, a_m   сырые ДУС, ДЛУ (ошибки приборов)
q          кватернион БИНС (не тангажная скорость)
cbn        ориентация БИНС, связанная ← географическая
np_bins    счисление БИНС [Vn, Vh, Ve, h, φ, λ]
np_gnss    ГНСС [φ, λ, h, Vn, Ve, Vh]
z          невязка ОФК-1 = БИНС − ГНСС
x_ofk, p_ofk     15 ошибок навигации и смещений, ковариация
np_cons, w_cons  то же NP и ω, что отдаём потребителю (ОФК-2)
sig        входы ОФК-2: α,V,θ (наклон траектории),q,az,δe и отклонения от trim
x_ofk2     коэффициенты (15) + δα, δq, δV, δθ
"""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    __package__ = "src.model_python_port"

from collections import deque

import numpy as np

from ..dynamics.autopilot_model import autopilot
from ..navigation.bins_common import bins_step
from ..sensors.core import gnss, rk4_step
from ..dynamics.fx1 import c_gb
from ..dynamics.fx1 import fx1 as fx1_func
from ..sensors.imu_error_generator import InsErrorGen
from .initsim import initsim
from .sim_logs import SimLogs
from ..filtering.loosely_coupled_ofk import (
    build_innovation,
    consumer_outputs,
    initial_covariance as ofk1_initial_covariance,
    initial_state as ofk1_initial_state,
    ofk_step,
)
from ..filtering.ofk2_ekf import (
    G0,
    I_DA,
    I_DQ,
    I_DTH,
    I_DV,
    _ABS_FLOOR,
    Ofk2Signals,
    build_z_kinematics,
    ekf_step as ofk2_step,
    initial_covariance as ofk2_initial_covariance,
    measurement_covariance as ofk2_measurement_covariance,
    initial_state as ofk2_initial_state,
    signals_from_sensors,
)
from ..filtering.ofk2_theory import (
    ESTIMATED_PARAM_INDICES,
    FROZEN_PARAM_INDICES,
    _long_rates,
    ofk2_jacobian_at_trim,
    path_angle_from_x,
    theory_vector,
)


def run_simulation(
    tmodel: float = 120.0,
    dt: float = 1e-3,
    dt_gnss: float = 0.1,
    dt_ofk2: float = 0.1,
    ofk2_input_hz: float | None = None,
    log_truth_rates: bool = False,
    log_meas_err: bool = False,
    ofk1_cbn_correction: int = 0,
    ofk2_r_from_ofk1: float = 0.0,
    turb_sigma: float = 0.0,
    turb_scale: float = 300.0,
    turb_t0: float = 0.0,
    seed_turb: int = 777,
    ofk2_turb_sigma: float = 0.0,
    elevator_doublet_amp_deg: float = 5.0,
    elevator_maneuver: str | None = "doublet",
    elevator_3211_t0: float = 10.0,
    elevator_3211_unit: float = 1.0,
    elevator_doublet_t0: float = 10.0,
    ofk1_feedback: bool = True,
    coeff_start_err: float = 0.3,
    ofk2_start_scale: float | None = None,
    ofk2_q_std: float = 0.0,
    elevator_extra_t0: tuple[float, ...] = (),
    aero_step_t: float | None = None,
    aero_step_scale: dict[int, float] | None = None,
    seed_imu: int = 42,
    seed_gnss: int = 123,
    ofk2_source: str = "ofk1",
    throttle_hold: tuple[float, float] | None = None,
    imu_gyro_bias_dph: float = 0.003,
    imu_accel_bias_ug: float = 25.0,
    verbose: bool = True,
):
    """Один прогон замкнутого контура.

    Параметры для серий статьи (значения по умолчанию = прежнее поведение):

    seed_imu, seed_gnss
        Зёрна генераторов ошибок ДУС/ДЛУ и шума ГНСС (для Монте-Карло).
    ofk2_source
        Откуда ОФК-2 берёт α, V, q, θ:
        ``"ofk1"``  — выходы ОФК-1 (с учётом ``ofk1_feedback``), основной вариант;
        ``"bins"``  — сырое автономное решение БИНС и показания ДУС без поправок;
        ``"truth"`` — идеальные значения из FX1 (нижняя граница ошибки).
    throttle_hold
        Интервал ``(t0, t1)``, на котором РУД фиксируется на балансировочном
        значении (автомат тяги отключён). ``None`` — автомат тяги работает всегда.
    imu_gyro_bias_dph, imu_accel_bias_ug
        СКО смещений ДУС (°/ч) и ДЛУ (мкg). По умолчанию — навигационный класс;
        те же значения передаются в P₀ ОФК-1.
    verbose
        Печатать ли прогресс.
    """
    if ofk2_source not in ("ofk1", "bins", "truth"):
        raise ValueError(f"ofk2_source: {ofk2_source!r}")
    # ------------------------------------------------------------------
    # ЭТАП 0. Старт (один раз)
    # Получаем: x, u, q, cbn, np_bins, x_ofk=0, P₀ ОФК-1, trim и x_ofk2.
    # ------------------------------------------------------------------
    ELEVATOR_MANEUVER = elevator_maneuver
    sim = initsim()
    la = dict(sim["la"])
    la["PAR"] = np.asarray(sim["la"]["PAR"], dtype=float).copy()
    htr, vtr, tettr = sim["htr"], sim["vtr"], sim["tettr"]
    ivk = sim["ivk"]

    x = sim["x0"].copy()
    u = sim["u0"].copy()
    q = ivk["Qu"].copy()
    cbn = ivk["CBN0"].copy()
    cgb0 = c_gb(x[8], x[6], x[7])
    v_nav0 = cgb0.T @ np.array([x[0], x[1], x[2]])
    np_bins = np.array(
        [v_nav0[0], v_nav0[1], v_nav0[2], x[10], x[12], x[13]], dtype=float
    )

    gen = InsErrorGen(
        int(seed_imu),
        gyro_bias_dph=float(imu_gyro_bias_dph),
        accel_bias_ug=float(imu_accel_bias_ug),
    )
    rng_gnss = np.random.default_rng(int(seed_gnss))
    rng_turb = np.random.default_rng(int(seed_turb))
    gust = float(turb_sigma) * rng_turb.standard_normal(2)

    x_ofk = ofk1_initial_state()
    p_ofk = ofk1_initial_covariance(
        sig_gyro=float(imu_gyro_bias_dph) * np.pi / 180.0 / 3600.0,
        sig_accel=float(imu_accel_bias_ug) * 1.0e-6 * G0,
    )

    ofk2_theory = ofk2_jacobian_at_trim(
        sim["x0"], sim["u0"], la, thetatr=float(sim["thetatr"])
    )
    th_vec = theory_vector(ofk2_theory)
    trim = {
        "alpha0": float(ofk2_theory["alpha0"]),
        "q0": float(ofk2_theory["q0"]),
        "delta_e0": float(ofk2_theory["delta_e0"]),
        "v0": float(ofk2_theory["v0"]),
        "theta0": float(ofk2_theory["theta0"]),
        "h0": float(ofk2_theory["h0"]),
        "delta_t0": float(ofk2_theory["delta_t0"]),
    }
    _coeff_start_err = float(coeff_start_err)
    if ofk2_start_scale is None:
        _scale = 1.0 + _coeff_start_err
    else:
        _scale = float(ofk2_start_scale)
        _coeff_start_err = abs(_scale - 1.0)
    # Стартовый сдвиг только у оцениваемых; Lv — сразу trim.
    _abs_floor = _ABS_FLOOR
    param0 = th_vec.copy()
    for _i in ESTIMATED_PARAM_INDICES:
        if abs(float(th_vec[_i])) < 1e-9:
            param0[_i] = float(th_vec[_i]) + _coeff_start_err * float(_abs_floor[_i])
        else:
            param0[_i] = float(th_vec[_i]) * _scale
    for _i in FROZEN_PARAM_INDICES:
        param0[_i] = float(th_vec[_i])
    x_ofk2 = ofk2_initial_state(param0)
    p_ofk2 = ofk2_initial_covariance(
        param0, coeff_start_err=_coeff_start_err, scale_ref=th_vec
    )
    ofk2_seeded = False
    last_dde: float | None = None
    last_ddt: float | None = None
    az0 = None
    alpha_gnss = 0.0

    dt_ofk2 = float(dt_ofk2)
    step_ofk2 = max(1, int(round(dt_ofk2 / dt)))
    # История δe, δT внутри шага ОФК-2 (датчик положения руля, РУД).
    # None — прежний вариант: только отсчёты на концах шага.
    if ofk2_input_hz:
        step_in = max(1, int(round(1.0 / (float(ofk2_input_hz) * dt))))
        if step_ofk2 % step_in:
            raise ValueError("шаг ОФК-2 должен быть кратен периоду опроса руля")
        in_buf: deque | None = deque(maxlen=step_ofk2 // step_in + 1)
    else:
        step_in = 0
        in_buf = None
    step_gnss = max(1, int(round(dt_gnss / dt)))
    n_steps = int(tmodel / dt)
    logs = SimLogs(int(tmodel / dt_gnss) + 1, n_steps // step_ofk2 + 1)

    truth_rows: list = []
    meas_rows: list = []
    truth_step = max(1, int(round(0.02 / dt)))
    ap_count = 0
    ap_steps = int(0.01 / dt)
    a_last = np.zeros(3, dtype=float)
    aero_applied = False
    aero_scale = aero_step_scale or {7: 1.4, 20: 1.4, 22: 1.4}

    for i in range(n_steps):
        t = (i + 1) * dt
        if (
            aero_step_t is not None
            and not aero_applied
            and t >= float(aero_step_t)
        ):
            for idx, k in aero_scale.items():
                la["PAR"][int(idx)] *= float(k)
            aero_applied = True

        # --------------------------------------------------------------
        # ЭТАП 1. Истина FX1 за 1 мс
        # Вход: x, u. Выход: новый x; идеал ДЛУ af_bi_b; идеал ДУС wbi_b;
        #       истинные скорости в географии v_nav (для ГНСС).
        # --------------------------------------------------------------
        fx1 = lambda xx, uu, tt: fx1_func(xx, uu, tt, la)
        result = rk4_step(fx1, t - dt, dt, x, u)
        x = result[0]
        if turb_sigma > 0.0:
            # Турбулентность: продольный и вертикальный порывы в связанной СК —
            # марковские процессы 1-го порядка (упрощённая модель Драйдена),
            # масштаб turb_scale, м. В FX1 входят через состояния ветра x[19], x[20].
            _a = np.exp(-max(float(x[0]), 1.0) * dt / float(turb_scale))
            _b = float(turb_sigma) * np.sqrt(1.0 - _a * _a)
            gust = _a * gust + _b * rng_turb.standard_normal(2)
            if t >= turb_t0:
                x[19], x[20] = gust[0], gust[1]
        af_bi_b = result[2]
        wbi_b = result[3]
        cgb = c_gb(x[8], x[6], x[7])
        v_nav = cgb.T @ np.array([x[0], x[1], x[2]])

        ap_count += 1
        if ap_count >= ap_steps:
            ap_count = 0
            u = autopilot(
                x,
                result[1],
                t,
                sim["u0"],
                htr,
                vtr,
                tettr,
                elevator_maneuver=ELEVATOR_MANEUVER,
                elevator_doublet_amp_deg=float(elevator_doublet_amp_deg),
                elevator_extra_t0=tuple(elevator_extra_t0),
                elevator_3211_t0=float(elevator_3211_t0),
                elevator_3211_unit=float(elevator_3211_unit),
                elevator_doublet_t0=float(elevator_doublet_t0),
            )
            if throttle_hold is not None and throttle_hold[0] <= t < throttle_hold[1]:
                u = np.asarray(u, dtype=float).copy()
                u[0] = float(sim["u0"][0])

        # --------------------------------------------------------------
        # ЭТАП 2. Сырые ДУС и ДЛУ
        # Вход: идеал wbi_b, af_bi_b. Выход: приборы w_m, a_m.
        # --------------------------------------------------------------
        w_m, a_m = gen.generate(wbi_b, af_bi_b)

        # --------------------------------------------------------------
        # ЭТАП 3. БИНС по сырым приборам (ОФК-1 сюда не заходит)
        # Вход: a_m, w_m. Выход: q, cbn, np_bins=[Vn,Vh,Ve,h,φ,λ], a_last=a_m.
        # --------------------------------------------------------------
        q, cbn, np_bins, a_last = bins_step(a_m, w_m, np_bins, cbn, q, dt)

        # --------------------------------------------------------------
        # ЭТАП 4. ГНСС + ОФК-1, 10 Гц. В БИНС не пишем.
        # Вход ОФК-1: a_last, cbn, np_bins, z=БИНС−ГНСС, σ ГНСС.
        # Выход: x_ofk (15 дельт), p_ofk.
        # Потребителю: NP−δ, ω−Δω̂, Cbn с БИНС (без φ̂), a−Δâ.
        # --------------------------------------------------------------
        if (i + 1) % step_gnss == 0:
            np_gnss, v_gnss = gnss(
                x[12], x[13], x[10], v_nav[0], v_nav[2], v_nav[1], rng=rng_gnss
            )
            z = build_innovation(np_bins, np_gnss)
            x_ofk, p_ofk = ofk_step(
                a_last, cbn, np_bins, z, x_ofk, p_ofk, v_gnss, dt_gnss
            )
            np_cons, w_cons, cbn_cons, a_cons = consumer_outputs(
                np_bins, w_m, cbn, a_m, x_ofk, feedback=ofk1_feedback
            )
            sig = signals_from_sensors(np_cons, cbn_cons, w_cons, a_cons, x[16], trim)
            alpha_gnss = sig.alpha
            if az0 is None:
                az0 = sig.az
            np_etalon = np.array(
                [v_nav[0], v_nav[1], v_nav[2], x[10], x[12], x[13]], dtype=float
            )
            logs.write_gnss(
                t=t,
                x=x,
                v_nav=v_nav,
                np_bins=np_bins,
                np_cons=np_cons,
                np_gnss=np_gnss,
                p_ofk=p_ofk,
                nper_pre=np_bins - np_etalon,
                nper_post=np_cons - np_etalon,
                true_alpha=float(
                    -np.arctan2(x[1], x[0] if abs(x[0]) > 1e-9 else 1e-9)
                ),
                true_q=float(x[5]),
                true_az=float(af_bi_b[1]) / G0,
                u=u,
                z=z,
            )

        # --------------------------------------------------------------
        # ЭТАП 5. ОФК-2, та же частота что ОФК-1 (10 Гц).
        # Прогноз: интеграл α̇,q̇,V̇,θ̇. Коррекция: Z=[δα,δq,δV,δθ] после ОФК-1.
        # Cbn — напрямую с БИНС (научрук: поправка φ̂ почти не даёт).
        # --------------------------------------------------------------
        if in_buf is not None and (i + 1) % step_in == 0:
            in_buf.append((
                float(x[16]) * np.pi / 180.0 - trim["delta_e0"],
                float(x[15]) - trim.get("delta_t0", 0.0),
            ))
        # Истинные отклонения и производные (50 Гц) — для «эффективного» эталона:
        # наилучшей линейной модели вдоль фактической траектории манёвра.
        if log_truth_rates and (i + 1) % truth_step == 0:
            ts = _signals_from_truth(x, af_bi_b, trim)
            truth_rows.append((t, ts.da, ts.dq, ts.dde, ts.dv, ts.dtheta, ts.ddt,
                               *_long_rates(x, u, la)))
        if logs.gnss_idx > 0 and (i + 1) % step_ofk2 == 0:
            if in_buf is not None and len(in_buf) == in_buf.maxlen:
                hist = np.asarray(in_buf, dtype=float)
                dde_hist, ddt_hist = hist[:, 0], hist[:, 1]
            else:
                dde_hist = ddt_hist = None
            if ofk2_source == "truth":
                sig = _signals_from_truth(x, af_bi_b, trim)
            else:
                np_cons, w_cons, cbn_cons, a_cons = consumer_outputs(
                    np_bins,
                    w_m,
                    cbn,
                    a_m,
                    x_ofk,
                    feedback=(ofk1_feedback and ofk2_source == "ofk1"),
                    cbn_correction=ofk1_cbn_correction,
                )
                sig = signals_from_sensors(
                    np_cons, cbn_cons, w_cons, a_cons, x[16], trim, throttle=x[15]
                )
            if az0 is None:
                az0 = sig.az
            if log_meas_err:
                _ts = _signals_from_truth(x, af_bi_b, trim)
                meas_rows.append((t, sig.da - _ts.da, sig.dq - _ts.dq,
                                  sig.dv - _ts.dv, sig.dtheta - _ts.dtheta))
            # First sample sets the time origin. Predict only between observations.
            first_sample = not ofk2_seeded
            if first_sample:
                x_ofk2[I_DA] = sig.da
                x_ofk2[I_DQ] = sig.dq
                x_ofk2[I_DV] = sig.dv
                x_ofk2[I_DTH] = sig.dtheta
                ofk2_seeded = True
            r_ofk2 = None
            if ofk2_r_from_ofk1 > 0.0 and ofk2_source == "ofk1" and ofk1_feedback:
                r_ofk2 = ofk2_measurement_covariance() + float(ofk2_r_from_ofk1) * _ofk1_meas_cov(
                    np_bins, w_m, cbn, a_m, x_ofk, p_ofk, x[16], trim, x[15],
                    ofk1_cbn_correction,
                )
            z_ofk2 = build_z_kinematics(
                sig.alpha, sig.q, sig.v, sig.theta, sig.de, trim
            )
            th_inst_vec = theory_vector(
                ofk2_jacobian_at_trim(x, u, la, thetatr=float(sim["thetatr"]))
            )
            if last_dde is None:
                dde_dot = 0.0
            else:
                dde_dot = (float(sig.dde) - last_dde) / dt_ofk2
            dde_prev, ddt_prev = last_dde, last_ddt
            last_dde = float(sig.dde)
            last_ddt = float(sig.ddt)
            (
                x_ofk2,
                p_ofk2,
                innov_ofk2,
                innov_prior_ofk2,
                innov_std_ofk2,
            ) = ofk2_step(
                x_ofk2,
                p_ofk2,
                da=sig.da,
                dq=sig.dq,
                dv=sig.dv,
                dde=sig.dde,
                dt=0.0 if first_sample else dt_ofk2,
                dtheta=sig.dtheta,
                dde_dot=dde_dot,
                dde_prev=dde_prev,
                ddt=sig.ddt,
                ddt_prev=ddt_prev,
                dde_hist=dde_hist,
                ddt_hist=ddt_hist,
                param_fixed=th_vec,
                r=r_ofk2,
                q_std=float(ofk2_q_std),
                gust=(
                    (ofk2_turb_sigma, turb_scale, trim["v0"])
                    if ofk2_turb_sigma > 0.0 else None
                ),
            )
            logs.write_ofk2(
                t=t,
                x=x,
                x_sp=x_ofk2,
                p_sp=p_ofk2,
                th_inst_vec=th_inst_vec,
                th_vec=th_vec,
                innov_prior_sp=innov_prior_ofk2,
                innov_std_sp=innov_std_ofk2,
                da=sig.da,
                q_meas=sig.dq,
                dde=sig.dde,
                dv=sig.dv,
                dtheta=sig.dtheta,
            )
            if (i + 1) % step_gnss == 0 and logs.gnss_idx > 0:
                logs.write_ofk2_on_last_gnss(
                    z_sp=z_ofk2,
                    innov_sp=innov_ofk2,
                    alpha_gnss=alpha_gnss,
                    q_meas=sig.dq,
                    de_meas=sig.de,
                    az_meas=sig.az,
                    x_sp=x_ofk2,
                    th_inst_vec=th_inst_vec,
                    th_vec=th_vec,
                    p_sp=p_ofk2,
                )

        if verbose and i % 20000 == 0:
            v = np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2)
            print(f"t={t:.1f}s  H={x[10]:.1f}m  V={v:.1f}m/s  Vn={v_nav[0]:.2f}m/s")

    out = logs.finalize(
        sim=sim,
        sp_theory=ofk2_theory,
        th_vec=th_vec,
        elevator_doublet_amp_deg=elevator_doublet_amp_deg,
        coeff_start_err=_coeff_start_err,
        ofk2_start_scale=ofk2_start_scale,
        ofk2_q_std=ofk2_q_std,
        aero_step_t=aero_step_t,
        ofk1_feedback=ofk1_feedback,
    )
    if log_truth_rates:
        # столбцы: t, δα, δq, δδe, δV, δθ, δδT, α̇, q̇, V̇, θ̇
        out["truth_rates"] = np.asarray(truth_rows, dtype=float)
    out["ofk2_P_final"] = np.asarray(p_ofk2, dtype=float).copy()
    if log_meas_err:
        # столбцы: t, ошибки измерений ОФК-2 δα, δq, δV, δθ (измерено − истина)
        out["meas_err"] = np.asarray(meas_rows, dtype=float)
    return out


def _ofk1_meas_cov(np_bins, w_m, cbn, a_m, x_ofk, p_ofk, de_deg, trim, throttle, cbn_corr):
    """Ковариация ошибок измерений ОФК-2 [δα, δq, δV, δθ], наведённая ошибкой оценки ОФК-1.

    R₁ = J·P₁·Jᵀ, J = ∂(α, q, V, θ)/∂x̂ ОФК-1 — численно, через те же поправки
    потребителю, что и в контуре.
    """
    def _z(xo):
        npc, wc, cc, ac = consumer_outputs(np_bins, w_m, cbn, a_m, xo, feedback=True,
                                           cbn_correction=cbn_corr)
        sg = signals_from_sensors(npc, cc, wc, ac, de_deg, trim, throttle=throttle)
        return np.array([sg.da, sg.dq, sg.dv, sg.dtheta])
    z0 = _z(x_ofk)
    jac = np.zeros((4, x_ofk.size))
    for j in range(x_ofk.size):
        h = max(np.sqrt(max(p_ofk[j, j], 0.0)), 1e-12)
        xp = x_ofk.copy()
        xp[j] += h
        jac[:, j] = (_z(xp) - z0) / h
    return jac @ p_ofk @ jac.T


def _signals_from_truth(x: np.ndarray, af_bi_b: np.ndarray, trim: dict) -> Ofk2Signals:
    """Идеальные входы ОФК-2 из состояния FX1 (эталон для сравнения)."""
    alpha = float(-np.arctan2(x[1], x[0] if abs(x[0]) > 1e-9 else 1e-9))
    v = float(np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2))
    theta = float(path_angle_from_x(x))
    q = float(x[5])
    de = float(x[16]) * np.pi / 180.0
    return Ofk2Signals(
        alpha=alpha,
        v=v,
        theta=theta,
        q=q,
        az=float(af_bi_b[1]) / G0,
        de=de,
        da=alpha - trim["alpha0"],
        dq=q - trim["q0"],
        dde=de - trim["delta_e0"],
        dv=v - trim["v0"],
        dtheta=theta - trim["theta0"],
        ddt=float(x[15]) - trim.get("delta_t0", 0.0),
    )


if __name__ == "__main__":
    data = run_simulation(tmodel=60.0, dt=1e-3, dt_gnss=0.1)
    print(f"Симуляция завершена: {len(data['time'])} точек лога")
