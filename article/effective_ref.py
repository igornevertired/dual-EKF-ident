"""
«Эффективный» эталон: наилучшая линейная модель вдоль фактической траектории.

Эталон по умолчанию — якобиан FX1 в точке балансировки. Он описывает самолёт
только при бесконечно малых отклонениях. При манёвре конечной амплитуды
нелинейная модель FX1 (например, слагаемое m_z^{α²}·α²) ведёт себя как линейная
с несколько другими коэффициентами, и даже идеальный идентификатор сойдётся
к ним, а не к якобиану.

Здесь эти коэффициенты находятся прямо: МНК по истинным (без шума) отклонениям
и истинным производным α̇, q̇, V̇, θ̇ из FX1 на участке манёвра, при той же
структуре модели (15), что и в ОФК-2: замороженные коэффициенты берутся из
якобиана, оцениваются только те же, что в фильтре.

Разница «якобиан − эффективный эталон» — это вклад нелинейности самолёта,
разница «оценка ОФК-2 − эффективный эталон» — собственная ошибка фильтра.
Для этого нужен прогон с ``run_simulation(..., log_truth_rates=True)``.
"""

from __future__ import annotations

import numpy as np

from src.model_python_port.filtering.ofk2_theory import (
    ESTIMATED_PARAM_INDICES,
    N_L,
    N_M,
    N_TH,
    N_X,
)

_EST = set(ESTIMATED_PARAM_INDICES)


def _fit_row(y: np.ndarray, phi: np.ndarray, idx: list[int], th: np.ndarray) -> dict[int, float]:
    """y = Σ θ_j φ_j. Замороженные θ_j берутся из th, остальные — МНК."""
    est = [j for j, i in enumerate(idx) if i in _EST and np.ptp(phi[:, j]) > 1e-9]
    fixed = [j for j in range(len(idx)) if j not in est]
    y_res = y - phi[:, fixed] @ th[[idx[j] for j in fixed]]
    sol, *_ = np.linalg.lstsq(phi[:, est], y_res, rcond=None)
    return {idx[j]: float(v) for j, v in zip(est, sol)}


def effective_reference(data: dict, t_from: float, t_to: float | None = None) -> np.ndarray:
    """Вектор коэффициентов (как ``sp_theory_vec``), где оцениваемые заменены эффективными."""
    tr = np.asarray(data["truth_rates"], dtype=float)
    th = np.asarray(data["sp_theory_vec"], dtype=float).copy()
    t = tr[:, 0]
    sel = (t >= t_from) & (t <= (t_to if t_to is not None else t[-1]))
    _, da, dq, dde, dv, dth, ddt, a_dot, q_dot, v_dot, th_dot = tr[sel].T
    dde_dot = np.gradient(dde, t[sel])

    il = list(range(0, N_L))
    im = list(range(N_L, N_L + N_M))
    ix = list(range(N_L + N_M, N_L + N_M + N_X)) + [N_L + N_M + N_X + N_TH]  # + Xδt
    it = list(range(N_L + N_M + N_X, N_L + N_M + N_X + N_TH))

    out = th.copy()
    out_upd = {}
    out_upd |= _fit_row(a_dot, np.column_stack([da, dq, dde, dv, dth]), il, th)
    out_upd |= _fit_row(q_dot, np.column_stack([da, dq, dde, dv, dth, dde_dot]), im, th)
    out_upd |= _fit_row(v_dot, np.column_stack([da, dde, dv, dth, ddt]), ix, th)
    out_upd |= _fit_row(th_dot, np.column_stack([da, dde, dv, dth]), it, th)
    for i, v in out_upd.items():
        out[i] = v
    return out
