"""
Базовый метод для сравнения: рекуррентный МНК (метод ошибки уравнения).

Работает на тех же сигналах, что и ОФК-2 (лог ``ofk2_reg`` = [δα, δq, δδe, δV, δθ]
с частотой ОФК-2). Производные δα̇ и δq̇ берутся центральной разностью — именно
так их пришлось бы получать на борту без фильтра.

Оцениваются коэффициенты двух уравнений системы (15):

    δα̇ − δq − Lv·δV − Lθ·δθ           = Lα·δα + Lδe·δδe
    δq̇      − Mv·δV − Mθ·δθ           = Mα·δα + Mq·δq + Mδe·δδe

Малые коэффициенты (Lv, Lθ, Mv, Mθ) фиксированы на значениях балансировки,
как и в ОФК-2, чтобы сравнение было честным.
"""

from __future__ import annotations

import numpy as np

from src.model_python_port.filtering.ofk2_theory import PARAM_NAMES

IDX = {n: i for i, n in enumerate(PARAM_NAMES)}
RLS_PARAMS = ("Lα", "Lδe", "Mα", "Mq", "Mδe")


class RecursiveLS:
    """РМНК с коэффициентом забывания ``lam`` (1.0 — без забывания)."""

    def __init__(self, theta0: np.ndarray, p0: float = 1.0e3, lam: float = 1.0):
        self.theta = np.asarray(theta0, dtype=float).copy()
        self.P = np.eye(self.theta.size) * float(p0)
        self.lam = float(lam)

    def update(self, phi: np.ndarray, y: float) -> None:
        phi = np.asarray(phi, dtype=float)
        Pphi = self.P @ phi
        k = Pphi / (self.lam + phi @ Pphi)
        self.theta = self.theta + k * (float(y) - phi @ self.theta)
        self.P = (self.P - np.outer(k, Pphi)) / self.lam


def run_rls(data: dict, start_scale: float = 1.3, t_from: float = 0.0) -> dict:
    """Прогнать РМНК по логу ``run_simulation``.

    Возвращает словарь: время, история оценок ``Lα, Lδe, Mα, Mq, Mδe``
    и итоговые значения.
    """
    t = np.asarray(data["ofk2_time"], dtype=float)
    reg = np.asarray(data["ofk2_reg"], dtype=float)  # 5 × N
    th = np.asarray(data["sp_theory_vec"], dtype=float)
    da, dq, dde, dv, dth = reg

    n = t.size
    dt = np.gradient(t)
    da_dot = np.gradient(da, t)
    dq_dot = np.gradient(dq, t)

    rls_l = RecursiveLS(th[[IDX["Lα"], IDX["Lδe"]]] * start_scale)
    rls_m = RecursiveLS(th[[IDX["Mα"], IDX["Mq"], IDX["Mδe"]]] * start_scale)

    hist = np.zeros((len(RLS_PARAMS), n))
    for k in range(n):
        if t[k] >= t_from and 0 < k < n - 1 and dt[k] > 0:
            y_l = da_dot[k] - dq[k] - th[IDX["Lv"]] * dv[k] - th[IDX["Lθ"]] * dth[k]
            rls_l.update([da[k], dde[k]], y_l)
            y_m = dq_dot[k] - th[IDX["Mv"]] * dv[k] - th[IDX["Mθ"]] * dth[k]
            rls_m.update([da[k], dq[k], dde[k]], y_m)
        hist[:, k] = np.concatenate([rls_l.theta, rls_m.theta])

    final = {name: float(hist[i, -1]) for i, name in enumerate(RLS_PARAMS)}
    return {"time": t, "history": hist, "names": RLS_PARAMS, "final": final}
