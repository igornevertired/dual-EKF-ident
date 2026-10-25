"""
Матрицы ОФК-1. Сюда не входят шаг КФ и поправки — только F, G, H, Q.

Поблочный перенос ``BINS_OFK_2ch.m`` (линеаризованная модель ошибок БИНС для ОФК).

Состояние ``X`` размерности **13** в порядке столбцов матрицы ``F`` из MATLAB (см. комментарии
внутри ``build_bins_ofk_2ch_matrices``). Измерений — **4** (φ, λ, Vn, Ve), как в ``MODELING_1.m``.

Оси. Модель ошибок записана в осях «север, восток, вниз» (NED). БИНС ведёт ``Cbn`` из
связанных осей FX1 (вперёд, вверх, вправо) в оси «север, вверх, восток», поэтому матрица
перехода «связанные → NED» — ``C_NED = T·Cbn``, где ``T`` переставляет оси N,Up,E → N,E,D.
В MATLAB вместо неё бралась ``C2`` по углам ``C_ANG(C1)``; ``C_ANG`` рассчитан на другую
конвенцию матрицы, и углы получались неверными (курс ≈102°, крен 90° в горизонтальном полёте).
Смещения ДУС/ДЛУ в состоянии — в связанных осях FX1, как показания ``w_m``, ``a_m``.
"""

from __future__ import annotations

import numpy as np

from ..common.earthmodel import earthmodel

# N, Up, E → N, E, D
_T_NUE_TO_NED = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def body_to_ned(cbn: np.ndarray) -> np.ndarray:
    """Матрица перехода из связанных осей FX1 в оси NED по ``Cbn`` БИНС (связанные → N,Up,E)."""
    return _T_NUE_TO_NED @ np.asarray(cbn, dtype=float)


def build_bins_ofk_2ch_matrices(
    a_body_b: np.ndarray,
    cbn: np.ndarray,
    np_bins: np.ndarray,
    dt_nav: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычислить ``F (13×13)``, ``G (13×6)``, ``H (4×13)``, ``Q (6×6)`` по ``BINS_OFK_2ch.m``.

    Параметры
    ----------
    a_body_b
        Ускорение в связанной СК (выход акселерометровой линии), м/с².
    cbn
        Матрица ориентации БИНС: связанные оси FX1 → N, Up, E (``C1`` в MATLAB).
    np_bins
        Навиг. вектор БИНС в соглашении симулятора: ``[Vn, V_h_stored, Ve, h, φ, λ]``.
        По MATLAB ``V_h = -NP1(2)`` (скорость вниз) берётся ``V_h = -np_bins[1]``.
    dt_nav
        Шаг между обновлениями ГНСС (``dt_gnss``), с — нужен только для расчёта ``Q``.
    """
    c2 = body_to_ned(cbn)  # связанные → NED (в MATLAB — C2 по углам C_ANG)

    alt = float(np_bins[3])
    fi = float(np_bins[4])
    lm = float(np_bins[5])
    vn = float(np_bins[0])
    vh_ml = -float(np_bins[1])
    ve = float(np_bins[2])

    n_vec = c2 @ np.asarray(a_body_b, dtype=float).reshape(3)
    # EARTHMODEL: R1 — первый вертикал, R2 — меридиан ([Gg, Re, Rn] = EARTHMODEL в MATLAB)
    _gg, r1, r2, _gtg = earthmodel(alt, fi, lm)
    rn_m = r2
    re_m = r1

    o33 = np.zeros((3, 3))
    o23 = np.zeros((2, 3))
    o32 = np.zeros((3, 2))
    ue = 7292115.0e-11

    wf = np.array([ue * np.cos(fi), 0.0, -ue * np.sin(fi)], dtype=float) + np.array(
        [ve / re_m, -vn / rn_m, -ve * np.tan(fi) / re_m],
        dtype=float,
    )

    wx, wy, wz = float(wf[0]), float(wf[1]), float(wf[2])
    f11 = -np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=float,
    )
    f12 = np.array(
        [[0.0, -1.0 / re_m], [1.0 / rn_m, 0.0], [0.0, np.tan(fi) / re_m]],
        dtype=float,
    )
    f13 = np.array(
        [
            [ue * np.sin(fi), 0.0],
            [0.0, 0.0],
            [
                ue * np.cos(fi)
                + ve / (re_m * np.cos(fi) ** 2),
                0.0,
            ],
        ],
        dtype=float,
    )

    nx, ny, nz = float(n_vec[0]), float(n_vec[1]), float(n_vec[2])
    f21 = -np.array([[0.0, -nz, ny], [nz, 0.0, -nx]], dtype=float)

    f22 = np.array(
        [
            [
                vh_ml / rn_m,
                (-2.0 * ve * np.tan(fi) / re_m) - 2.0 * ue * np.sin(fi),
            ],
            [
                (ve * np.tan(fi) / re_m) + 2.0 * ue * np.sin(fi),
                (vn * np.tan(fi) + vh_ml) / re_m,
            ],
        ],
        dtype=float,
    )
    cf = np.cos(fi) ** 2
    f23 = np.array(
        [
            [
                (ve**2 / (re_m * cf)) - 2.0 * ve * ue * np.cos(fi),
                0.0,
            ],
            [
                (vn * ve / (re_m * cf))
                + 2.0 * vn * ue * np.cos(fi)
                - 2.0 * vh_ml * ue * np.sin(fi),
                0.0,
            ],
        ],
        dtype=float,
    )

    f32 = np.array([[1.0 / rn_m, 0.0], [0.0, 1.0 / (re_m * np.cos(fi))]], dtype=float)
    f33 = np.array([[0.0, 0.0], [ve * np.sin(fi) / (re_m * cf), 0.0]], dtype=float)

    c23 = c2[:2, :].copy()

    row1 = np.hstack([f11, f12, f13, o33, c2])
    row2 = np.hstack([f21, f22, f23, c23, o23])
    row3 = np.hstack([o23, f32, f33, o23, o23])
    row4 = np.hstack([o33, o32, o32, o33, o33])
    row5 = np.hstack([o33, o32, o32, o33, o33])
    f_ml = np.vstack([row1, row2, row3, row4, row5])

    g_ml = np.vstack(
        [
            np.hstack([o33, c2]),
            np.hstack([c23, o23]),
            np.hstack([o23, o23]),
            np.hstack([o33, o33]),
            np.hstack([o33, o33]),
        ]
    )
    h_ml = np.zeros((4, 13))
    h_ml[0, 5] = 1.0  # MATLAB (1,6)
    h_ml[1, 6] = 1.0  # MATLAB (2,7)
    h_ml[2, 3] = 1.0  # MATLAB (3,4)
    h_ml[3, 4] = 1.0  # MATLAB (4,5)

    wq = np.array(
        [
            20e-10,
            20e-10,
            20e-10,
            25e-7,
            25e-7,
            25e-7,
        ],
        dtype=float,
    )
    q_ml = np.diag((wq**2) / float(dt_nav))

    return f_ml, g_ml.astype(float), h_ml.astype(float), q_ml.astype(float)


def build_bins_ofk_6ch_matrices(
    a_body_b: np.ndarray,
    cbn: np.ndarray,
    np_bins: np.ndarray,
    dt_nav: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Матрицы ОФК для **6** измерений ГНСС: φ, λ, Vn, Ve, Vh, h.

    Состояние **15**: первые 13 — ``BINS_OFK_2ch.m``, индексы 13–14 — ошибки
    вертикальной скорости ``np_bins[1]`` и высоты ``np_bins[3]``.
    """
    f13, g13, h4, q6 = build_bins_ofk_2ch_matrices(
        a_body_b, cbn, np_bins, dt_nav
    )

    c2 = body_to_ned(cbn)
    n_vec = c2 @ np.asarray(a_body_b, dtype=float).reshape(3)
    nx, ny = float(n_vec[0]), float(n_vec[1])
    c_up = -c2[2, :]  # строка «вверх» матрицы связанные → географические

    alt = float(np_bins[3])
    fi = float(np_bins[4])
    lm = float(np_bins[5])
    vn = float(np_bins[0])
    ve = float(np_bins[2])
    gg, r1, r2, _gtg = earthmodel(alt, fi, lm)  # R1 — первый вертикал, R2 — меридиан
    ue = 7292115.0e-11
    g_up = float(gg[1])

    f15 = np.zeros((15, 15), dtype=float)
    f15[:13, :13] = f13
    # Вертикаль из механизации _navigation (Vh вверх, δV_h = −δV_D):
    # δV̇_h: ориентация, ДЛУ, кориолис/перенос от δVn,δVe,δφ, гравитация от δh.
    # Ориентация: δV̇ = φ×n (как F21), компонента «вверх» = −(φx·ny − φy·nx).
    f15[13, 0:3] = np.array([-ny, nx, 0.0], dtype=float)
    f15[13, 3] = 2.0 * vn / r2
    f15[13, 4] = 2.0 * ve / r1 + 2.0 * ue * np.cos(fi)
    f15[13, 5] = -2.0 * ue * np.sin(fi) * ve
    f15[13, 7:10] = c_up
    f15[13, 14] = 2.0 * abs(g_up) / r1
    f15[14, 13] = 1.0
    # Обратная связь: δVh в горизонтальные ускорения (перенос и кориолис).
    f15[3, 13] = -vn / r2
    f15[4, 13] = -ve / r1 - 2.0 * ue * np.cos(fi)

    g15 = np.zeros((15, 6), dtype=float)
    g15[:13, :] = g13
    g15[13, 0:3] = c_up  # шум ДЛУ (столбцы 0–2, как у горизонтальных скоростей)

    h15 = np.zeros((6, 15), dtype=float)
    h15[:4, :13] = h4
    h15[4, 13] = 1.0
    h15[5, 14] = 1.0

    return f15.astype(float), g15.astype(float), h15.astype(float), q6.astype(float)
