"""
Серии вычислительных экспериментов для научной статьи.

Запуск из корня репозитория::

    python -m article.experiments --exp all --n-mc 20 --jobs 4
    python -m article.experiments --exp sources --n-mc 5      # быстрая проверка

Каждый прогон сохраняет одну строку в ``article/results/runs.csv``:
конфигурация, номер реализации, итоговые оценки и СКО ОФК-2 для
оцениваемых коэффициентов, итоговые оценки РМНК (базовый метод) и
время сходимости. Уже посчитанные пары (конфигурация, реализация)
при повторном запуске пропускаются, так что серию можно дозапускать.

Эксперименты
------------
sources    Откуда ОФК-2 берёт измерения: ОФК-1 / сырая БИНС / идеал FX1.
           Плюс РМНК на тех же сигналах (считается из тех же прогонов).
maneuvers  Пробные сигналы: дублет ±2°, ±5°, ±10°, 3-2-1-1, двойной дублет.
throttle   Автомат тяги работает / РУД зафиксирован на время манёвра.
long       То же сравнение источников и классов ИИМ, но манёвр выполняется после
           300 с полёта, когда автономная БИНС уже заметно ушла.
imu        Грубый ИИМ (1 °/ч, 500 мкg): ОФК-2 на выходах ОФК-1 и на сырой БИНС —
           здесь видно, зачем нужна первая ступень.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.model_python_port.filtering.ofk2_theory import (  # noqa: E402
    ESTIMATED_PARAM_INDICES,
    PARAM_NAMES,
)
from src.model_python_port.simulation.bins_gnss_simulation import run_simulation  # noqa: E402

from article.effective_ref import effective_reference  # noqa: E402
from article.rls_baseline import RLS_PARAMS, run_rls  # noqa: E402

# Вариант алгоритма. v1 — как в дипломе (руль в прогнозе ОФК-2 — два отсчёта
# на концах шага 0,2 с); v2 — руль подаётся в прогноз с частотой 100 Гц
# и считается «эффективный» эталон (см. article/effective_ref.py).
VARIANT = os.environ.get("ARTICLE_VARIANT", "v1")
VARIANTS = {
    "v1": {},
    "v2": {"ofk2_input_hz": 100.0, "log_truth_rates": True},
    # v3 = v2 + поправка Cbn на углы платформы φ̂ ОФК-1 + R ОФК-2 из ковариации ОФК-1
    "v3": {"ofk2_input_hz": 100.0, "log_truth_rates": True,
           "ofk1_cbn_correction": 1, "ofk2_r_from_ofk1": float(os.environ.get("ARTICLE_RK", "1.0"))},
}
RESULTS = ROOT / "article" / ("results" if VARIANT == "v1" else f"results_{VARIANT}")
RUNS_CSV = RESULTS / "runs.csv"

# Коэффициенты, которые идут в таблицы статьи (Xδt оценивается только при
# работающем автомате тяги, поэтому в общих таблицах его нет).
REPORT = ("Lα", "Lδe", "Mα", "Mq", "Mδe", "Xα", "Xδe", "Θα")
IDX = {n: i for i, n in enumerate(PARAM_NAMES)}


@dataclass(frozen=True)
class Config:
    name: str
    label: str
    maneuver: str = "doublet"
    amp_deg: float = 5.0
    unit_3211: float = 1.0
    extra_t0: tuple = ()
    source: str = "ofk1"
    throttle_hold: tuple | None = (10.0, 30.0)
    gyro_dph: float = 0.003  # СКО смещения ДУС, °/ч
    accel_ug: float = 25.0   # СКО смещения ДЛУ, мкg
    tmodel: float = 40.0
    t_man: float = 10.0  # момент начала манёвра
    turb_sigma: float = 0.0  # СКО порывов ветра, м/с (0 — спокойная атмосфера)
    eff_from: str | None = None  # конфигурация, чей эффективный эталон использовать
    filt_turb: float | None = None  # σ порывов в модели ОФК-2 (None — как в атмосфере, 0 — без модели)


CONFIGS: dict[str, Config] = {
    c.name: c
    for c in [
        # базовый вариант (участвует во всех трёх экспериментах)
        Config("base", "Дублет ±5°, ОФК-1, РУД фикс."),
        # источник измерений
        Config("src_bins", "Дублет ±5°, сырая БИНС", source="bins"),
        Config("src_truth", "Дублет ±5°, идеальные измерения", source="truth"),
        # манёвры
        Config("dbl2", "Дублет ±2°", amp_deg=2.0),
        Config("dbl10", "Дублет ±10°", amp_deg=10.0),
        Config("m3211", "3-2-1-1, ±5°, такт 1 с", maneuver="3211", amp_deg=5.0, unit_3211=1.0),
        Config("m3211_u15", "3-2-1-1, ±5°, такт 1,5 с", maneuver="3211", amp_deg=5.0, unit_3211=1.5),
        Config("m3211_u2", "3-2-1-1, ±5°, такт 2 с", maneuver="3211", amp_deg=5.0, unit_3211=2.0),
        # 3-2-1-1 с уменьшенной амплитудой: отклонения V и θ как у дублета ±5°
        Config("m3211_u15_a25", "3-2-1-1, ±2,5°, такт 1,5 с", maneuver="3211", amp_deg=2.5, unit_3211=1.5),
        Config("m3211_u2_a2", "3-2-1-1, ±2°, такт 2 с", maneuver="3211", amp_deg=2.0, unit_3211=2.0),
        Config("dbl_x2", "Двойной дублет ±5° (10 и 20 с)", extra_t0=(20.0,)),
        # класс ИИМ: грубые датчики (1 °/ч, 500 мкg) — с ОФК-1 и без
        Config("imu_ofk1", "ИИМ 1 °/ч, 500 мкg, ОФК-1", gyro_dph=1.0, accel_ug=500.0),
        Config("imu_bins", "ИИМ 1 °/ч, 500 мкg, сырая БИНС", gyro_dph=1.0, accel_ug=500.0, source="bins"),
        # длительный полёт: манёвр на 300-й секунде, ошибки БИНС успевают накопиться
        Config("L_base", "300 с, ОФК-1", t_man=300.0, tmodel=330.0, throttle_hold=(300.0, 320.0)),
        Config("L_bins", "300 с, сырая БИНС", source="bins", t_man=300.0, tmodel=330.0, throttle_hold=(300.0, 320.0)),
        Config("L_truth", "300 с, идеальные измерения", source="truth", t_man=300.0, tmodel=330.0, throttle_hold=(300.0, 320.0)),
        Config("L_imu_ofk1", "300 с, ИИМ 1 °/ч, 500 мкg, ОФК-1", gyro_dph=1.0, accel_ug=500.0, t_man=300.0, tmodel=330.0, throttle_hold=(300.0, 320.0)),
        Config("L_imu_bins", "300 с, ИИМ 1 °/ч, 500 мкg, сырая БИНС", gyro_dph=1.0, accel_ug=500.0, source="bins", t_man=300.0, tmodel=330.0, throttle_hold=(300.0, 320.0)),
        # тяга
        Config("thr_auto", "Дублет ±5°, автомат тяги включён", throttle_hold=None),
        # атмосферная турбулентность (эталон — эффективная модель в спокойном воздухе)
        Config("W05_nom", "Турбулентность 0,5 м/с, ОФК-2 без модели порывов", turb_sigma=0.5, filt_turb=0.0, eff_from="base"),
        Config("W05", "Турбулентность 0,5 м/с, ОФК-2 с моделью порывов", turb_sigma=0.5, eff_from="base"),
        Config("W15", "Турбулентность 1,5 м/с, ОФК-2 с моделью порывов", turb_sigma=1.5, eff_from="base"),
        Config("W15_x4", "Турбулентность 1,5 м/с, 4 дублета, с моделью порывов", turb_sigma=1.5,
               extra_t0=(20.0, 30.0, 40.0), tmodel=60.0, throttle_hold=(10.0, 50.0), eff_from="dbl_x4"),
        Config("dbl_x4", "4 дублета ±5° (10, 20, 30, 40 с)", extra_t0=(20.0, 30.0, 40.0), tmodel=60.0,
               throttle_hold=(10.0, 50.0)),
    ]
}

EXPERIMENTS = {
    "sources": ["base", "src_bins", "src_truth"],
    "maneuvers": ["dbl2", "base", "dbl10", "m3211", "m3211_u15", "m3211_u2", "m3211_u15_a25", "m3211_u2_a2", "dbl_x2"],
    "throttle": ["base", "thr_auto"],
    "imu": ["imu_ofk1", "imu_bins"],
    "long": ["L_base", "L_bins", "L_truth", "L_imu_ofk1", "L_imu_bins"],
    "wind": ["base", "W05_nom", "W05", "W15", "dbl_x4", "W15_x4"],
}


def _convergence_time(t: np.ndarray, est: np.ndarray, ref: float, t_man: float, tol: float = 0.05) -> float:
    """Время от начала манёвра, после которого |оценка−эталон| ≤ tol·|эталон| до конца прогона."""
    rel = np.abs(est - ref) / max(abs(ref), 1e-9)
    bad = np.where(rel > tol)[0]
    if bad.size == 0:
        return 0.0
    if bad[-1] == t.size - 1:
        return float("nan")
    return float(max(t[bad[-1] + 1] - t_man, 0.0))


def run_one(args: tuple[str, int]) -> dict:
    cfg_name, k = args
    cfg = CONFIGS[cfg_name]
    t0 = time.time()
    data = run_simulation(
        tmodel=cfg.tmodel,
        dt=1e-3,
        dt_gnss=0.1,
        dt_ofk2=0.2,
        elevator_maneuver=cfg.maneuver,
        elevator_doublet_amp_deg=cfg.amp_deg,
        elevator_3211_t0=cfg.t_man,
        elevator_doublet_t0=cfg.t_man,
        elevator_3211_unit=cfg.unit_3211,
        elevator_extra_t0=tuple(cfg.extra_t0),
        ofk2_source=cfg.source,
        throttle_hold=cfg.throttle_hold,
        imu_gyro_bias_dph=cfg.gyro_dph,
        imu_accel_bias_ug=cfg.accel_ug,
        seed_imu=1000 + 7 * k,
        seed_gnss=5000 + 11 * k,
        turb_sigma=cfg.turb_sigma,
        ofk2_turb_sigma=cfg.turb_sigma if cfg.filt_turb is None else cfg.filt_turb,
        seed_turb=9000 + 13 * k,
        verbose=False,
        **VARIANTS[VARIANT],
    )
    th = np.asarray(data["sp_theory_vec"], dtype=float)
    t = np.asarray(data["ofk2_time"], dtype=float)
    par = np.asarray(data["ofk2_params"], dtype=float)
    std = np.asarray(data["ofk2_std"], dtype=float)

    eff = effective_reference(data, cfg.t_man) if "truth_rates" in data else None
    row = {"config": cfg_name, "run": k, "wall_s": round(time.time() - t0, 1)}
    for n in PARAM_NAMES:
        i = IDX[n]
        if i not in ESTIMATED_PARAM_INDICES:
            continue
        row[f"theory_{n}"] = th[i]
        row[f"ekf_{n}"] = par[i, -1]
        row[f"std_{n}"] = std[i, -1]
        row[f"tconv_{n}"] = _convergence_time(t, par[i], th[i], cfg.t_man)
        if eff is not None:
            row[f"eff_{n}"] = eff[i]
    rls = run_rls(data)
    for n in RLS_PARAMS:
        row[f"rls_{n}"] = rls["final"][n]
    # сохранить истории для графиков сходимости (только первая реализация)
    if k == 0:
        np.savez_compressed(
            RESULTS / f"history_{cfg_name}.npz",
            t=t,
            params=par,
            std=std,
            theory=th,
            eff=eff if eff is not None else th,
            names=np.array(PARAM_NAMES),
            rls_t=rls["time"],
            rls_hist=rls["history"],
            rls_names=np.array(RLS_PARAMS),
            u=np.asarray(data["u"]),
            time_gnss=np.asarray(data["time"]),
        )
    return row


def _done_pairs() -> set[tuple[str, int]]:
    if not RUNS_CSV.exists():
        return set()
    with RUNS_CSV.open(newline="", encoding="utf-8") as f:
        return {(r["config"], int(r["run"])) for r in csv.DictReader(f)}


def _append(row: dict) -> None:
    new = not RUNS_CSV.exists()
    with RUNS_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", choices=["all", *EXPERIMENTS.keys()])
    ap.add_argument("--n-mc", type=int, default=20, help="число реализаций Монте-Карло на конфигурацию")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    names = sorted({n for e, ns in EXPERIMENTS.items() if a.exp in ("all", e) for n in ns},
                   key=list(CONFIGS).index)
    done = _done_pairs()
    tasks = [(n, k) for n in names for k in range(a.n_mc) if (n, k) not in done]
    print(f"Конфигураций: {len(names)}, прогонов к выполнению: {len(tasks)}, процессов: {a.jobs}")
    t0 = time.time()
    with Pool(a.jobs) as pool:
        for j, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            _append(row)
            el = time.time() - t0
            print(f"[{j}/{len(tasks)}] {row['config']} #{row['run']}  "
                  f"{row['wall_s']} с, всего {el / 60:.1f} мин", flush=True)
    print("Готово. Сводка: python -m article.analyze")


if __name__ == "__main__":
    main()
