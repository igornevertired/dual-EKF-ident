"""
Сводка серий Монте-Карло для статьи: таблицы и графики.

    python -m article.analyze

Читает ``article/results/runs.csv`` (см. ``article.experiments``) и пишет:

    results/summary.md          — таблицы в Markdown (для вставки в статью)
    results/summary.csv         — то же в CSV
    results/fig_<exp>.png       — средняя ошибка по коэффициентам, по экспериментам
    results/fig_ekf_vs_rls.png  — ОФК-2 против РМНК
    results/fig_history_base.png — сходимость оценок в базовом варианте
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from article.experiments import CONFIGS, EXPERIMENTS, REPORT, RESULTS, RUNS_CSV, VARIANT  # noqa: E402
from article.rls_baseline import RLS_PARAMS  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
TEX = {"Lα": r"$L_\alpha$", "Lδe": r"$L_{\delta e}$", "Mα": r"$M_\alpha$", "Mq": r"$M_q$",
       "Mδe": r"$M_{\delta e}$", "Xα": r"$X_\alpha$", "Xδe": r"$X_{\delta e}$", "Θα": r"$\Theta_\alpha$"}


def load() -> dict[str, list[dict]]:
    by_cfg: dict[str, list[dict]] = defaultdict(list)
    with RUNS_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_cfg[r["config"]].append({k: (v if k == "config" else float(v)) for k, v in r.items()})
    # Для прогонов в турбулентности эталон — эффективная модель того же манёвра
    # в спокойном воздухе (собственные «истинные» производные содержат порывы).
    for name, rows in by_cfg.items():
        src = CONFIGS[name].eff_from if name in CONFIGS else None
        if src and by_cfg.get(src) and f"eff_{REPORT[0]}" in by_cfg[src][0]:
            for n in REPORT:
                ref = float(np.mean([r[f"eff_{n}"] for r in by_cfg[src]]))
                for r in rows:
                    r[f"eff_{n}"] = ref
    return by_cfg


def stats(rows: list[dict], prefix: str, names, ref: str = "theory") -> dict[str, dict[str, float]]:
    """ref = "theory" — якобиан в точке балансировки; "eff" — эффективный эталон.

    Относительная ошибка всегда нормируется на |якобиан|, чтобы проценты
    для двух эталонов были сопоставимы.
    """
    out = {}
    for n in names:
        th0 = np.array([r[f"theory_{n}"] for r in rows])
        th = np.array([r[f"{ref}_{n}"] for r in rows])
        est = np.array([r[f"{prefix}_{n}"] for r in rows])
        rel = (est - th) / np.abs(th0) * 100.0
        d = {"mae": float(np.mean(np.abs(rel))), "bias": float(np.mean(rel)), "sd": float(np.std(rel, ddof=1)) if rel.size > 1 else 0.0}
        if prefix == "ekf":
            sd = np.array([r[f"std_{n}"] for r in rows])
            d["in3s"] = float(np.mean(np.abs(est - th) <= 3 * sd) * 100.0)
            tc = np.array([r[f"tconv_{n}"] for r in rows])
            d["tconv"] = float(np.nanmedian(tc)) if np.any(np.isfinite(tc)) else float("nan")
            d["nconv"] = float(np.mean(np.isfinite(tc)) * 100.0)
        out[n] = d
    return out


def fmt(x: float, nd: int = 1) -> str:
    return "–" if not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def has_eff(data) -> bool:
    return any("eff_Lα" in r for rows in data.values() for r in rows[:1])


def main() -> None:
    data = load()
    md = [f"# Сводка серий Монте-Карло (вариант {VARIANT})", ""]
    csv_rows = []
    if has_eff(data):
        md += [
            "Ошибки даны относительно двух эталонов: **якобиана** FX1 в точке балансировки",
            "и **эффективного** эталона — наилучшей линейной модели вдоль фактической",
            "траектории манёвра (МНК по истинным производным FX1). «Нелинейность» —",
            "расхождение этих эталонов, т. е. то, что не может быть устранено никаким",
            "линейным идентификатором. Все проценты нормированы на |якобиан|.", "",
        ]

    for exp, cfgs in EXPERIMENTS.items():
        cfgs = [c for c in cfgs if c in data]
        if not cfgs:
            continue
        md += [f"## Эксперимент «{exp}»", "",
               "Средняя абсолютная относительная ошибка оценки, % (± СКО по реализациям)", "",
               "| Вариант | N | " + " | ".join(REPORT) + " | Среднее |",
               "|---|---|" + "---|" * (len(REPORT) + 1)]
        for c in cfgs:
            s = stats(data[c], "ekf", REPORT)
            mean = np.mean([s[n]["mae"] for n in REPORT])
            md.append(f"| {CONFIGS[c].label} | {len(data[c])} | "
                      + " | ".join(f"{fmt(s[n]['mae'])} ± {fmt(s[n]['sd'])}" for n in REPORT)
                      + f" | {fmt(mean)} |")
            for n in REPORT:
                csv_rows.append({"experiment": exp, "config": c, "label": CONFIGS[c].label, "method": "ОФК-2",
                                 "coef": n, "N": len(data[c]), **{k: round(v, 3) for k, v in s[n].items()}})
        md += ["", "Доля реализаций, где ошибка в пределах 3σ фильтра, % / медианное время сходимости до 5 %, с", "",
               "| Вариант | " + " | ".join(REPORT) + " |", "|---|" + "---|" * len(REPORT)]
        for c in cfgs:
            s = stats(data[c], "ekf", REPORT)
            md.append(f"| {CONFIGS[c].label} | " + " | ".join(f"{fmt(s[n]['in3s'], 0)} / {fmt(s[n]['tconv'])}" for n in REPORT) + " |")
        md.append("")
        if has_eff({c: data[c] for c in cfgs}):
            md += ["Относительно **эффективного** эталона: ошибка ОФК-2, % (± СКО) | доля в пределах 3σ, %", "",
                   "| Вариант | " + " | ".join(REPORT) + " | Среднее | Нелинейность, среднее |",
                   "|---|" + "---|" * (len(REPORT) + 2)]
            for c in cfgs:
                s = stats(data[c], "ekf", REPORT, ref="eff")
                nl = stats(data[c], "eff", REPORT)  # эфф. эталон против якобиана
                md.append(f"| {CONFIGS[c].label} | "
                          + " | ".join(f"{fmt(s[n]['mae'])} ± {fmt(s[n]['sd'])} / {fmt(s[n]['in3s'], 0)}" for n in REPORT)
                          + f" | {fmt(np.mean([s[n]['mae'] for n in REPORT]))}"
                          + f" | {fmt(np.mean([nl[n]['mae'] for n in REPORT]))} |")
                for n in REPORT:
                    csv_rows.append({"experiment": exp, "config": c, "label": CONFIGS[c].label,
                                     "method": "ОФК-2 (эфф. эталон)", "coef": n, "N": len(data[c]),
                                     **{k: round(v, 3) for k, v in s[n].items()}})
            md.append("")
            _plot_exp(exp, cfgs, data, ref="eff")
        # Идентифицируемость: итоговое СКО фильтра σ/|якобиан| (среднее по реализациям).
        # Малая σ — коэффициент хорошо наблюдаем на этом манёвре, большая — слабо.
        md += ["Итоговое СКО оценки по ковариации ОФК-2, % от |якобиана| (идентифицируемость)", "",
               "| Вариант | " + " | ".join(REPORT) + " |", "|---|" + "---|" * len(REPORT)]
        for c in cfgs:
            md.append(f"| {CONFIGS[c].label} | " + " | ".join(
                fmt(100.0 * np.mean([r[f"std_{n}"] / max(abs(r[f"theory_{n}"]), 1e-12) for r in data[c]]))
                for n in REPORT) + " |")
        md.append("")
        _plot_exp(exp, cfgs, data)

    # ОФК-2 против РМНК
    md += ["## ОФК-2 против РМНК (метод ошибки уравнения)", "",
           "Средняя абсолютная относительная ошибка, %", "",
           "| Вариант | Метод | " + " | ".join(RLS_PARAMS) + " | Среднее |", "|---|---|" + "---|" * (len(RLS_PARAMS) + 1)]
    for c in [c for c in CONFIGS if c in data]:
        for meth, pref in (("ОФК-2", "ekf"), ("РМНК", "rls")):
            s = stats(data[c], pref, RLS_PARAMS)
            md.append(f"| {CONFIGS[c].label} | {meth} | " + " | ".join(fmt(s[n]["mae"]) for n in RLS_PARAMS)
                      + f" | {fmt(np.mean([s[n]['mae'] for n in RLS_PARAMS]))} |")
            if pref == "rls":
                for n in RLS_PARAMS:
                    csv_rows.append({"experiment": "rls", "config": c, "label": CONFIGS[c].label, "method": "РМНК",
                                     "coef": n, "N": len(data[c]), **{k: round(v, 3) for k, v in s[n].items()}})
    md.append("")
    if has_eff(data):
        md += ["То же относительно **эффективного** эталона, %", "",
               "| Вариант | Метод | " + " | ".join(RLS_PARAMS) + " | Среднее |", "|---|---|" + "---|" * (len(RLS_PARAMS) + 1)]
        for c in [c for c in CONFIGS if c in data]:
            for meth, pref in (("ОФК-2", "ekf"), ("РМНК", "rls")):
                s = stats(data[c], pref, RLS_PARAMS, ref="eff")
                md.append(f"| {CONFIGS[c].label} | {meth} | " + " | ".join(fmt(s[n]["mae"]) for n in RLS_PARAMS)
                          + f" | {fmt(np.mean([s[n]['mae'] for n in RLS_PARAMS]))} |")
        md.append("")
    _plot_rls(data, ("base", "src_bins", "imu_ofk1", "imu_bins"), "fig_ekf_vs_rls.png")
    _plot_rls(data, ("L_base", "L_bins", "L_imu_ofk1", "L_imu_bins"), "fig_ekf_vs_rls_long.png")
    for c in ("base", "L_base", "L_imu_ofk1", "L_imu_bins"):
        _plot_history(c)

    (RESULTS / "summary.md").write_text("\n".join(md), encoding="utf-8")
    keys = sorted({k for r in csv_rows for k in r}, key=lambda k: list(csv_rows[0]).index(k) if k in csv_rows[0] else 99)
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    print((RESULTS / "summary.md").read_text(encoding="utf-8"))


def _plot_exp(exp: str, cfgs: list[str], data, ref: str = "theory") -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    w = 0.8 / len(cfgs)
    x = np.arange(len(REPORT))
    for j, c in enumerate(cfgs):
        s = stats(data[c], "ekf", REPORT, ref=ref)
        ax.bar(x + (j - (len(cfgs) - 1) / 2) * w, [s[n]["mae"] for n in REPORT], w,
               yerr=[s[n]["sd"] for n in REPORT], capsize=2, label=CONFIGS[c].label)
    ax.set_xticks(x, [TEX[n] for n in REPORT])
    ax.set_ylabel("Ошибка, %")
    ax.set_title("относительно эффективного эталона" if ref == "eff" else "относительно якобиана", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.set_figheight(3.2 + 0.18 * ((len(cfgs) + 1) // 2))
    fig.savefig(RESULTS / (f"fig_{exp}_eff.png" if ref == "eff" else f"fig_{exp}.png"), dpi=200,
                bbox_inches="tight")
    plt.close(fig)


def _plot_rls(data, wanted, fname) -> None:
    cfgs = [c for c in wanted if c in data]
    if not cfgs:
        return
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    x = np.arange(len(RLS_PARAMS))
    w = 0.8 / (2 * len(cfgs))
    j = 0
    for c in cfgs:
        for meth, pref, hatch in (("ОФК-2", "ekf", None), ("РМНК", "rls", "//")):
            s = stats(data[c], pref, RLS_PARAMS)
            ax.bar(x + (j - (2 * len(cfgs) - 1) / 2) * w, [s[n]["mae"] for n in RLS_PARAMS], w,
                   hatch=hatch, label=f"{meth}: {CONFIGS[c].label}")
            j += 1
    ax.set_xticks(x, [TEX[n] for n in RLS_PARAMS])
    ax.set_ylabel("Ошибка, %")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=200)
    plt.close(fig)


def _plot_history(cfg: str) -> None:
    p = RESULTS / f"history_{cfg}.npz"
    if not p.exists():
        return
    h = np.load(p, allow_pickle=False)
    names = list(h["names"])
    fig, axs = plt.subplots(4, 2, figsize=(7.0, 8.0), sharex=True)
    for ax, n in zip(axs.flat, REPORT):
        i = names.index(n)
        est, sd, th = h["params"][i], h["std"][i], h["theory"][i]
        ax.fill_between(h["t"], est - 3 * sd, est + 3 * sd, alpha=0.2, lw=0)
        ax.plot(h["t"], est, lw=1.2, label="ОФК-2")
        if n in list(h["rls_names"]):
            ax.plot(h["rls_t"], h["rls_hist"][list(h["rls_names"]).index(n)], lw=1.0, ls="--", label="РМНК")
        ax.axhline(th, color="k", lw=0.8, label="якобиан")
        if "eff" in h.files and not np.isclose(h["eff"][i], th):
            ax.axhline(h["eff"][i], color="k", lw=0.8, ls=":", label="эфф. эталон")
        lo, hi = sorted([th * 0.6, th * 1.4])
        ax.set_ylim(lo, hi)
        ax.set_title(TEX[n], fontsize=10)
        t_man = CONFIGS[cfg].t_man
        ax.set_xlim(max(t_man - 10.0, 0.0), CONFIGS[cfg].tmodel)
    axs[0, 0].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("t, с")
    fig.suptitle(CONFIGS[cfg].label, fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / f"fig_history_{cfg}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
