"""Рисунки и сводные таблицы для статьи по результатам results/real (и контрольного прогона results/).

Запуск: python analysis/real_figures.py --real results/real --smoke results --out results/real/figures
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})
COL = {"A": "#257de0", "A+G": "#f47230", "A+Gs": "#00b894", "AF": "#8a8a8a", "AF+Gs": "#6a4ce2"}
MRK = {"A": "o", "A+G": "s", "A+Gs": "^", "AF": "D", "AF+Gs": "v"}
LABEL = {"A": "A (local/aggregated)", "A+G": "A+G (all 25 graph features)", "A+Gs": "A+Gs (label-free graph features)",
         "AF": "AF (all 165 Elliptic features)", "AF+Gs": "AF+Gs"}
ALGOS = ["LR", "RF", "GB"]


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def ci(vals):
    a = np.asarray(vals, dtype=float)
    if len(a) < 2 or np.allclose(a, a[0]):
        return a.mean(), 0.0
    return a.mean(), student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_protocol(out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 1.55))
    ax.set_xlim(0.5, 49.5)
    ax.set_ylim(0, 1.6)
    ax.grid(False)
    for s, e, c, lab, xc in ((1, 29, "#cfe0f7", "fit (steps 1–29)", 15), (30, 34, "#fde0cf", "threshold\n(30–34)", 32),
                             (35, 49, "#e8e8e8", "test (35–49)", 39)):
        ax.add_patch(plt.Rectangle((s - 0.5, 0.75), e - s + 1, 0.55, color=c, lw=0))
        ax.text(xc, 1.02, lab, ha="center", va="center", fontsize=7.5, color="#191919", linespacing=0.95)
    ax.add_patch(plt.Rectangle((0.5, 0.15), 34, 0.4, fill=False, ec="#257de0", lw=1.2))
    ax.text(17.5, 0.35, "final model refit on steps 1–34 with the selected threshold", ha="center", va="center",
            fontsize=7.5, color="#191919")
    ax.axvline(43, ymin=0.45, ymax=0.85, color="#191919", lw=0.8, ls=":")
    ax.text(42.6, 1.45, "dark-market shutdown (step 43)", fontsize=7, color="#444444", ha="center")
    ax.set_yticks([])
    ax.set_xticks([1, 10, 20, 29, 34, 43, 49])
    ax.set_xlabel("Elliptic time step (all 234,355 edges connect transactions of the same step)")
    ax.spines["left"].set_visible(False)
    save(fig, out, "fig1_protocol")


def fig_f1(e_rows, t_rows, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.55, 1]})
    for ax, rows, fsets, title in ((axes[0], e_rows, ["A", "A+G", "A+Gs", "AF"], "Bitcoin (Elliptic), temporal test"),
                                   (axes[1], t_rows, ["A", "A+G"], "Ethereum (accounts), 5-fold CV")):
        width = 0.8 / len(fsets)
        rng = np.random.default_rng(0)
        for j, fs in enumerate(fsets):
            for i, algo in enumerate(ALGOS):
                vals = [r["f1"] for r in rows if r["algo"] == algo and r["feature_set"] == fs]
                x = i + (j - (len(fsets) - 1) / 2) * width
                ax.scatter(x + rng.uniform(-0.04, 0.04, len(vals)), vals, s=7, color=COL[fs], alpha=0.35, lw=0)
                m, h = ci(vals)
                ax.errorbar(x, m, yerr=h, fmt=MRK[fs], color=COL[fs], ms=5, mec="white", mew=0.8, capsize=2,
                            lw=1.2, label=LABEL[fs] if i == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels(ALGOS)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_ylabel("Illicit-class F1")
    axes[0].legend(loc="lower right", fontsize=6.6, frameon=False)
    axes[1].legend(loc="lower right", fontsize=6.6, frameon=False)
    fig.tight_layout()
    save(fig, out, "fig2_f1_by_feature_set")


def fig_steps(steps_rows, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
    steps = sorted({int(r["timestep"]) for r in steps_rows})
    for ax, algo in zip(axes, ALGOS, strict=True):
        for fs in ("A", "A+G", "AF"):
            ys = [np.mean([r["f1"] for r in steps_rows if r["algo"] == algo and r["feature_set"] == fs
                           and int(r["timestep"]) == s]) for s in steps]
            ax.plot(steps, ys, color=COL[fs], lw=1.6, marker=MRK[fs], ms=3.2, label=fs)
        ax.axvline(43, color="#191919", lw=0.7, ls=":")
        ax.set_title(algo, fontsize=8.5, loc="left")
        ax.set_xticks([35, 40, 43, 45, 49])
        ax.set_xlabel("Test time step")
    axes[0].set_ylabel("Illicit-class F1 (mean of 10 seeds)")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig3_f1_per_step")


def fig_pilot_vs_real(smoke_rows, e_rows, t_rows, out: Path):
    fig, ax = plt.subplots(figsize=(5.6, 2.4))
    groups = [("Synthetic pilot\n(generator with homophily)", smoke_rows, "seed"),
              ("Bitcoin (Elliptic)\nreal data", e_rows, "seed"),
              ("Ethereum\nreal data", t_rows, "seed")]
    algo_col = {"LR": "#257de0", "RF": "#f47230", "GB": "#00b894"}
    for gi, (_, rows, key) in enumerate(groups):
        for ai, algo in enumerate(ALGOS):
            base = {r[key]: r["f1"] for r in rows if r["algo"] == algo and r["feature_set"] == "A"}
            new = {r[key]: r["f1"] for r in rows if r["algo"] == algo and r["feature_set"] == "A+G"}
            d = [new[k] - base[k] for k in base]
            m, h = ci(d)
            x = gi + (ai - 1) * 0.22
            ax.bar(x, m, width=0.2, color=algo_col[algo], label=algo if gi == 0 else None)
            ax.errorbar(x, m, yerr=h, color="#191919", lw=0.9, capsize=2)
            ax.text(x, m + h + 0.012 if m >= 0 else m - h - 0.012, f"{m:+.2f}".replace("-", "\u2212"),
                    ha="center", va="bottom" if m >= 0 else "top", fontsize=6.5, color="#191919")
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    ax.set_ylabel("ΔF1 = F1(A+G) − F1(A)\n(paired by seed, mean ± 95% CI)")
    ax.set_ylim(-0.22, 0.75)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    save(fig, out, "fig5_pilot_vs_real")


def fig_label_shift(stats, out: Path):
    d = stats["diagnostics"]
    labels = ["Train, illicit\n(steps 1–34)", "Train, licit\n(steps 1–34)", "Test, all labeled\n(steps 35–49)"]
    vals = [d["dist_lt3_share_train_illicit"], d["dist_lt3_share_train_licit"], d["dist_lt3_share_test"]]
    cols = ["#f47230", "#257de0", "#8a8a8a"]
    fig, ax = plt.subplots(figsize=(4.6, 2.2))
    ax.barh(range(3), [v * 100 for v in vals], color=cols, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v * 100 + 1.5, i, f"{v * 100:.1f}%", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of nodes with dist_illicit < 3, %\n(a known illicit node within two hops)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out, "fig4_label_feature_shift")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="results/real")
    ap.add_argument("--smoke", default="results")
    ap.add_argument("--out", default="results/real/figures")
    a = ap.parse_args()
    real, out = Path(a.real), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    e_rows, t_rows = read(real / "elliptic_runs.csv"), read(real / "ethereum_runs.csv")
    fig_protocol(out)
    fig_f1(e_rows, t_rows, out)
    fig_steps(read(real / "elliptic_per_step.csv"), out)
    fig_label_shift(json.loads((real / "stats.json").read_text(encoding="utf-8")), out)
    fig_pilot_vs_real(read(Path(a.smoke) / "smoke_runs.csv"), e_rows, t_rows, out)
    print(json.dumps(sorted(p.name for p in out.iterdir())))
