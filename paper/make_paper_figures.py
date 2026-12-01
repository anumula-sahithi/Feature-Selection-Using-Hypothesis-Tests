
# ADDED (Claude, 2026-11-24): compact, legible figures for the IEEE paper.
# Reads saved CSVs only; runs no experiments.
#   python3 make_paper_figures.py    (from anywhere)

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# EDITED (Claude, 2026-12-01): repository layout has california/ and synthetic/ folders.
ROOT = os.path.dirname(HERE)
SYN = os.path.join(ROOT, "synthetic")
CAL = os.path.join(ROOT, "california")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "pdf.fonttype": 42})


def fig_calibration():
    d = pd.read_csv(os.path.join(SYN, "step14_calibration.csv"))
    # Some methods appear twice (5,000-rep run and 1,000-rep resampling run); keep the larger.
    d = d.sort_values("Repetitions", ascending=False).drop_duplicates(["Scenario", "n", "Method"])
    col = "Type-I error (%)"
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    style = {"GLRT": ("tab:blue", "o"), "Wald": ("tab:red", "v"), "Score": ("tab:green", "^"),
             "F": ("tab:purple", "D"), "HC3": ("tab:orange", "s"),
             "Permutation GLRT": ("black", "x"), "Wild-bootstrap HC3": ("black", "x")}
    for ax, scen, title in [(axes[0], "A: homoscedastic", "(a) Constant noise variance"),
                            (axes[1], "B: heteroscedastic (SD = 0.3 + X3^2)",
                             "(b) Noise variance driven by the tested feature")]:
        s = d[d.Scenario == scen]
        for m in s.Method.unique():
            t = s[s.Method == m].sort_values("n")
            c, mk = style[m]
            ax.plot(t.n, t[col], color=c, marker=mk, ls="--" if "Perm" in m or "Wild" in m else "-", label=m)
        ax.axhline(5, color="grey", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlabel("Sample size n"); ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("False-alarm rate (%)")
    axes[0].set_ylim(3, 10)
    axes[1].set_ylim(0, 42)
    axes[0].legend(ncol=2, loc="upper right")
    axes[1].legend(ncol=2, loc="center right")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_calibration.pdf"))
    plt.close(fig)


def fig_naive():
    s = pd.read_csv(os.path.join(SYN, "step16_selection_results.csv"))
    c = pd.read_csv(os.path.join(CAL, "step14_naive_vs_tests_summary.csv"))
    fa = "False-alarm rate per irrelevant feature (%)"
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for rule, lab, colr in [("Naive (validation error)", "Naive validation (synthetic)", "tab:red"),
                            ("Partial F", "Partial F test (synthetic)", "tab:blue")]:
        t = s[s.Rule == rule].sort_values("n (selection data)")
        ax.plot(t["n (selection data)"], t[fa], color=colr, marker="o", label=lab)
    for rule, lab, colr in [("Naive (validation)", "Naive validation (California)", "tab:red"),
                            ("Partial F", "Partial F test (California)", "tab:blue"),
                            ("HC3", "HC3 test (California)", "tab:orange")]:
        t = c[c.rule == rule].sort_values("n_sel")
        ax.plot(t.n_sel, 100 * t.false_alarm_added, color=colr, marker="s", ls="--", label=lab)
    ax.axhline(5, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_ylim(0, 50)
    ax.set_xlabel("Sample size used for selection")
    ax.set_ylabel("Useless features kept (%)")
    ax.grid(alpha=0.3); ax.legend(loc="center right", fontsize=6.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_naive.pdf"))
    plt.close(fig)


def fig_redundancy():
    r = pd.read_csv(os.path.join(CAL, "step14_redundancy_subsamples.csv"))
    rates = (r.drop(columns=["rep", "corr_AveRooms_copy"]).set_index("n") <= 0.05).groupby("n").mean() * 100
    m = pd.read_csv(os.path.join(CAL, "step14_semisynthetic_rates.csv"))
    marg = m[(m.feature == "AveRooms_copy") & (m.method == "Marginal correlation")].sort_values("n")
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    ax.plot(rates.index, rates.AveRooms_F_without_copy, "o-", color="tab:blue", label="AveRooms, no copy in model")
    ax.plot(rates.index, rates.AveRooms_F_with_copy, "s-", color="tab:red", label="AveRooms, copy in model")
    ax.plot(rates.index, rates.Joint_F_AveRooms_and_copy, "^-", color="tab:green", label="Joint test: AveRooms + copy")
    ax.plot(marg.n, 100 * marg.rate, "x--", color="black", label="Copy kept by marginal screen")
    ax.set_xscale("log"); ax.set_ylim(0, 103)
    ax.set_xlabel("Subsample size n"); ax.set_ylabel("Selected (% of subsamples)")
    ax.grid(alpha=0.3); ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_redundancy.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_calibration(); fig_naive(); fig_redundancy()
    print("Saved figures/fig_calibration.pdf, fig_naive.pdf, fig_redundancy.pdf")
