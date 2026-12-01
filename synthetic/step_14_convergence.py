
# ADDED (Claude, 2026-10-30): Step 14, convergence with sample size.
# No existing script or output is modified.
#
# The proposal asks to "show convergence of these bounds with increasing
# sample size". Two different kinds of convergence are measured:
#
#   1. Calibration convergence: does the empirical type-I error of each
#      test approach the nominal 5% as n grows?
#   2. Statistic convergence: does the null distribution of each statistic
#      approach its asymptotic reference chi2(1)? Measured by the
#      Kolmogorov-Smirnov distance sup_t |F_n(t) - F_chi2(t)| and by the
#      empirical 95th percentile compared with chi2(1)'s 3.841.
#
# Scenario A, homoscedastic (Step 5 design):
#   8 independent N(0,1) features, beta = [3, 2, -1, 0.5, 0, 0, 0, 0],
#   noise N(0, 1). Tested: the null features X5-X8.
#   Methods: GLRT, MLE Wald, Score (chi2), partial F (exact F reference),
#   HC3 (chi2), permutation GLRT (raw X_j shuffle, as in Step 11).
# Scenario B, heteroscedastic (Step 12 design):
#   beta = [3, 2, 0, 0.5, 0, 0, 0, 0], noise SD 0.3 + X3^2, tested X3.
#   Methods: GLRT, Wald, Score, F, HC3 and wild-bootstrap HC3
#   (leverage-adjusted, as in Step 12b).
#
# Sample sizes n = 50, 100, 200, 500, 1000, 2000, 5000.
# Asymptotic tests: 5000 repetitions (cheap; lowers Monte Carlo noise).
# Permutation / wild bootstrap: 1000 repetitions, B = 999, only n <= 1000
# (their cost grows with n * B).
#
# All single-coefficient statistics are functions of x = RSS0 / RSS1:
#   GLRT = n log x,  Wald = n (x - 1),  Score = n (1 - 1/x),
#   F = (n - k)(x - 1); HC3 is computed separately.
# The implementations reuse the verified Frisch-Waugh-Lovell code from
# Step 12 and the wild bootstrap from Step 12b.
#
# Monte Carlo noise floor: with N p-values, a calibrated test's rejection
# rate has 95% band 5% +- 1.96 sqrt(0.05 * 0.95 / N), and the KS distance
# of a correct reference is below about 1.36 / sqrt(N) 95% of the time.
# In Scenario A the four null features share each dataset, so their
# p-values are not fully independent; the bands are then approximate.
#
# Usage:  python step_14_convergence.py check   (verification)
#         python step_14_convergence.py smoke   (quick run)
#         python step_14_convergence.py         (full experiment)

import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2, f, kstest

from step_12_freeman_lane import fwl_statistics
from step_12b_wild_bootstrap import wild_bootstrap_hc3

ALPHA = 0.05
SAMPLE_SIZES = (50, 100, 200, 500, 1000, 2000, 5000)
RESAMPLING_MAX_N = 1000
CHI2_95 = chi2.ppf(0.95, 1)

SCENARIOS = {
    "A: homoscedastic": {
        "beta": np.array([3, 2, -1, 0.5, 0, 0, 0, 0]),
        "tested": [4, 5, 6, 7],
        "hetero": False,
        "resampling": "Permutation GLRT",
    },
    "B: heteroscedastic (SD = 0.3 + X3^2)": {
        "beta": np.array([3, 2, 0, 0.5, 0, 0, 0, 0]),
        "tested": [2],
        "hetero": True,
        "resampling": "Wild-bootstrap HC3",
    },
}

STATISTICS = ["GLRT", "Wald", "Score", "F", "HC3"]


def generate(spec, n, rng):
    beta = spec["beta"]
    X = rng.normal(size=(n, len(beta)))
    sigma = 0.3 + X[:, 2] ** 2 if spec["hetero"] else 1.0
    y = X @ beta + sigma * rng.normal(size=n)
    return X, y


def single_coefficient_statistics(X, y, j):
    """GLRT, Wald, Score, F and HC3 for H0: beta_j = 0, plus reusable pieces."""
    n, p = X.shape
    k = p + 1
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)

    def residualize(A):
        return A - (A @ Q) @ Q.T

    ry = residualize(y)
    rx = residualize(X[:, j])
    G, T_hc3 = fwl_statistics(ry, rx, hZ)
    x = np.exp(G / n)                         # RSS0 / RSS1
    stats = {
        "GLRT": G,
        "Wald": n * (x - 1),
        "Score": n * (1 - 1 / x),
        "F": (n - k) * (x - 1),
        "HC3": T_hc3,
    }
    return stats, (ry, rx, hZ, residualize)


def asymptotic_pvalues(stats, n, k):
    p = {name: chi2.sf(stats[name], 1) for name in ["GLRT", "Wald", "Score",
                                                     "HC3"]}
    p["F"] = f.sf(stats["F"], 1, n - k)
    return p


def permutation_glrt_pvalue(G_obs, pieces, xj, perm):
    ry, rx, hZ, residualize = pieces
    G_perm, _ = fwl_statistics(ry, residualize(xj[perm]), hZ)
    return (1 + np.sum(G_perm >= G_obs)) / (len(perm) + 1)


def simulate(scenario, spec, n, repetitions, B, rng, with_resampling):
    """Null statistics and p-values for every repetition and tested feature."""
    k = len(spec["beta"]) + 1
    records = []
    for rep in range(repetitions):
        X, y = generate(spec, n, rng)
        perm = (np.argsort(rng.random((B, n)), axis=1)
                if with_resampling and not spec["hetero"] else None)
        for j in spec["tested"]:
            stats, pieces = single_coefficient_statistics(X, y, j)
            pvalues = asymptotic_pvalues(stats, n, k)
            if with_resampling:
                if spec["hetero"]:
                    pvalues["Wild-bootstrap HC3"] = wild_bootstrap_hc3(
                        X, y, j, B, rng
                    )["Wild-bootstrap HC3 (leverage-adjusted)"]
                else:
                    pvalues["Permutation GLRT"] = permutation_glrt_pvalue(
                        stats["GLRT"], pieces, X[:, j], perm)
            records.append({"rep": rep, "feature": f"X{j + 1}",
                            **{f"stat_{s}": stats[s] for s in STATISTICS},
                            **{f"p_{m}": v for m, v in pvalues.items()}})
    return pd.DataFrame(records)


def summarize(df, scenario, n, methods, repetitions_label):
    rows = []
    N = len(df)
    band = 1.96 * np.sqrt(ALPHA * (1 - ALPHA) / N)
    for method in methods:
        rate = np.mean(df[f"p_{method}"] <= ALPHA)
        half = 1.96 * np.sqrt(rate * (1 - rate) / N)
        rows.append({
            "Scenario": scenario, "n": n, "Method": method,
            "Repetitions": repetitions_label, "p-values": N,
            "Type-I error (%)": 100 * rate,
            "MC 95% CI low (%)": 100 * max(rate - half, 0),
            "MC 95% CI high (%)": 100 * (rate + half),
            "Deviation from 5% (points)": 100 * (rate - ALPHA),
            "Calibrated-test 95% band (+- points)": 100 * band,
            # Whole-distribution calibration, comparable across asymptotic
            # and resampling methods. Resampling p-values are discrete in
            # steps of 1/(B+1), which adds at most 1/(B+1) to this distance.
            "KS distance of p-values to Uniform(0,1)":
                kstest(df[f"p_{method}"], "uniform").statistic,
            "KS noise floor (95%)": 1.36 / np.sqrt(N),
        })
    return rows


def statistic_convergence(df, scenario, n):
    """KS distance to the reference distribution and the 95th percentile."""
    k = 9
    N = len(df)
    rows = []
    for name in STATISTICS:
        values = df[f"stat_{name}"].to_numpy()
        rows.append({
            "Scenario": scenario, "n": n, "Statistic": name,
            "Reference": "chi2(1)",
            "KS distance": kstest(values, chi2(1).cdf).statistic,
            "Empirical 95th percentile": np.quantile(values, 0.95),
            "Reference 95th percentile": CHI2_95,
            "KS noise floor (95%)": 1.36 / np.sqrt(N),
        })
        if name == "F":
            # F's exact finite-sample reference, for comparison
            rows.append({
                "Scenario": scenario, "n": n, "Statistic": "F",
                "Reference": f"F(1, n-{k}) (exact)",
                "KS distance": kstest(values, f(1, n - k).cdf).statistic,
                "Empirical 95th percentile": np.quantile(values, 0.95),
                "Reference 95th percentile": f.ppf(0.95, 1, n - k),
                "KS noise floor (95%)": 1.36 / np.sqrt(N),
            })
    return rows


def run_experiment(sample_sizes=SAMPLE_SIZES, reps_asymptotic=5000,
                   reps_resampling=1000, B=999, seed=14):
    rng = np.random.default_rng(seed)
    calibration, convergence = [], []

    for scenario, spec in SCENARIOS.items():
        for n in sample_sizes:
            start = time.time()
            asym = simulate(scenario, spec, n, reps_asymptotic, B, rng,
                            with_resampling=False)
            calibration += summarize(asym, scenario, n, STATISTICS,
                                     reps_asymptotic)
            convergence += statistic_convergence(asym, scenario, n)

            if n <= RESAMPLING_MAX_N:
                res = simulate(scenario, spec, n, reps_resampling, B, rng,
                               with_resampling=True)
                # Resampling method plus the asymptotic methods on the same
                # datasets, so they can be compared directly.
                calibration += summarize(
                    res, scenario, n,
                    [spec["resampling"], "GLRT", "HC3"],
                    f"{reps_resampling} (paired with resampling)")
            print(f"Completed: {scenario}, n={n} "
                  f"({time.time() - start:.0f} s)", flush=True)

    calibration = pd.DataFrame(calibration)
    convergence = pd.DataFrame(convergence)
    calibration.to_csv("step14_calibration.csv", index=False)
    convergence.to_csv("step14_statistic_convergence.csv", index=False)

    main = calibration[calibration["Repetitions"] == reps_asymptotic]
    print(f"\nType-I error (%), asymptotic tests, {reps_asymptotic} reps:")
    print(main.pivot_table(index=["Scenario", "n"], columns="Method",
                           values="Type-I error (%)")[STATISTICS]
          .round(2).to_string())
    paired = calibration[calibration["Repetitions"] != reps_asymptotic]
    print(f"\nType-I error (%), {reps_resampling} reps, same datasets:")
    print(paired.pivot_table(index=["Scenario", "n"], columns="Method",
                             values="Type-I error (%)").round(2).to_string())
    print("\nKS distance to chi2(1):")
    print(convergence[convergence["Reference"] == "chi2(1)"].pivot_table(
        index=["Scenario", "n"], columns="Statistic",
        values="KS distance")[STATISTICS].round(4).to_string())

    plot_calibration(calibration, reps_asymptotic)
    plot_statistic_convergence(convergence)


def plot_calibration(calibration, reps_asymptotic):
    colors = {"GLRT": "#2a78d6", "Wald": "#eb6834", "Score": "#1baf7a",
              "F": "#eda100", "HC3": "#e87ba4", "Permutation GLRT": "#008300",
              "Wild-bootstrap HC3": "#008300"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, scenario in zip(axes, SCENARIOS):
        resampling = SCENARIOS[scenario]["resampling"]
        sub = calibration[calibration["Scenario"] == scenario]
        main = sub[sub["Repetitions"] == reps_asymptotic]
        band = main.groupby("n")["Calibrated-test 95% band (+- points)"].first()
        ax.fill_between(band.index, 5 - band, 5 + band, color="#9a9a94",
                        alpha=0.2, linewidth=0,
                        label=f"MC band, calibrated test ({reps_asymptotic} reps)")
        ax.axhline(5, color="#9a9a94", linestyle="--", linewidth=1)
        for method in STATISTICS:
            d = main[main["Method"] == method].sort_values("n")
            ax.plot(d["n"], d["Type-I error (%)"], marker="o", markersize=6,
                    linewidth=2, color=colors[method], label=method)
        d = sub[sub["Method"] == resampling].sort_values("n")
        ax.errorbar(d["n"], d["Type-I error (%)"],
                    yerr=[d["Type-I error (%)"] - d["MC 95% CI low (%)"],
                          d["MC 95% CI high (%)"] - d["Type-I error (%)"]],
                    marker="s", markersize=6, linewidth=2, capsize=3,
                    color=colors[resampling], label=f"{resampling} (1000 reps)")
        ax.set_xscale("log")
        ax.set_xlabel("Sample size n")
        ax.set_ylabel("Type-I error (%)")
        ax.set_title(scenario)
        ax.grid(alpha=0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Calibration convergence: type-I error vs n (nominal 5%)")
    fig.tight_layout()
    fig.savefig("step14_calibration.png", dpi=200)
    plt.close(fig)


def plot_statistic_convergence(convergence):
    colors = {"GLRT": "#2a78d6", "Wald": "#eb6834", "Score": "#1baf7a",
              "F": "#eda100", "HC3": "#e87ba4"}
    conv = convergence[convergence["Reference"] == "chi2(1)"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for col, scenario in enumerate(SCENARIOS):
        sub = conv[conv["Scenario"] == scenario]
        floor = sub.groupby("n")["KS noise floor (95%)"].first()

        ax = axes[0][col]
        ax.fill_between(floor.index, 0, floor.values, color="#9a9a94",
                        alpha=0.2, linewidth=0, label="MC noise floor (95%)")
        for name in STATISTICS:
            d = sub[sub["Statistic"] == name].sort_values("n")
            ax.plot(d["n"], d["KS distance"], marker="o", linewidth=2,
                    color=colors[name], label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("KS distance to chi2(1)")
        ax.set_title(scenario)

        ax = axes[1][col]
        ax.axhline(CHI2_95, color="#9a9a94", linestyle="--", linewidth=1,
                   label="chi2(1) 95th percentile = 3.841")
        for name in STATISTICS:
            d = sub[sub["Statistic"] == name].sort_values("n")
            ax.plot(d["n"], d["Empirical 95th percentile"], marker="o",
                    linewidth=2, color=colors[name], label=name)
        ax.set_xscale("log")
        ax.set_ylabel("Empirical 95th percentile of null statistic")
        ax.set_xlabel("Sample size n")

        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Statistic convergence: null distribution vs chi2(1)")
    fig.tight_layout()
    fig.savefig("step14_statistic_convergence.png", dpi=200)
    plt.close(fig)


def check():
    """Verify every statistic against Statsmodels, in both scenarios."""
    rng = np.random.default_rng(3)
    ok = True
    for scenario, spec in SCENARIOS.items():
        for n in (60, 400):
            X, y = generate(spec, n, rng)
            D = sm.add_constant(X)
            for j in spec["tested"]:
                stats, _ = single_coefficient_statistics(X, y, j)
                full = sm.OLS(y, D).fit()
                restricted = sm.OLS(y, np.delete(D, j + 1, axis=1)).fit()
                rss0, rss1 = restricted.ssr, full.ssr
                ref = {
                    "GLRT": n * np.log(rss0 / rss1),
                    "Wald": n * (rss0 - rss1) / rss1,
                    "Score": n * sm.OLS(restricted.resid, D).fit().rsquared,
                    "F": full.compare_f_test(restricted)[0],
                    "HC3": sm.OLS(y, D).fit(cov_type="HC3").tvalues[j + 1] ** 2,
                }
                err = max(abs(stats[s] - ref[s]) / max(abs(ref[s]), 1e-12)
                          for s in ref)
                good = err < 1e-8 and (stats["Wald"] >= stats["GLRT"]
                                       >= stats["Score"])
                ok &= good
                print(f"[{'PASS' if good else 'FAIL'}] {scenario[:2]} n={n} "
                      f"X{j + 1}: 5 statistics vs Statsmodels, W>=G>=S "
                      f"(max rel err={err:.1e})")

    # Permutation p-value vs explicit refits (replayed permutation indices)
    spec = SCENARIOS["A: homoscedastic"]
    X, y = generate(spec, 40, rng)
    n, j, B = len(y), 5, 30
    perm = np.argsort(np.random.default_rng(1).random((B, n)), axis=1)
    stats, pieces = single_coefficient_statistics(X, y, j)
    fast = permutation_glrt_pvalue(stats["GLRT"], pieces, X[:, j], perm)
    D = sm.add_constant(X)
    rss0 = sm.OLS(y, np.delete(D, j + 1, axis=1)).fit().ssr
    G_ref = []
    for idx in perm:
        Db = D.copy()
        Db[:, j + 1] = X[idx, j]
        G_ref.append(n * np.log(rss0 / sm.OLS(y, Db).fit().ssr))
    ref = (1 + np.sum(np.array(G_ref) >= stats["GLRT"])) / (B + 1)
    good = np.isclose(fast, ref)
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] Permutation GLRT p-value vs "
          f"explicit refits (fast={fast:.4f}, ref={ref:.4f})")

    # KS noise floor: chi2(1) draws compared with chi2(1) stay below it
    # about 95% of the time
    draws = np.random.default_rng(5)
    inside = np.mean([kstest(draws.chisquare(1, 4000), chi2(1).cdf).statistic
                      < 1.36 / np.sqrt(4000) for _ in range(400)])
    good = 0.92 <= inside <= 0.98
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] KS noise floor covers "
          f"{100 * inside:.1f}% of exact chi2(1) samples (target ~95%)")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(sample_sizes=(50, 1000, 5000), reps_asymptotic=100,
                       reps_resampling=20, B=199)
    else:
        run_experiment()
