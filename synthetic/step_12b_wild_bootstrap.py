
# ADDED (Claude, 2026-10-30): Step 12b, a separate extension of Step 12.
# step_12_freeman_lane.py and its outputs are not modified.
#
# Question: Step 12 found that permutation HC3 (raw shuffle, Freedman-Lane)
# is liberal at n = 50 when the tested feature X3 drives the noise variance.
# Proposed explanation: shuffling moves residuals to other observations and
# destroys the link between X3 and the error variance. A restricted wild
# bootstrap keeps every residual at its own observation and only flips its
# sign, so it may preserve the heteroscedastic structure.
#
# Restricted (null-imposed) Rademacher wild bootstrap:
#   fit the restricted model (without X3):  Yhat_0, e_0
#   v*_i = a_i * e_0,i * w_i,   w_i iid +-1 with probability 1/2 each
#   Y*_i = Yhat_0,i + v*_i
#   refit the full model to Y*, compute the HC3 statistic T* for X3
#   p = (1 + #{T*_b >= T_obs}) / (B + 1)
# T is a squared t-statistic, so T* >= T_obs is the same as |t*| >= |t_obs|.
#
# Two residual scalings are compared:
#   "raw":               a_i = 1
#   "leverage-adjusted": a_i = 1 / sqrt(1 - h_Z,i), h_Z = restricted leverage.
#     Under homoscedastic errors Var(e_0,i) = sigma^2 (1 - h_Z,i), so this
#     rescaling undoes the shrinkage of residuals at high-leverage points.
#
# This is a bootstrap procedure, not an exact permutation or sign-flip test.
# Its validity is not assumed; this script measures its calibration.
#
# Reproducibility: the main RNG (seed 123) is consumed exactly as in Step 12,
# so every replication reproduces the same dataset. The six Step 12 p-values
# are recomputed and checked against step12_null_pvalues.csv. Bootstrap
# signs come from a separate RNG (seed 456) so they do not disturb the
# data stream.

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from step_12_freeman_lane import (
    generate_data, fwl_statistics, permutation_tests,
    METHODS, BETA, TESTED_FEATURE, SCENARIOS,
)

WILD_METHODS = ["Wild-bootstrap HC3 (raw)",
                "Wild-bootstrap HC3 (leverage-adjusted)"]


def wild_bootstrap_hc3(X, y, feature_idx, B, rng):
    """
    Restricted Rademacher wild-bootstrap p-values for H0: beta_j = 0,
    HC3 statistic, for both residual scalings. Both variants use the same
    sign matrix.
    """
    n = len(y)
    xj = X[:, feature_idx]
    Z = np.column_stack([np.ones(n), np.delete(X, feature_idx, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)

    def residualize(A):
        return A - (A @ Q) @ Q.T

    e0 = residualize(y)
    rx = residualize(xj)
    _, T_obs = fwl_statistics(e0, rx, hZ)

    signs = rng.choice([-1.0, 1.0], size=(B, n))

    pvalues = {}
    for method, scale in zip(WILD_METHODS, [1.0, 1 / np.sqrt(1 - hZ)]):
        v = signs * (e0 * scale)
        # Y* = Yhat_0 + v; residualizing on Z removes Yhat_0 (it lies in
        # the column space of Z), so only residualize(v) is needed.
        _, T_star = fwl_statistics(residualize(v), rx, hZ)
        pvalues[method] = (1 + np.sum(T_star >= T_obs)) / (B + 1)

    return pvalues


def run_validation(
    repetitions=1000,
    B=999,
    sample_sizes=(50, 200),
    alpha=0.05,
    seed=123,
    bootstrap_seed=456,
    check_against_step12=True
):
    rng = np.random.default_rng(seed)
    rng_boot = np.random.default_rng(bootstrap_seed)
    all_methods = METHODS + WILD_METHODS

    results = []
    pvalue_records = []

    for scenario in SCENARIOS:
        for n in sample_sizes:

            pvalues = {method: [] for method in all_methods}

            for rep in range(repetitions):

                # Same calls, in the same order, as Step 12
                X, y = generate_data(
                    n=n,
                    beta=BETA,
                    rho=scenario["rho"],
                    heteroscedastic=scenario["hetero"],
                    rng=rng,
                    variance_feature=TESTED_FEATURE
                )
                step12 = permutation_tests(X, y, TESTED_FEATURE, B, rng)
                wild = wild_bootstrap_hc3(X, y, TESTED_FEATURE, B, rng_boot)

                for method, pval in {**step12, **wild}.items():
                    pvalues[method].append(pval)

            for method in all_methods:
                values = np.array(pvalues[method])
                rate = np.mean(values <= alpha)
                # Monte Carlo 95% interval (normal approximation)
                half_width = 1.96 * np.sqrt(rate * (1 - rate) / repetitions)

                results.append({
                    "Scenario": scenario["Name"],
                    "rho": scenario["rho"],
                    "Heteroscedastic": scenario["hetero"],
                    "n": n,
                    "Method": method,
                    "Type-I error (%)": 100 * rate,
                    "MC 95% CI low (%)": 100 * max(rate - half_width, 0),
                    "MC 95% CI high (%)": 100 * (rate + half_width),
                })

                for rep, pval in enumerate(values):
                    pvalue_records.append({
                        "Scenario": scenario["Name"],
                        "n": n,
                        "rep": rep,
                        "Method": method,
                        "p_value": pval
                    })

            print(f"Completed: {scenario['Name']}, n={n}", flush=True)

    result_df = pd.DataFrame(results)
    pvalue_df = pd.DataFrame(pvalue_records)

    result_df.to_csv("step12b_calibration.csv", index=False)
    pvalue_df.to_csv("step12b_null_pvalues.csv", index=False)

    wide = result_df.pivot_table(
        index=["Scenario", "n"], columns="Method",
        values="Type-I error (%)"
    )[["Asymptotic HC3", "Raw-shuffle HC3", "Freedman-Lane HC3"]
      + WILD_METHODS]
    print("\nType-I error (%) at alpha = 5%, testing X3 (beta_3 = 0):")
    print(wide.round(1).to_string())

    if check_against_step12:
        compare_with_step12(pvalue_df)

    plot_hc3_ecdfs(pvalue_df)

    return result_df, pvalue_df


def compare_with_step12(pvalue_df):
    """The six Step 12 methods must reproduce step12_null_pvalues.csv."""
    old = pd.read_csv("step12_null_pvalues.csv")
    old["rep"] = old.groupby(["Scenario", "n", "Method"]).cumcount()
    merged = old.merge(pvalue_df, on=["Scenario", "n", "Method", "rep"],
                       suffixes=("_step12", "_step12b"))
    max_diff = np.max(np.abs(merged["p_value_step12"]
                             - merged["p_value_step12b"]))
    ok = len(merged) == len(old) and max_diff < 1e-12
    print(f"\n[{'PASS' if ok else 'FAIL'}] Step 12 p-values reproduced: "
          f"{len(merged)}/{len(old)} matched, max |diff| = {max_diff:.2e}")


def plot_hc3_ecdfs(pvalue_df):
    colors = {
        "Asymptotic HC3": "#2a78d6",
        "Freedman-Lane HC3": "#1baf7a",
        "Wild-bootstrap HC3 (raw)": "#e87ba4",
        "Wild-bootstrap HC3 (leverage-adjusted)": "#008300",
    }

    for (scenario, n), subset in pvalue_df.groupby(["Scenario", "n"]):

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

        # Left: full range. Right: zoom on the rejection region.
        for ax, limit in zip(axes, [1.0, 0.15]):
            ax.plot([0, limit], [0, limit], color="#9a9a94", linestyle="--",
                    linewidth=1, label="Uniform (calibrated)")

            for method, color in colors.items():
                values = np.sort(
                    subset[subset["Method"] == method]["p_value"]
                )
                ecdf = np.arange(1, len(values) + 1) / len(values)
                ax.step(values, ecdf, where="post", color=color,
                        linewidth=2, label=method)

            ax.axvline(0.05, color="#c3c2b7", linewidth=1)
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_xlabel("p-value")
            ax.grid(alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        axes[0].set_title("HC3 statistic, full range")
        axes[1].set_title("Zoom: p-values below 0.15")
        axes[0].set_ylabel("Empirical CDF of null p-values")
        axes[0].legend(loc="lower right", frameon=False, fontsize=8)
        fig.suptitle(f"{scenario}, n={n}  (testing X3, beta_3 = 0)")
        fig.tight_layout()
        fig.savefig(f"step12b_ecdf_{scenario}_n{n}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":

    # "python step_12b_wild_bootstrap.py smoke" runs a quick check;
    # no argument runs the full experiment with Step 12's settings.
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run_validation(repetitions=30, B=199, sample_sizes=(50,),
                       check_against_step12=False)
    else:
        run_validation(repetitions=1000, B=999, sample_sizes=(50, 200))
