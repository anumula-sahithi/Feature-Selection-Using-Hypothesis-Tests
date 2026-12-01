
# ADDED (Claude, 2026-10-30): Step 16, naive performance-based feature
# selection vs hypothesis-test-based selection.
# No existing script or output is modified.
#
# The proposal's motivating problem: "naively training a model with and
# without a feature on the full training data and comparing performance
# may give results that don't hold true after deployment". This step
# measures that directly.
#
# Data: 12 independent N(0,1) features, noise N(0,1),
#   beta = [0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0, 0, 0, 0, 0]
#   (4 relevant features, 8 truly irrelevant ones).
# Selection data of size n in {100, 300, 1000}; a FRESH, independent
# deployment set of 5000 observations from the same model is used only
# for the final evaluation (never for selection).
#
# Selection rules (each returns a keep / drop decision for every feature):
#   Naive (training error):   fit with and without feature j on all
#                             selection data; keep j if training RSS is
#                             lower with it. (The literal baseline in the
#                             proposal; adding a column can never increase
#                             training RSS.)
#   Naive (validation error): split selection data 70/30; fit with and
#                             without j on the 70%; keep j if validation
#                             MSE is lower with it.
#   Partial F, alpha = 0.05   (exact under this Gaussian model)
#   GLRT, alpha = 0.05        (asymptotic chi2)
#   Partial F + Bonferroni    (FWER control)
#   Partial F + BH            (FDR control)
# The tests use all selection data, i.e. the same data the naive
# validation rule has (train + validation), so the comparison is fair.
#
# Deployment: for every rule, refit OLS on the selected features using
# all selection data, then compute MSE on the deployment set. References:
# the full model (all 12 features) and the oracle (the 4 true features).
#
# "Does the naive decision hold after deployment?": for every truly
# irrelevant feature that the naive validation rule KEPT, refit with and
# without it on the 70% training part and compare MSE on the deployment
# set. The fraction where including it made deployment MSE worse is
# reported.
#
# Usage:  python step_16_naive_vs_tests.py check
#         python step_16_naive_vs_tests.py smoke
#         python step_16_naive_vs_tests.py

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2, f
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05
BETA = np.array([0.5, 0.3, 0.2, 0.1] + [0.0] * 8)
RELEVANT = BETA != 0
SELECTION_SIZES = (100, 300, 1000)
N_DEPLOY = 5000
TRAIN_FRACTION = 0.7

RULES = ["Naive (training error)", "Naive (validation error)",
         "Partial F", "GLRT", "Partial F + Bonferroni", "Partial F + BH"]


def generate(n, rng):
    X = rng.normal(size=(n, len(BETA)))
    return X, X @ BETA + rng.normal(size=n)


def with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def ols(D, y):
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    return coef, resid @ resid


def drop_one_rss(D, y):
    """RSS of the full model and of the model without each feature."""
    _, rss1 = ols(D, y)
    rss0 = np.array([ols(np.delete(D, j + 1, axis=1), y)[1]
                     for j in range(D.shape[1] - 1)])
    return rss1, rss0


def naive_validation(X_tr, y_tr, X_va, y_va):
    """Keep j if the validation MSE with j is lower than without it."""
    D_tr, D_va = with_intercept(X_tr), with_intercept(X_va)
    coef_full, _ = ols(D_tr, y_tr)
    mse_full = np.mean((y_va - D_va @ coef_full) ** 2)
    keep = np.empty(X_tr.shape[1], dtype=bool)
    for j in range(X_tr.shape[1]):
        coef_j, _ = ols(np.delete(D_tr, j + 1, axis=1), y_tr)
        mse_without = np.mean(
            (y_va - np.delete(D_va, j + 1, axis=1) @ coef_j) ** 2)
        keep[j] = mse_full < mse_without
    return keep


def select_all(X, y, rng):
    """Selection decision of every rule on one selection dataset."""
    n, p = X.shape
    k = p + 1
    D = with_intercept(X)
    rss1, rss0 = drop_one_rss(D, y)
    F = (rss0 - rss1) / (rss1 / (n - k))
    p_F = f.sf(F, 1, n - k)
    p_glrt = chi2.sf(n * np.log(rss0 / rss1), 1)

    order = rng.permutation(n)
    n_tr = int(TRAIN_FRACTION * n)
    tr, va = order[:n_tr], order[n_tr:]

    decisions = {
        "Naive (training error)": rss1 < rss0,
        "Naive (validation error)": naive_validation(X[tr], y[tr],
                                                     X[va], y[va]),
        "Partial F": p_F <= ALPHA,
        "GLRT": p_glrt <= ALPHA,
        "Partial F + Bonferroni": multipletests(
            p_F, alpha=ALPHA, method="bonferroni")[0],
        "Partial F + BH": multipletests(p_F, alpha=ALPHA,
                                        method="fdr_bh")[0],
    }
    return decisions, (tr, va)


def deployment_mse(X, y, keep, X_dep, y_dep):
    """Refit on the selected features (all selection data), MSE on deployment."""
    coef, _ = ols(with_intercept(X[:, keep]), y)
    return np.mean((y_dep - with_intercept(X_dep[:, keep]) @ coef) ** 2)


def naive_holds_up(X, y, tr, keep_naive, X_dep, y_dep):
    """
    For each truly irrelevant feature the naive validation rule kept:
    does including it lower deployment MSE (fits on the 70% part)?
    Returns a list of booleans: True = the naive decision held up.
    """
    D_tr = with_intercept(X[tr])
    D_dep = with_intercept(X_dep)
    coef_full, _ = ols(D_tr, y[tr])
    mse_full = np.mean((y_dep - D_dep @ coef_full) ** 2)
    held = []
    for j in np.flatnonzero(keep_naive & ~RELEVANT):
        coef_j, _ = ols(np.delete(D_tr, j + 1, axis=1), y[tr])
        mse_without = np.mean(
            (y_dep - np.delete(D_dep, j + 1, axis=1) @ coef_j) ** 2)
        held.append(mse_full < mse_without)
    return held


def mc_interval(rate, count):
    half = 1.96 * np.sqrt(rate * (1 - rate) / count)
    return 100 * max(rate - half, 0), 100 * min(rate + half, 1)


def run_experiment(repetitions=1000, sizes=SELECTION_SIZES, seed=16):
    rng = np.random.default_rng(seed)
    rows, holdup_rows = [], []

    for n in sizes:
        stats = {rule: {"fa": [], "fwer": [], "power": [], "size": [],
                        "mse": []} for rule in RULES + ["Full model",
                                                        "Oracle"]}
        held_all = []
        for _ in range(repetitions):
            X, y = generate(n, rng)
            X_dep, y_dep = generate(N_DEPLOY, rng)
            decisions, (tr, _) = select_all(X, y, rng)
            decisions["Full model"] = np.ones(len(BETA), dtype=bool)
            decisions["Oracle"] = RELEVANT.copy()

            for rule, keep in decisions.items():
                s = stats[rule]
                s["fa"].append(np.mean(keep[~RELEVANT]))
                s["fwer"].append(np.any(keep[~RELEVANT]))
                s["power"].append(np.mean(keep[RELEVANT]))
                s["size"].append(keep.sum())
                s["mse"].append(deployment_mse(X, y, keep, X_dep, y_dep))
            held_all += naive_holds_up(X, y, tr,
                                       decisions["Naive (validation error)"],
                                       X_dep, y_dep)

        oracle_mse = np.mean(stats["Oracle"]["mse"])
        for rule, s in stats.items():
            fa = np.mean(s["fa"])
            fwer = np.mean(s["fwer"])
            n_null_decisions = repetitions * (~RELEVANT).sum()
            rows.append({
                "n (selection data)": n, "Rule": rule,
                "False-alarm rate per irrelevant feature (%)": 100 * fa,
                "FA 95% CI low (%)": mc_interval(fa, n_null_decisions)[0],
                "FA 95% CI high (%)": mc_interval(fa, n_null_decisions)[1],
                "FWER (%)": 100 * fwer,
                "FWER 95% CI low (%)": mc_interval(fwer, repetitions)[0],
                "FWER 95% CI high (%)": mc_interval(fwer, repetitions)[1],
                "Power (mean % of relevant kept)": 100 * np.mean(s["power"]),
                "Mean features kept": np.mean(s["size"]),
                "Mean deployment MSE": np.mean(s["mse"]),
                "Excess MSE over oracle (%)":
                    100 * (np.mean(s["mse"]) / oracle_mse - 1),
            })
        held = np.array(held_all)
        holdup_rows.append({
            "n (selection data)": n,
            "Irrelevant features kept by naive validation rule": len(held),
            "Decision held up on deployment data (%)":
                100 * held.mean() if len(held) else np.nan,
            "Decision did NOT hold up (%)":
                100 * (1 - held.mean()) if len(held) else np.nan,
        })
        print(f"Completed: n={n}", flush=True)

    results = pd.DataFrame(rows)
    holdup = pd.DataFrame(holdup_rows)
    results.to_csv("step16_selection_results.csv", index=False)
    holdup.to_csv("step16_naive_holdup.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nSelection results:")
    print(results[["n (selection data)", "Rule",
                   "False-alarm rate per irrelevant feature (%)", "FWER (%)",
                   "Power (mean % of relevant kept)", "Mean features kept",
                   "Mean deployment MSE", "Excess MSE over oracle (%)"]]
          .round(3).to_string(index=False))
    print("\nDo the naive rule's 'keep' decisions for irrelevant features "
          "hold up on deployment data?")
    print(holdup.round(2).to_string(index=False))
    plot(results)


def plot(results):
    colors = dict(zip(RULES, ["#eb6834", "#e87ba4", "#2a78d6", "#1baf7a",
                              "#eda100", "#008300"]))
    metrics = ["False-alarm rate per irrelevant feature (%)",
               "Power (mean % of relevant kept)",
               "Excess MSE over oracle (%)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, metric in zip(axes, metrics):
        for rule in RULES:
            d = results[results["Rule"] == rule].sort_values(
                "n (selection data)")
            ax.plot(d["n (selection data)"], d[metric], marker="o",
                    linewidth=2, color=colors[rule], label=rule)
        if metric.startswith("False"):
            ax.axhline(5, color="#9a9a94", linestyle="--", linewidth=1,
                       label="Nominal 5%")
        ax.set_xscale("log")
        ax.set_xlabel("Selection sample size n")
        ax.set_title(metric, fontsize=10)
        ax.grid(alpha=0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Naive performance-based selection vs hypothesis tests")
    fig.tight_layout()
    fig.savefig("step16_naive_vs_tests.png", dpi=200)
    plt.close(fig)


def check():
    rng = np.random.default_rng(160)
    ok = True

    def report(name, passed, detail=""):
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
        return passed

    n = 200
    X, y = generate(n, rng)
    D = with_intercept(X)
    decisions, (tr, va) = select_all(X, y, np.random.default_rng(3))

    # Tests vs Statsmodels
    full = sm.OLS(y, D).fit()
    p_ref = np.array([full.compare_f_test(sm.OLS(
        y, np.delete(D, j + 1, axis=1)).fit())[1] for j in range(12)])
    ok &= report("Partial F decisions vs Statsmodels",
                 np.array_equal(decisions["Partial F"], p_ref <= ALPHA))
    ok &= report("Bonferroni / BH decisions vs statsmodels multipletests",
                 np.array_equal(decisions["Partial F + Bonferroni"],
                                multipletests(p_ref, ALPHA, "bonferroni")[0])
                 and np.array_equal(decisions["Partial F + BH"],
                                    multipletests(p_ref, ALPHA,
                                                  "fdr_bh")[0]))
    ok &= report("Naive training-error rule keeps every feature "
                 "(training RSS never increases)",
                 decisions["Naive (training error)"].all())

    # Naive validation rule vs explicit Statsmodels fits on the same split
    Dtr, Dva = D[tr], D[va]
    m_full = sm.OLS(y[tr], Dtr).fit()
    mse_full = np.mean((y[va] - m_full.predict(Dva)) ** 2)
    ref = []
    for j in range(12):
        m_j = sm.OLS(y[tr], np.delete(Dtr, j + 1, axis=1)).fit()
        ref.append(mse_full < np.mean(
            (y[va] - m_j.predict(np.delete(Dva, j + 1, axis=1))) ** 2))
    ok &= report("Naive validation decisions vs Statsmodels refits",
                 np.array_equal(decisions["Naive (validation error)"],
                                np.array(ref)))

    # Deployment MSE vs Statsmodels
    X_dep, y_dep = generate(1000, rng)
    keep = decisions["Partial F"]
    mine = deployment_mse(X, y, keep, X_dep, y_dep)
    m = sm.OLS(y, with_intercept(X[:, keep])).fit()
    ref_mse = np.mean((y_dep - m.predict(with_intercept(X_dep[:, keep])))
                      ** 2)
    ok &= report("Deployment MSE vs Statsmodels", np.isclose(mine, ref_mse))

    # Train / validation split is a partition of the selection data
    ok &= report("Train/validation split is disjoint and complete",
                 len(np.intersect1d(tr, va)) == 0
                 and len(tr) + len(va) == n)

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(repetitions=20, sizes=(100,))
    else:
        run_experiment()
