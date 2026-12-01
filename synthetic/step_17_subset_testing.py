
# ADDED (Claude, 2026-10-30): Step 17, exhaustive subset testing vs
# individual tests. No existing script or output is modified.
#
# The proposal mentions a "naive baseline which has one test per feature
# subset". With p = 8 features there are 2^8 - 1 = 255 non-empty subsets S,
# each with its own null hypothesis
#     H_S: beta_j = 0 for every j in S     (joint F test, |S| numerator df).
# These are DIFFERENT hypotheses from the individual H_j: beta_j = 0, so the
# rules below are compared on what they finally DISCOVER: the set of
# features declared relevant. A "false discovery" is a truly irrelevant
# feature declared relevant; FWER = P(at least one).
#
# Rules (number of tests in brackets):
#   Individual F, uncorrected            [8]    H_j at alpha
#   Individual F, Bonferroni             [8]    H_j at alpha / 8
#   Individual F, Holm                   [8]    step-down Bonferroni
#   Exhaustive, Bonferroni over 255      [255]  feature j discovered if
#                                               H_{j} rejected at alpha/255
#   Exhaustive, largest removable subset [255]  drop the largest S whose
#                                               H_S is NOT rejected at alpha
#                                               (ties: highest p-value);
#                                               keep the rest. A natural
#                                               "test every subset" rule with
#                                               no error control.
#   Exhaustive, closed testing           [255]  discover j iff H_S is
#                                               rejected at alpha for EVERY S
#                                               containing j (Marcus et al.,
#                                               1976). Controls FWER at alpha
#                                               in the strong sense.
#
# Computation: every H_S can be tested from ONE full-model fit,
#     RSS0_S - RSS1 = b_S' [ (X'X)^-1 ]_SS^-1 b_S,
# with (X'X)^-1 = R^-1 R^-T from a single QR. The naive implementation
# (one restricted refit per subset, 255 + 1 fits) is timed for comparison;
# the number of TESTS and the number of model FITS are reported separately.
#
# Design: 8 equicorrelated N(0,1) features (rho = 0 or 0.5), noise N(0,1),
#   beta = [0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0], n in {100, 500}, 1000 reps.
#
# Usage:  python step_17_subset_testing.py check
#         python step_17_subset_testing.py smoke
#         python step_17_subset_testing.py

import itertools
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.linalg import solve_triangular
from scipy.stats import f
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05
BETA = np.array([0.5, 0.3, 0.2, 0.1, 0, 0, 0, 0])
P = len(BETA)
RELEVANT = BETA != 0
MASKS = np.arange(1, 2 ** P)                       # 255 non-empty subsets
SUBSETS = [np.flatnonzero((mask >> np.arange(P)) & 1) for mask in MASKS]
SIZES = np.array([len(s) for s in SUBSETS])
CONTAINS = np.array([[j in s for s in SUBSETS] for j in range(P)])  # P x 255
SINGLETON = {j: int(np.flatnonzero(MASKS == (1 << j))[0]) for j in range(P)}

RULES = {
    "Individual F, uncorrected": 8,
    "Individual F, Bonferroni": 8,
    "Individual F, Holm": 8,
    "Exhaustive, Bonferroni over 255": 255,
    "Exhaustive, largest removable subset": 255,
    "Exhaustive, closed testing": 255,
}


def generate(n, rho, rng):
    cov = rho * np.ones((P, P)) + (1 - rho) * np.eye(P)
    X = rng.normal(size=(n, P)) @ np.linalg.cholesky(cov).T
    return X, X @ BETA + rng.normal(size=n)


def with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def subset_pvalues_shared(X, y):
    """p-values of all 255 joint F tests from one QR of the full design."""
    n = len(y)
    D = with_intercept(X)
    k = D.shape[1]
    Q, R = np.linalg.qr(D, mode="reduced")
    qty = Q.T @ y
    b = solve_triangular(R, qty)[1:]
    resid = y - Q @ qty
    s2 = (resid @ resid) / (n - k)
    R_inv = solve_triangular(R, np.eye(k))
    C = (R_inv @ R_inv.T)[1:, 1:]                   # (X'X)^-1, slopes only
    pvals = np.empty(len(SUBSETS))
    for i, S in enumerate(SUBSETS):
        bS = b[S]
        num = bS @ np.linalg.solve(C[np.ix_(S, S)], bS)
        pvals[i] = f.sf(num / len(S) / s2, len(S), n - k)
    return pvals


def subset_pvalues_naive(X, y):
    """Same p-values with one restricted refit per subset (256 fits)."""
    n = len(y)
    D = with_intercept(X)
    k = D.shape[1]

    def rss(M):
        coef, *_ = np.linalg.lstsq(M, y, rcond=None)
        r = y - M @ coef
        return r @ r

    rss1 = rss(D)
    pvals = np.empty(len(SUBSETS))
    for i, S in enumerate(SUBSETS):
        rss0 = rss(np.delete(D, S + 1, axis=1))
        pvals[i] = f.sf(((rss0 - rss1) / len(S)) / (rss1 / (n - k)),
                        len(S), n - k)
    return pvals


def closed_testing(pvals):
    """Discover j iff every subset containing j is rejected at ALPHA."""
    rejected = pvals <= ALPHA
    return np.array([rejected[CONTAINS[j]].all() for j in range(P)])


def largest_removable(pvals):
    """Drop the largest non-rejected subset (ties: highest p-value)."""
    candidates = np.flatnonzero(pvals > ALPHA)
    keep = np.ones(P, dtype=bool)
    if len(candidates):
        best = candidates[np.lexsort((pvals[candidates],
                                      SIZES[candidates]))[-1]]
        keep[SUBSETS[best]] = False
    return keep


def decide(pvals):
    p_ind = np.array([pvals[SINGLETON[j]] for j in range(P)])
    return {
        "Individual F, uncorrected": p_ind <= ALPHA,
        "Individual F, Bonferroni": multipletests(
            p_ind, ALPHA, "bonferroni")[0],
        "Individual F, Holm": multipletests(p_ind, ALPHA, "holm")[0],
        "Exhaustive, Bonferroni over 255": p_ind <= ALPHA / len(SUBSETS),
        "Exhaustive, largest removable subset": largest_removable(pvals),
        "Exhaustive, closed testing": closed_testing(pvals),
    }


def mc_interval(rate, count):
    half = 1.96 * np.sqrt(rate * (1 - rate) / count)
    return 100 * max(rate - half, 0), 100 * min(rate + half, 1)


def median_time(fn, reps=5):
    fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def run_experiment(repetitions=1000, sample_sizes=(100, 500),
                   rhos=(0.0, 0.5), seed=17):
    rng = np.random.default_rng(seed)
    rows = []
    for rho in rhos:
        for n in sample_sizes:
            records = {rule: [] for rule in RULES}
            for _ in range(repetitions):
                X, y = generate(n, rho, rng)
                for rule, keep in decide(subset_pvalues_shared(X, y)).items():
                    records[rule].append(keep)

            X, y = generate(n, rho, rng)
            t_shared = median_time(lambda: subset_pvalues_shared(X, y))
            t_naive = median_time(lambda: subset_pvalues_naive(X, y))

            for rule, n_tests in RULES.items():
                keep = np.array(records[rule])          # reps x P
                fa = keep[:, ~RELEVANT].mean()
                fwer = keep[:, ~RELEVANT].any(axis=1).mean()
                exhaustive = n_tests == 255
                rows.append({
                    "rho": rho, "n": n, "Rule": rule,
                    "Hypothesis tests": n_tests,
                    "Model fits, naive refits": 256 if exhaustive else 9,
                    "Model fits, shared QR": 1,
                    "Median runtime naive refits (s)":
                        t_naive if exhaustive else np.nan,
                    "Median runtime shared QR (s)":
                        t_shared if exhaustive else np.nan,
                    "False-alarm rate per irrelevant feature (%)": 100 * fa,
                    "FWER (%)": 100 * fwer,
                    "FWER 95% CI low (%)": mc_interval(fwer, repetitions)[0],
                    "FWER 95% CI high (%)":
                        mc_interval(fwer, repetitions)[1],
                    "Power (mean % of relevant discovered)":
                        100 * keep[:, RELEVANT].mean(),
                    **{f"Power X{j + 1} (beta={BETA[j]}) (%)":
                       100 * keep[:, j].mean() for j in range(4)},
                    "Exact recovery of true set (%)":
                        100 * np.mean((keep == RELEVANT).all(axis=1)),
                })
            print(f"Completed: rho={rho}, n={n}  (all 255 tests: shared QR "
                  f"{t_shared * 1000:.1f} ms, naive refits "
                  f"{t_naive * 1000:.1f} ms)", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv("step17_subset_testing.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nResults:")
    print(results[["rho", "n", "Rule", "Hypothesis tests",
                   "False-alarm rate per irrelevant feature (%)", "FWER (%)",
                   "Power (mean % of relevant discovered)",
                   "Exact recovery of true set (%)"]].round(2)
          .to_string(index=False))
    plot(results)


def plot(results):
    rules = list(RULES)
    colors = dict(zip(rules, ["#eb6834", "#2a78d6", "#1baf7a", "#eda100",
                              "#e87ba4", "#008300"]))
    configs = results[["rho", "n"]].drop_duplicates().values.tolist()
    labels = [f"rho={r:g}\nn={int(n)}" for r, n in configs]
    x = np.arange(len(configs))
    width = 0.13
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, metric in zip(axes, ["FWER (%)",
                                 "Power (mean % of relevant discovered)"]):
        for i, rule in enumerate(rules):
            values = [results[(results["rho"] == r) & (results["n"] == n)
                              & (results["Rule"] == rule)][metric].item()
                      for r, n in configs]
            ax.bar(x + (i - 2.5) * width, values, width * 0.9,
                   color=colors[rule], label=rule)
        if metric.startswith("FWER"):
            ax.axhline(5, color="#9a9a94", linestyle="--", linewidth=1,
                       label="Nominal 5%")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(metric)
        ax.grid(alpha=0.2, axis="y")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Exhaustive subset testing (255 tests) vs individual tests "
                 "(8 tests)")
    fig.tight_layout()
    fig.savefig("step17_subset_testing.png", dpi=200)
    plt.close(fig)


def check():
    rng = np.random.default_rng(170)
    ok = True

    def report(name, passed, detail=""):
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
        return passed

    ok &= report("255 non-empty subsets enumerated",
                 len(SUBSETS) == 255 and len({tuple(s) for s in SUBSETS})
                 == 255)

    X, y = generate(150, 0.5, rng)
    shared = subset_pvalues_shared(X, y)
    naive = subset_pvalues_naive(X, y)
    ok &= report("Shared-QR subset p-values vs naive refits (all 255)",
                 np.allclose(shared, naive, rtol=1e-8, atol=1e-14),
                 f"max abs diff={np.max(np.abs(shared - naive)):.1e}")

    D = with_intercept(X)
    full = sm.OLS(y, D).fit()
    worst = 0.0
    for i in rng.choice(len(SUBSETS), 20, replace=False):
        restricted = sm.OLS(y, np.delete(D, SUBSETS[i] + 1, axis=1)).fit()
        worst = max(worst, abs(full.compare_f_test(restricted)[1]
                               - shared[i]))
    ok &= report("Subset p-values vs Statsmodels compare_f_test "
                 "(20 random subsets)", worst < 1e-10,
                 f"max abs diff={worst:.1e}")

    # Closed testing and largest-removable vs brute-force definitions
    brute_ok = True
    for _ in range(50):
        pv = rng.uniform(0, 0.2, len(SUBSETS))
        ct = closed_testing(pv)
        for j in range(P):
            expected = all(pv[i] <= ALPHA for i, S in enumerate(SUBSETS)
                           if j in S)
            brute_ok &= ct[j] == expected
        lr = largest_removable(pv)
        not_rej = [(len(S), pv[i], i) for i, S in enumerate(SUBSETS)
                   if pv[i] > ALPHA]
        exp_keep = np.ones(P, dtype=bool)
        if not_rej:
            exp_keep[SUBSETS[max(not_rej)[2]]] = False
        brute_ok &= np.array_equal(lr, exp_keep)
    ok &= report("Closed testing and largest-removable rule vs brute force "
                 "(50 random p-value sets)", bool(brute_ok))

    d = decide(shared)
    p_ind = np.array([full.compare_f_test(sm.OLS(
        y, np.delete(D, j + 1, axis=1)).fit())[1] for j in range(P)])
    ok &= report("Individual and Holm decisions vs Statsmodels",
                 np.array_equal(d["Individual F, uncorrected"],
                                p_ind <= ALPHA)
                 and np.array_equal(d["Individual F, Holm"],
                                    multipletests(p_ind, ALPHA, "holm")[0]))

    # The singleton {j} is one of the subsets containing j, so closed testing
    # can only discover features whose own individual test is rejected.
    ok &= report("Closed testing discoveries are a subset of uncorrected "
                 "individual discoveries",
                 not np.any(d["Exhaustive, closed testing"]
                            & ~d["Individual F, uncorrected"]))

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(repetitions=20, sample_sizes=(100,), rhos=(0.5,))
    else:
        run_experiment()
