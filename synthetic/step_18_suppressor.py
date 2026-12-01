
# ADDED (Claude, 2026-10-30): Step 18, suppressor features.
# No existing script or output is modified.
#
# Step 13 showed a feature can be CORRELATED with Y yet conditionally
# irrelevant. This step shows the reverse: a feature with ZERO marginal
# correlation with Y that is conditionally relevant (a "suppressor").
# Marginal correlation screening ("drop features uncorrelated with the
# labels", as mentioned in the proposal) then removes a needed feature.
#
# Design: X1, X2 ~ N(0, 1) with Corr(X1, X2) = rho; X3..X6 independent
# N(0, 1) irrelevant features; noise N(0, 1);
#     Y = 1 * X1 + beta2 * X2 + eps,   beta2 = -rho.
# Then Cov(X2, Y) = rho * 1 + beta2 = 0 exactly, so X2 is marginally
# uncorrelated with Y (and, being jointly Gaussian with it, independent
# of Y), while its conditional coefficient is -rho != 0.
# rho in {0.3, 0.6, 0.9}; n in {30, 50, 100, 200, 500, 1000}; 1000 reps.
#
# Rules applied to every feature:
#   Marginal screening       simple regression of Y on X_j alone, F test
#   Partial F                full model, exact under this model
#   GLRT                     full model, asymptotic chi2
#   HC3                      full model, asymptotic chi2
#   Screen then test         keep features with marginal p <= 0.05, fit
#                            the model on those only, keep the ones whose
#                            partial F p <= 0.05 (a common two-stage
#                            pipeline)
#
# Theory: X2 is independent of Y, so the marginal test rejects for X2 with
# probability exactly 5% at EVERY n. The partial F test for X2 has
# noncentral F power with noncentrality beta2^2 ||M_Z x2||^2, where
# ||M_Z x2||^2 ~ (1 - rho^2) chi2(n - k + 1) (residual variance of X2
# given the other features); computed with theoretical_power_F from
# Step 13 (k = 7: intercept + 6 features).
#
# Also reported: the omitted-variable effect on X1. Without X2 in the
# model, the X1 coefficient estimates beta1 + rho * beta2 = 1 - rho^2
# instead of 1.
#
# Usage:  python step_18_suppressor.py check
#         python step_18_suppressor.py smoke
#         python step_18_suppressor.py

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2, f

from step_13_redundancy import theoretical_power_F

ALPHA = 0.05
P = 6
RHOS = (0.3, 0.6, 0.9)
SAMPLE_SIZES = (30, 50, 100, 200, 500, 1000)
RULES = ["Marginal screening", "Partial F", "GLRT", "HC3",
         "Screen then test"]
FEATURE_GROUPS = {"X1 (relevant)": [0], "X2 (suppressor)": [1],
                  "X3-X6 (irrelevant)": [2, 3, 4, 5]}


def beta_for(rho):
    beta = np.zeros(P)
    beta[0], beta[1] = 1.0, -rho
    return beta


def generate(n, rho, rng):
    X = rng.normal(size=(n, P))
    X[:, 1] = rho * X[:, 0] + np.sqrt(1 - rho ** 2) * X[:, 1]
    return X, X @ beta_for(rho) + rng.normal(size=n)


def with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def ols(D, y):
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    return coef, resid


def marginal_pvalues(X, y):
    n = len(y)
    tss = np.sum((y - y.mean()) ** 2)
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        _, r = ols(with_intercept(X[:, [j]]), y)
        rss = r @ r
        out[j] = f.sf((tss - rss) / (rss / (n - 2)), 1, n - 2)
    return out


def conditional_pvalues(X, y):
    """Partial F, GLRT and HC3 p-values for every feature, full model."""
    n = len(y)
    D = with_intercept(X)
    k = D.shape[1]
    coef, resid = ols(D, y)
    rss1 = resid @ resid
    XtX_inv = np.linalg.inv(D.T @ D)
    A = D @ XtX_inv
    h = np.sum(A * D, axis=1)
    w = (resid / (1 - h)) ** 2
    p_F, p_G, p_H = (np.empty(X.shape[1]) for _ in range(3))
    for j in range(X.shape[1]):
        _, r0 = ols(np.delete(D, j + 1, axis=1), y)
        rss0 = r0 @ r0
        p_F[j] = f.sf((rss0 - rss1) / (rss1 / (n - k)), 1, n - k)
        p_G[j] = chi2.sf(n * np.log(rss0 / rss1), 1)
        p_H[j] = chi2.sf(coef[j + 1] ** 2 / np.sum(A[:, j + 1] ** 2 * w), 1)
    return p_F, p_G, p_H, coef[1:]


def screen_then_test(X, y, p_marg):
    keep = np.zeros(X.shape[1], dtype=bool)
    screened = np.flatnonzero(p_marg <= ALPHA)
    if len(screened) == 0:
        return keep
    p_F, _, _, _ = conditional_pvalues(X[:, screened], y)
    keep[screened[p_F <= ALPHA]] = True
    return keep


def analyse(X, y):
    p_marg = marginal_pvalues(X, y)
    p_F, p_G, p_H, coef = conditional_pvalues(X, y)
    decisions = {
        "Marginal screening": p_marg <= ALPHA,
        "Partial F": p_F <= ALPHA,
        "GLRT": p_G <= ALPHA,
        "HC3": p_H <= ALPHA,
        "Screen then test": screen_then_test(X, y, p_marg),
    }
    # X1 coefficient with and without X2 in the model
    coef_without_x2, _ = ols(with_intercept(np.delete(X, 1, axis=1)), y)
    extras = {
        "corr_X2_Y": np.corrcoef(X[:, 1], y)[0, 1],
        "beta1_with_X2": coef[0],
        "beta1_without_X2": coef_without_x2[1],
    }
    return decisions, extras


def mc_interval(rate, count):
    half = 1.96 * np.sqrt(rate * (1 - rate) / count)
    return 100 * max(rate - half, 0), 100 * min(rate + half, 1)


def run_experiment(repetitions=1000, rhos=RHOS, sample_sizes=SAMPLE_SIZES,
                   seed=18):
    rng = np.random.default_rng(seed)
    rows, extra_rows = [], []
    for rho in rhos:
        for n in sample_sizes:
            decisions = {rule: [] for rule in RULES}
            extras = []
            for _ in range(repetitions):
                d, e = analyse(*generate(n, rho, rng))
                for rule in RULES:
                    decisions[rule].append(d[rule])
                extras.append(e)

            theory_F = theoretical_power_F(rho, np.sqrt(1 - rho ** 2), n,
                                           k=P + 1)[0]
            for rule in RULES:
                keep = np.array(decisions[rule])
                for group, cols in FEATURE_GROUPS.items():
                    rate = keep[:, cols].mean()
                    count = repetitions * len(cols)
                    rows.append({
                        "rho": rho, "n": n, "Rule": rule, "Feature": group,
                        "Selection rate (%)": 100 * rate,
                        "MC 95% CI low (%)": mc_interval(rate, count)[0],
                        "MC 95% CI high (%)": mc_interval(rate, count)[1],
                        "Theory (%)": (
                            5.0 if (rule == "Marginal screening"
                                    and group.startswith("X2"))
                            else 100 * theory_F if (rule == "Partial F"
                                                    and group.startswith(
                                                        "X2"))
                            else np.nan),
                    })
            e = pd.DataFrame(extras)
            extra_rows.append({
                "rho": rho, "n": n, "beta2 (true)": -rho,
                "mean Corr(X2, Y)": e["corr_X2_Y"].mean(),
                "mean beta1-hat, X2 in model": e["beta1_with_X2"].mean(),
                "mean beta1-hat, X2 omitted": e["beta1_without_X2"].mean(),
                "Theory beta1, X2 omitted (1 - rho^2)": 1 - rho ** 2,
            })
            print(f"Completed: rho={rho}, n={n}", flush=True)

    results = pd.DataFrame(rows)
    extra = pd.DataFrame(extra_rows)
    results.to_csv("step18_suppressor.csv", index=False)
    extra.to_csv("step18_suppressor_correlations.csv", index=False)

    pd.set_option("display.width", 250)
    x2 = results[results["Feature"] == "X2 (suppressor)"]
    print("\nSelection rate (%) of the suppressor X2:")
    print(x2.pivot_table(index=["rho", "n"], columns="Rule",
                         values="Selection rate (%)")[RULES].round(1)
          .to_string())
    print("\nTheory for X2: marginal 5% at every n; partial F power:")
    print(x2[x2["Rule"] == "Partial F"][["rho", "n", "Theory (%)"]]
          .round(1).to_string(index=False))
    nulls = results[results["Feature"] == "X3-X6 (irrelevant)"]
    print("\nSelection rate (%) of irrelevant features X3-X6:")
    print(nulls.pivot_table(index=["rho", "n"], columns="Rule",
                            values="Selection rate (%)")[RULES].round(1)
          .to_string())
    print("\nMarginal correlation and the omitted-variable effect on X1:")
    print(extra.round(3).to_string(index=False))
    plot(results)


def plot(results):
    colors = dict(zip(RULES, ["#e87ba4", "#2a78d6", "#1baf7a", "#eb6834",
                              "#eda100"]))
    rhos = sorted(results["rho"].unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 4.3),
                             sharey=True, squeeze=False)
    for ax, rho in zip(axes[0], rhos):
        sub = results[(results["rho"] == rho)
                      & (results["Feature"] == "X2 (suppressor)")]
        for rule in RULES:
            d = sub[sub["Rule"] == rule].sort_values("n")
            ax.plot(d["n"], d["Selection rate (%)"], marker="o", linewidth=2,
                    color=colors[rule], label=rule)
        theory = sub[sub["Rule"] == "Partial F"].sort_values("n")
        ax.plot(theory["n"], theory["Theory (%)"], color="#9a9a94",
                linestyle="--", linewidth=1.5, label="Partial F, theory")
        ax.axhline(5, color="#9a9a94", linestyle=":", linewidth=1,
                   label="5% (marginal theory)")
        ax.set_xscale("log")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Sample size n")
        ax.set_title(f"rho = {rho}  (beta2 = {-rho})")
        ax.grid(alpha=0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("Selection rate of X2 (%)")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.suptitle("Suppressor X2: zero marginal correlation with Y, "
                 "non-zero conditional coefficient")
    fig.tight_layout()
    fig.savefig("step18_suppressor.png", dpi=200)
    plt.close(fig)


def check():
    rng = np.random.default_rng(180)
    ok = True

    def report(name, passed, detail=""):
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
        return passed

    for rho in RHOS:
        # Population covariance of X2 with Y: rho * beta1 + beta2 = 0
        beta = beta_for(rho)
        ok &= report(f"rho={rho}: population Cov(X2, Y) = 0 by construction",
                     np.isclose(rho * beta[0] + beta[1], 0.0))
        X, y = generate(400_000, rho, rng)
        r = np.corrcoef(X[:, 1], y)[0, 1]
        ok &= report(f"rho={rho}: sample Corr(X2, Y) ~ 0 at n=400000",
                     abs(r) < 4 / np.sqrt(400_000), f"({r:+.4f})")
        ok &= report(f"rho={rho}: sample Corr(X1, X2) ~ rho",
                     abs(np.corrcoef(X[:, 0], X[:, 1])[0, 1] - rho) < 0.01)

    X, y = generate(250, 0.6, rng)
    D = with_intercept(X)
    p_F, p_G, p_H, _ = conditional_pvalues(X, y)
    full = sm.OLS(y, D).fit()
    hc3 = sm.OLS(y, D).fit(cov_type="HC3")
    F_ref, G_ref = [], []
    for j in range(P):
        restricted = sm.OLS(y, np.delete(D, j + 1, axis=1)).fit()
        F_ref.append(full.compare_f_test(restricted)[1])
        G_ref.append(chi2.sf(len(y) * np.log(restricted.ssr / full.ssr), 1))
    ok &= report("Partial F, GLRT, HC3 p-values vs Statsmodels",
                 np.allclose(p_F, F_ref, rtol=1e-8)
                 and np.allclose(p_G, G_ref, rtol=1e-8)
                 and np.allclose(p_H, hc3.pvalues[1:], rtol=1e-8))
    p_m = marginal_pvalues(X, y)
    m_ref = [sm.OLS(y, with_intercept(X[:, [j]])).fit().pvalues[1]
             for j in range(P)]
    ok &= report("Marginal p-values vs Statsmodels simple regression",
                 np.allclose(p_m, m_ref, rtol=1e-8))

    keep = screen_then_test(X, y, p_m)
    screened = np.flatnonzero(p_m <= ALPHA)
    if len(screened):
        sub = sm.OLS(y, with_intercept(X[:, screened])).fit()
        expected = np.zeros(P, dtype=bool)
        expected[screened[sub.pvalues[1:] <= ALPHA]] = True
        ok &= report("Screen-then-test vs Statsmodels refit on screened "
                     "features", np.array_equal(keep, expected))

    sim_rng = np.random.default_rng(181)
    for rho, n in [(0.6, 50), (0.9, 100)]:
        theory = theoretical_power_F(rho, np.sqrt(1 - rho ** 2), n,
                                     k=P + 1)[0]
        reps = 3000
        hits = np.mean([conditional_pvalues(*generate(n, rho, sim_rng))[0][1]
                        <= ALPHA for _ in range(reps)])
        se = np.sqrt(theory * (1 - theory) / reps)
        ok &= report(f"Partial F power for X2, theory vs simulation "
                     f"(rho={rho}, n={n})", abs(hits - theory) < 4 * se,
                     f"theory={theory:.3f} sim={hits:.3f}")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(repetitions=20, rhos=(0.6,), sample_sizes=(50, 200))
    else:
        run_experiment()
