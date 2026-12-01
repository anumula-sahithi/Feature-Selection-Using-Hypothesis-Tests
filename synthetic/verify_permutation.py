
"""
ADDED (Claude, 2026-10-30).

Correctness checks for the permutation implementations in Steps 10-12.

Every check compares the fast implementation against an independent
reference (explicit OLS refits, Statsmodels, or exact enumeration).
Run this before any full experiment:  python verify_permutation.py
"""

import itertools

import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2

from step_10_two_sample import permutation_test
from step_11_permutation_glrt import permutation_glrt
from step_12_freeman_lane import (
    generate_data, hc3_statistic_batch, freedman_lane_hc3,
    permutation_tests,  # EDITED (Claude, 2026-10-30)
)
from step_12b_wild_bootstrap import (  # EDITED (Claude, 2026-10-30)
    wild_bootstrap_hc3, WILD_METHODS
)


def ols_rss(design, y):
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    return resid @ resid


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def check_rss_identity(rng):
    """FWL: RSS1 = RSS0 - (rx'ry)^2 / rx'rx equals an explicit full fit."""
    X, y = generate_data(200, np.array([3, 2, -1, .5, 0, 0, 0, 0]),
                         rho=0.5, heteroscedastic=False, rng=rng)
    n = len(y)
    full = np.column_stack([np.ones(n), X])
    worst = 0.0
    for j in range(X.shape[1]):
        Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
        rss0, rss1 = ols_rss(Z, y), ols_rss(full, y)
        G_ref = n * np.log(rss0 / rss1)
        G_fast, p_asym, _ = permutation_glrt(X, y, j, B=9, rng=rng)
        worst = max(worst, abs(G_fast - G_ref) / max(G_ref, 1e-12))
        worst = max(worst, abs(p_asym - chi2.sf(G_ref, 1)))
    return check("RSS residualization identity (observed G)",
                 worst < 1e-8, f"max rel err={worst:.2e}")


def check_permuted_glrt(rng):
    """
    Each permuted G* must equal n*log(RSS0/RSS1*) from an explicit refit
    with column j replaced by its shuffled copy. Reproduce the internal
    permutations by replaying the same RNG stream.
    """
    X, y = generate_data(80, np.array([1, 0, 0]), 0.0, False, rng)
    n, j, B = len(y), 1, 50
    seed = 7
    G_obs, _, p_fast = permutation_glrt(X, y, j, B, np.random.default_rng(seed))

    replay = np.random.default_rng(seed)
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    rss0 = ols_rss(Z, y)
    G_ref = []
    for _ in range(B):
        Xb = X.copy()
        Xb[:, j] = replay.permutation(X[:, j])
        G_ref.append(n * np.log(rss0 / ols_rss(np.column_stack([np.ones(n), Xb]), y)))
    p_ref = (1 + np.sum(np.array(G_ref) >= G_obs)) / (B + 1)
    return check("Permuted GLRT p-value vs explicit refits",
                 np.isclose(p_fast, p_ref), f"fast={p_fast:.4f} ref={p_ref:.4f}")


def check_hc3(rng):
    """HC3 squared t-statistic vs Statsmodels for every coefficient."""
    ok = True
    for hetero in (False, True):
        X, y = generate_data(150, np.array([3, 2, -1, .5, 0, 0, 0, 0]),
                             0.5, hetero, rng)
        full = sm.add_constant(X)
        fit = sm.OLS(y, full).fit(cov_type="HC3")
        ref = (fit.params / fit.bse) ** 2
        mine = np.array([hc3_statistic_batch(y[None, :], full, k)[0]
                         for k in range(full.shape[1])])
        err = np.max(np.abs(mine - ref) / ref)
        ok &= check(f"HC3 statistic vs Statsmodels (hetero={hetero})",
                    err < 1e-8, f"max rel err={err:.2e}")
    return ok


def check_freedman_lane(rng):
    """
    (a) Identity permutation must reproduce T_obs (Y* = Yhat0 + e0 = y).
    (b) Every permuted statistic must match a Statsmodels HC3 refit on the
        pseudo-response built from replayed permutations.
    """
    X, y = generate_data(120, np.array([2, -1, 0, 0]), 0.3, True, rng)
    n, j, B, seed = len(y), 3, 30, 11
    full = sm.add_constant(X)
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    beta0, *_ = np.linalg.lstsq(Z, y, rcond=None)
    yhat0 = Z @ beta0
    e0 = y - yhat0

    T_identity = hc3_statistic_batch((yhat0 + e0)[None, :], full, j + 1)[0]
    T_obs, p_fast, _ = freedman_lane_hc3(X, y, j, B, np.random.default_rng(seed))
    ok_a = check("Freedman-Lane identity permutation reproduces T_obs",
                 np.isclose(T_identity, T_obs, rtol=1e-10))

    replay = np.random.default_rng(seed)
    e0c = e0 - e0.mean()
    T_ref = []
    for _ in range(B):
        y_star = yhat0 + replay.permutation(e0c)
        fit = sm.OLS(y_star, full).fit(cov_type="HC3")
        T_ref.append((fit.params[j + 1] / fit.bse[j + 1]) ** 2)
    p_ref = (1 + np.sum(np.array(T_ref) >= T_obs)) / (B + 1)
    ok_b = check("Freedman-Lane p-value vs Statsmodels refits",
                 np.isclose(p_fast, p_ref), f"fast={p_fast:.4f} ref={p_ref:.4f}")
    return ok_a and ok_b


# EDITED (Claude, 2026-10-30): check for the redesigned Step 12.
def check_step12_six_methods(rng):
    """
    Recompute all six Step 12 p-values with explicit Statsmodels refits,
    replaying the same permutation indices.
    """
    X, y = generate_data(60, np.array([3, 2, 0, .5, 0]), 0.5, True, rng,
                         variance_feature=2)
    n, j, B, seed = len(y), 2, 40, 5
    fast = permutation_tests(X, y, j, B, np.random.default_rng(seed))
    perm = np.argsort(np.random.default_rng(seed).random((B, n)), axis=1)

    def stats(design, response):
        k = j + 1
        ols = sm.OLS(response, design).fit()
        hc3 = sm.OLS(response, design).fit(cov_type="HC3")
        rss0 = sm.OLS(response, np.delete(design, k, axis=1)).fit().ssr
        return n * np.log(rss0 / ols.ssr), (hc3.params[k] / hc3.bse[k]) ** 2

    full = sm.add_constant(X)
    G_obs, T_obs = stats(full, y)
    Z = np.delete(full, j + 1, axis=1)
    fit0 = sm.OLS(y, Z).fit()

    raw, fl = [], []
    for idx in perm:
        Xb = full.copy()
        Xb[:, j + 1] = X[idx, j]
        raw.append(stats(Xb, y))
        fl.append(stats(full, fit0.fittedvalues + fit0.resid[idx]))
    raw, fl = np.array(raw), np.array(fl)

    def pp(col, obs):
        return (1 + np.sum(col >= obs)) / (B + 1)

    ref = {
        "Asymptotic GLRT": chi2.sf(G_obs, 1),
        "Raw-shuffle GLRT": pp(raw[:, 0], G_obs),
        "Freedman-Lane GLRT": pp(fl[:, 0], G_obs),
        "Asymptotic HC3": chi2.sf(T_obs, 1),
        "Raw-shuffle HC3": pp(raw[:, 1], T_obs),
        "Freedman-Lane HC3": pp(fl[:, 1], T_obs),
    }
    ok = True
    for method in ref:
        ok &= check(f"Step 12 {method} vs Statsmodels refits",
                    np.isclose(fast[method], ref[method], rtol=1e-8),
                    f"fast={fast[method]:.4f} ref={ref[method]:.4f}")
    return ok


# EDITED (Claude, 2026-10-30): check for Step 12b.
def check_wild_bootstrap(rng):
    """
    Rebuild every wild-bootstrap response Y* = Yhat_0 + a * e_0 * w
    explicitly (same sign matrix) and refit with Statsmodels HC3.
    """
    X, y = generate_data(60, np.array([3, 2, 0, .5, 0]), 0.5, True, rng,
                         variance_feature=2)
    n, j, B, seed = len(y), 2, 40, 9
    fast = wild_bootstrap_hc3(X, y, j, B, np.random.default_rng(seed))
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(B, n))

    full = sm.add_constant(X)
    Z = np.delete(full, j + 1, axis=1)
    fit0 = sm.OLS(y, Z).fit()
    hZ = fit0.get_influence().hat_matrix_diag

    def hc3_t2(response):
        fit = sm.OLS(response, full).fit(cov_type="HC3")
        return (fit.params[j + 1] / fit.bse[j + 1]) ** 2

    T_obs = hc3_t2(y)
    ok = True
    for method, scale in zip(WILD_METHODS, [1.0, 1 / np.sqrt(1 - hZ)]):
        T_star = np.array([hc3_t2(fit0.fittedvalues + scale * fit0.resid * w)
                           for w in signs])
        ref = (1 + np.sum(T_star >= T_obs)) / (B + 1)
        ok &= check(f"Step 12b {method} vs Statsmodels refits",
                    np.isclose(fast[method], ref),
                    f"fast={fast[method]:.4f} ref={ref:.4f}")
    return ok


def check_two_sample_exact(rng):
    """
    With tiny samples, enumerate all C(n+m, n) splits for the exact
    permutation p-value; the Monte Carlo p-value with large B must agree.
    """
    x, y = rng.normal(size=5), rng.normal(0.8, 1, size=6)
    pooled = np.concatenate([x, y])
    obs = abs(x.mean() - y.mean())
    stats = []
    for idx in itertools.combinations(range(11), 5):
        mask = np.zeros(11, bool)
        mask[list(idx)] = True
        stats.append(abs(pooled[mask].mean() - pooled[~mask].mean()))
    p_exact = np.mean(np.array(stats) >= obs - 1e-12)
    _, p_mc, _ = permutation_test(x, y, B=200_000, rng=rng)
    se = np.sqrt(p_exact * (1 - p_exact) / 200_000)
    return check("Two-sample MC p-value vs exact enumeration",
                 abs(p_mc - p_exact) < 4 * se + 1e-5,
                 f"exact={p_exact:.4f} mc={p_mc:.4f}")


def check_pvalue_threshold():
    """
    Under H0 with continuous statistics, rank of T_obs among B+1 values is
    uniform, so P(p <= alpha) = floor(alpha*(B+1))/(B+1).
    """
    ok = True
    for B in (199, 999):
        size = np.floor(0.05 * (B + 1) + 1e-9) / (B + 1)
        ok &= check(f"Attainable size for p<=0.05 with B={B}",
                    np.isclose(size, 0.05), f"size={size:.4f}")
    return ok


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    results = [
        check_rss_identity(rng),
        check_permuted_glrt(rng),
        check_hc3(rng),
        check_freedman_lane(rng),
        check_step12_six_methods(rng),  # EDITED (Claude, 2026-10-30)
        check_wild_bootstrap(rng),      # EDITED (Claude, 2026-10-30)
        check_two_sample_exact(rng),
        check_pvalue_threshold(),
    ]
    print("\nALL CHECKS PASSED" if all(results) else "\nSOME CHECKS FAILED")
