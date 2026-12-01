
# ADDED (Claude, 2026-10-30): Step 15, computational efficiency.
# No existing script or output is modified.
#
# The proposal asks to reduce the number of model retrainings. This step
# measures BOTH the number of model fits and the actual runtime; they are
# related but not interchangeable.
#
# Part A  Linear regression, test every feature (H0: beta_j = 0, j = 1..p)
#   naive GLRT     1 full + p restricted QR fits                   (p + 1 fits)
#   naive Score    p restricted QR fits; x_j residualized with the
#                  same factorization                              (p fits)
#   shared         1 QR of the full design; for every j,
#                  RSS0_j - RSS1 = beta_j^2 / [(X'X)^-1]_jj, with the
#                  diagonal read from R^-1 (no (X'X)^-1 is formed).
#                  Gives GLRT, Wald, Score and F for all j        (1 fit)
#
# Part B  Logistic regression, Newton-Raphson (IRLS) fits.
#   B1 Backward: test every feature, each null drops a DIFFERENT feature
#     GLRT   full fit + p restricted fits                          (p + 1)
#     Score  p restricted fits (one per null), score and information
#            evaluated at each restricted MLE                      (p)
#     Wald   1 full fit, inverse information                       (1)
#   B2 Forward screening: K candidate features, each tested for addition
#      to the SAME base model (intercept + 8 features)
#     Score  1 base fit; all K score statistics from it            (1)
#     GLRT   base fit + K augmented fits                           (K + 1)
#     Wald   K augmented fits                                      (K)
#   The Score test only avoids refitting when the restricted model is
#   shared across hypotheses, as in B2.
#
# Part C  Resampling cost for one feature (Step 12 heteroscedastic design):
#   raw-shuffle GLRT, Freedman-Lane GLRT, raw-shuffle HC3,
#   Freedman-Lane HC3, wild-bootstrap HC3 (leverage-adjusted, Step 12b),
#   against the asymptotic HC3 test, for B in {199, 999, 1999}.
#   Resampling methods give different inferential guarantees; they are
#   not competing with the Score test on cost alone.
#
# Timing is SINGLE-THREADED (BLAS limited to 1 thread). With the default
# multithreaded BLAS, thread start-up dominated small problems: one shared
# QR fit at n = 500, p = 32 took 0.018 s threaded vs 0.00023 s on one
# thread, which would hide the algorithmic differences being measured.
#
# Grid limits: linear cells with n * p^3 > 3e10 are skipped (n = 100000,
# p = 128 takes ~5 minutes per naive run). Calls longer than 2 s are timed
# once after the warm-up instead of taking a median of several runs.
#
# Safeguards: competing methods run on the same dataset; design-matrix
# construction is timed separately from fitting; every timing is the
# median of several repetitions after a warm-up call; each fast
# implementation is checked against Statsmodels ("check" mode); the
# hardware / software environment is saved. Runtimes are specific to this
# machine and implementation and are not universal speedups.
#
# Usage:  python step_15_computational_efficiency.py check
#         python step_15_computational_efficiency.py smoke
#         python step_15_computational_efficiency.py

import platform
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import statsmodels
import statsmodels.api as sm
from scipy.linalg import solve_triangular
from scipy.special import expit
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

from step_12_freeman_lane import fwl_statistics

# ---------------------------------------------------------------------------
# Timing utilities
# ---------------------------------------------------------------------------


SLOW_CALL_SECONDS = 2.0      # above this, one timed run is enough
MAX_LINEAR_COST = 3e10       # skip linear cells with n * p^3 above this


def median_time(fn, repetitions):
    """
    Median wall-clock time of fn() after one warm-up call. If the warm-up
    takes longer than SLOW_CALL_SECONDS, a single timed run is used
    (timer noise is negligible at that scale); the number of timed runs
    is recorded by the caller via median_time.last_runs.
    """
    start = time.perf_counter()
    result = fn()                                   # warm-up
    warm_up = time.perf_counter() - start
    runs = 1 if warm_up > SLOW_CALL_SECONDS else repetitions
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    median_time.last_runs = runs
    return float(np.median(times)), result


def environment():
    lines = [
        f"Platform: {platform.platform()}",
        f"Processor: {platform.processor() or 'n/a'}",
        f"Python: {platform.python_version()}",
        f"NumPy: {np.__version__}, SciPy: {scipy.__version__}, "
        f"Statsmodels: {statsmodels.__version__}",
    ]
    try:
        with open("/proc/cpuinfo") as cpu:
            model = next(l for l in cpu if l.startswith("model name"))
        lines.append(f"CPU: {model.split(':', 1)[1].strip()}")
    except (OSError, StopIteration):
        pass
    try:
        from threadpoolctl import threadpool_info
        for pool in threadpool_info():
            lines.append(f"BLAS/OpenMP: {pool.get('internal_api')} "
                         f"{pool.get('version')}, "
                         f"threads={pool.get('num_threads')}")
    except ImportError:
        lines.append("BLAS info: threadpoolctl not installed")
    return "\n".join(lines)


def with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


# ---------------------------------------------------------------------------
# Part A: linear regression
# ---------------------------------------------------------------------------


def qr_residual(D, v):
    """Residual of v after least-squares projection on D (one QR fit)."""
    Q, _ = np.linalg.qr(D, mode="reduced")
    return v - Q @ (Q.T @ v), Q


def stats_from_rss(rss0, rss1, n, k):
    x = rss0 / rss1
    return {"GLRT": n * np.log(x), "Wald": n * (x - 1),
            "Score": n * (1 - 1 / x), "F": (n - k) * (x - 1)}


def linear_naive_glrt(D, y):
    n, k = D.shape
    r1, _ = qr_residual(D, y)
    rss1 = r1 @ r1
    rss0 = np.empty(k - 1)
    for j in range(1, k):
        r0, _ = qr_residual(np.delete(D, j, axis=1), y)
        rss0[j - 1] = r0 @ r0
    return stats_from_rss(rss0, rss1, n, k)


def linear_naive_score(D, y):
    """
    Score test per feature from its own restricted fit only:
    S = n (r_x' e0)^2 / (r_x' r_x * e0' e0); the full model is never fitted.
    """
    n, k = D.shape
    S = np.empty(k - 1)
    for j in range(1, k):
        e0, Q = qr_residual(np.delete(D, j, axis=1), y)
        xj = D[:, j]
        rx = xj - Q @ (Q.T @ xj)
        S[j - 1] = n * (rx @ e0) ** 2 / ((rx @ rx) * (e0 @ e0))
    return {"Score": S}


def linear_shared(D, y):
    n, k = D.shape
    Q, R = np.linalg.qr(D, mode="reduced")
    qty = Q.T @ y
    beta = solve_triangular(R, qty)
    r1 = y - Q @ qty
    rss1 = r1 @ r1
    R_inv = solve_triangular(R, np.eye(k))
    diag_inv = np.sum(R_inv ** 2, axis=1)          # diag of (X'X)^-1
    rss0 = rss1 + beta[1:] ** 2 / diag_inv[1:]
    return stats_from_rss(rss0, rss1, n, k)


def design_construction_linear(D):
    """Time spent only building the p restricted design matrices."""
    for j in range(1, D.shape[1]):
        np.delete(D, j, axis=1)


def run_linear(sample_sizes, feature_counts, timing_reps, rng):
    rows = []
    for n in sample_sizes:
        for p in feature_counts:
            if p + 1 >= n:
                continue
            if n * p ** 3 > MAX_LINEAR_COST:
                # e.g. n = 100000, p = 128: one naive run takes ~5 minutes
                print(f"  linear n={n}, p={p}: skipped (n p^3 above "
                      f"{MAX_LINEAR_COST:.0e})", flush=True)
                continue
            X = rng.normal(size=(n, p))
            beta = np.zeros(p)
            beta[:4] = [3, 2, -1, 0.5]
            y = X @ beta + rng.normal(size=n)
            D = with_intercept(X)

            t_design, _ = median_time(lambda: design_construction_linear(D),
                                      timing_reps)
            t_glrt, res_glrt = median_time(lambda: linear_naive_glrt(D, y),
                                           timing_reps)
            runs = {"glrt": median_time.last_runs}
            t_score, res_score = median_time(
                lambda: linear_naive_score(D, y), timing_reps)
            runs["score"] = median_time.last_runs
            t_shared, res_shared = median_time(lambda: linear_shared(D, y),
                                               timing_reps)
            runs["shared"] = median_time.last_runs

            agreement = max(
                np.max(np.abs(res_shared[s] - res_glrt[s])
                       / np.maximum(np.abs(res_glrt[s]), 1e-12))
                for s in ["GLRT", "Wald", "Score", "F"])
            agreement = max(agreement, np.max(
                np.abs(res_score["Score"] - res_shared["Score"])
                / np.maximum(np.abs(res_shared["Score"]), 1e-12)))

            for method, t, fits, r in [
                    ("Naive GLRT (p+1 QR fits)", t_glrt, p + 1, runs["glrt"]),
                    ("Naive Score (p restricted QR fits)", t_score, p,
                     runs["score"]),
                    ("Shared QR, all 4 tests (1 fit)", t_shared, 1,
                     runs["shared"])]:
                rows.append({
                    "n": n, "p": p, "Method": method, "Model fits": fits,
                    "Median runtime (s)": t, "Timed runs": r,
                    "Design construction (s, naive methods)":
                        t_design if fits > 1 else 0.0,
                    "Max rel. disagreement between implementations":
                        agreement,
                })
            print(f"  linear n={n}, p={p}: naive GLRT {t_glrt:.4f} s, "
                  f"naive Score {t_score:.4f} s, shared {t_shared:.5f} s",
                  flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part B: logistic regression
# ---------------------------------------------------------------------------


def logit_fit(D, y, tol=1e-10, max_iter=50):
    """Newton-Raphson for logistic regression. Returns beta, loglik, info, iters."""
    beta = np.zeros(D.shape[1])
    for iteration in range(1, max_iter + 1):
        mu = expit(D @ beta)
        info = D.T @ (D * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(info, D.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    eta = D @ beta
    loglik = np.sum(y * eta - np.logaddexp(0, eta))
    mu = expit(eta)
    info = D.T @ (D * (mu * (1 - mu))[:, None])
    return beta, loglik, info, iteration


def logistic_backward_glrt(D, y):
    _, ll1, _, it = logit_fit(D, y)
    iters = [it]
    stats = []
    for j in range(1, D.shape[1]):
        _, ll0, _, it = logit_fit(np.delete(D, j, axis=1), y)
        iters.append(it)
        stats.append(2 * (ll1 - ll0))
    return np.array(stats), int(np.sum(iters))


def logistic_backward_score(D, y):
    """
    For each j: restricted MLE (without column j), then
    S_j = U_j^2 [I(beta_0)^-1]_jj, with U = D'(y - mu_0) and I = D' W_0 D
    evaluated at the restricted fit (the other score components are zero).
    """
    stats, iters = [], 0
    for j in range(1, D.shape[1]):
        Z = np.delete(D, j, axis=1)
        b0, _, _, it = logit_fit(Z, y)
        iters += it
        mu0 = expit(Z @ b0)
        U = D[:, j] @ (y - mu0)
        info = D.T @ (D * (mu0 * (1 - mu0))[:, None])
        stats.append(U ** 2 * np.linalg.inv(info)[j, j])
    return np.array(stats), iters


def logistic_backward_wald(D, y):
    beta, _, info, it = logit_fit(D, y)
    cov = np.linalg.inv(info)
    return beta[1:] ** 2 / np.diag(cov)[1:], it


def logistic_forward_score(D0, C, y):
    """All K candidates scored from ONE base fit."""
    b0, _, _, it = logit_fit(D0, y)
    mu0 = expit(D0 @ b0)
    w = mu0 * (1 - mu0)
    U = C.T @ (y - mu0)
    I00 = D0.T @ (D0 * w[:, None])
    A = D0.T @ (C * w[:, None])
    efficient_info = np.sum(C ** 2 * w[:, None], axis=0) - np.sum(
        A * np.linalg.solve(I00, A), axis=0)
    return U ** 2 / efficient_info, it


def logistic_forward_glrt(D0, C, y):
    _, ll0, _, it = logit_fit(D0, y)
    iters, stats = it, []
    for c in range(C.shape[1]):
        _, ll1, _, it = logit_fit(np.column_stack([D0, C[:, c]]), y)
        iters += it
        stats.append(2 * (ll1 - ll0))
    return np.array(stats), iters


def logistic_forward_wald(D0, C, y):
    iters, stats = 0, []
    k = D0.shape[1]
    for c in range(C.shape[1]):
        beta, _, info, it = logit_fit(np.column_stack([D0, C[:, c]]), y)
        iters += it
        stats.append(beta[k] ** 2 / np.linalg.inv(info)[k, k])
    return np.array(stats), iters


def logistic_data(n, p, rng):
    X = rng.normal(size=(n, p))
    beta = np.zeros(p)
    beta[:4] = [0.5, -0.5, 0.25, -0.25]
    y = (rng.random(n) < expit(X @ beta)).astype(float)
    return X, y


def run_logistic(sample_sizes, feature_counts, candidate_counts, timing_reps,
                 rng):
    rows = []
    runs = {}

    def record(part, n, size, method, fits, t, stats, iters, ref_stats):
        rows.append({
            "Part": part, "n": n, "p or K": size, "Method": method,
            "Model fits": fits, "Newton iterations (total)": iters,
            "Median runtime (s)": t, "Timed runs": runs[method],
            "Max |p-value difference| vs GLRT":
                np.max(np.abs(chi2.sf(stats, 1) - chi2.sf(ref_stats, 1))),
        })

    for n in sample_sizes:
        for p in feature_counts:
            X, y = logistic_data(n, p, rng)
            D = with_intercept(X)
            t_g, (s_g, i_g) = median_time(lambda: logistic_backward_glrt(D, y),
                                          timing_reps)
            runs["GLRT"] = median_time.last_runs
            t_s, (s_s, i_s) = median_time(
                lambda: logistic_backward_score(D, y), timing_reps)
            runs["Score"] = median_time.last_runs
            t_w, (s_w, i_w) = median_time(lambda: logistic_backward_wald(D, y),
                                          timing_reps)
            runs["Wald"] = median_time.last_runs
            part = "B1 backward (test every feature)"
            record(part, n, p, "GLRT", p + 1, t_g, s_g, i_g, s_g)
            record(part, n, p, "Score", p, t_s, s_s, i_s, s_g)
            record(part, n, p, "Wald", 1, t_w, s_w, i_w, s_g)
            print(f"  logistic backward n={n}, p={p}: GLRT {t_g:.3f} s, "
                  f"Score {t_s:.3f} s, Wald {t_w:.4f} s", flush=True)

        for K in candidate_counts:
            X, y = logistic_data(n, 8 + K, rng)   # 8 base + K candidates
            D0 = with_intercept(X[:, :8])
            C = X[:, 8:]
            t_s, (s_s, i_s) = median_time(
                lambda: logistic_forward_score(D0, C, y), timing_reps)
            runs["Score"] = median_time.last_runs
            t_g, (s_g, i_g) = median_time(
                lambda: logistic_forward_glrt(D0, C, y), timing_reps)
            runs["GLRT"] = median_time.last_runs
            t_w, (s_w, i_w) = median_time(
                lambda: logistic_forward_wald(D0, C, y), timing_reps)
            runs["Wald"] = median_time.last_runs
            part = "B2 forward screening (K candidates, shared base model)"
            record(part, n, K, "GLRT", K + 1, t_g, s_g, i_g, s_g)
            record(part, n, K, "Score", 1, t_s, s_s, i_s, s_g)
            record(part, n, K, "Wald", K, t_w, s_w, i_w, s_g)
            print(f"  logistic forward n={n}, K={K}: GLRT {t_g:.3f} s, "
                  f"Score {t_s:.4f} s, Wald {t_w:.3f} s", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part C: resampling cost
# ---------------------------------------------------------------------------


def resampling_setup(X, y, j):
    n = len(y)
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)

    def residualize(A):
        return A - (A @ Q) @ Q.T

    ry = residualize(y)
    rx = residualize(X[:, j])
    return ry, rx, hZ, residualize


def glrt_only(ry, rx):
    n = ry.shape[-1]
    sxx = np.sum(rx * rx, axis=-1)
    sxy = np.sum(rx * ry, axis=-1)
    rss0 = np.sum(ry * ry, axis=-1)
    return n * np.log(rss0 / np.maximum(rss0 - sxy ** 2 / sxx, 1e-14))


def asymptotic_hc3(X, y, j):
    ry, rx, hZ, _ = resampling_setup(X, y, j)
    _, T = fwl_statistics(ry, rx, hZ)
    return chi2.sf(T, 1)


def raw_shuffle(X, y, j, B, rng, statistic):
    ry, rx, hZ, residualize = resampling_setup(X, y, j)
    perm = np.argsort(rng.random((B, len(y))), axis=1)
    rx_star = residualize(X[:, j][perm])
    if statistic == "GLRT":
        obs, star = glrt_only(ry, rx), glrt_only(ry, rx_star)
    else:
        obs = fwl_statistics(ry, rx, hZ)[1]
        star = fwl_statistics(ry, rx_star, hZ)[1]
    return (1 + np.sum(star >= obs)) / (B + 1)


def freedman_lane(X, y, j, B, rng, statistic):
    ry, rx, hZ, residualize = resampling_setup(X, y, j)
    perm = np.argsort(rng.random((B, len(y))), axis=1)
    ry_star = residualize(ry[perm])
    if statistic == "GLRT":
        obs, star = glrt_only(ry, rx), glrt_only(ry_star, rx)
    else:
        obs = fwl_statistics(ry, rx, hZ)[1]
        star = fwl_statistics(ry_star, rx, hZ)[1]
    return (1 + np.sum(star >= obs)) / (B + 1)


def wild_hc3(X, y, j, B, rng):
    """Leverage-adjusted restricted wild bootstrap, as in Step 12b."""
    ry, rx, hZ, residualize = resampling_setup(X, y, j)
    obs = fwl_statistics(ry, rx, hZ)[1]
    signs = rng.choice([-1.0, 1.0], size=(B, len(y)))
    v = signs * (ry / np.sqrt(1 - hZ))
    star = fwl_statistics(residualize(v), rx, hZ)[1]
    return (1 + np.sum(star >= obs)) / (B + 1)


RESAMPLING_METHODS = {
    "Raw-shuffle GLRT": lambda X, y, j, B, r: raw_shuffle(X, y, j, B, r,
                                                          "GLRT"),
    "Freedman-Lane GLRT": lambda X, y, j, B, r: freedman_lane(X, y, j, B, r,
                                                              "GLRT"),
    "Raw-shuffle HC3": lambda X, y, j, B, r: raw_shuffle(X, y, j, B, r,
                                                         "HC3"),
    "Freedman-Lane HC3": lambda X, y, j, B, r: freedman_lane(X, y, j, B, r,
                                                             "HC3"),
    "Wild-bootstrap HC3": wild_hc3,
}


def heteroscedastic_data(n, rng):
    X = rng.normal(size=(n, 8))
    beta = np.array([3, 2, 0, 0.5, 0, 0, 0, 0])
    y = X @ beta + (0.3 + X[:, 2] ** 2) * rng.normal(size=n)
    return X, y


def run_resampling(sample_sizes, resample_counts, timing_reps, rng):
    rows = []
    j = 2                                            # X3, as in Step 12
    for n in sample_sizes:
        X, y = heteroscedastic_data(n, rng)
        t_asym, _ = median_time(lambda: asymptotic_hc3(X, y, j), timing_reps)
        rows.append({"n": n, "B": 0, "Method": "Asymptotic HC3 (baseline)",
                     "QR factorizations": 1, "Resampled statistics": 0,
                     "Median runtime (s)": t_asym,
                     "Timed runs": median_time.last_runs,
                     "Runtime / asymptotic HC3": 1.0,
                     "Runtime per resample (ms)": np.nan})
        for B in resample_counts:
            for method, fn in RESAMPLING_METHODS.items():
                seed = 1234
                t, _ = median_time(
                    lambda: fn(X, y, j, B, np.random.default_rng(seed)),
                    timing_reps)
                rows.append({"n": n, "B": B, "Method": method,
                             "QR factorizations": 1,
                             "Resampled statistics": B,
                             "Median runtime (s)": t,
                             "Timed runs": median_time.last_runs,
                             "Runtime / asymptotic HC3": t / t_asym,
                             "Runtime per resample (ms)": 1000 * t / B})
            print(f"  resampling n={n}, B={B} done", flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def style(ax):
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_linear(df):
    sizes = sorted(df["n"].unique())
    methods = list(dict.fromkeys(df["Method"]))
    fig, axes = plt.subplots(2, len(sizes), figsize=(4.5 * len(sizes), 8),
                             squeeze=False)
    for c, n in enumerate(sizes):
        sub = df[df["n"] == n]
        for color, method in zip(COLORS, methods):
            d = sub[sub["Method"] == method].sort_values("p")
            axes[0][c].plot(d["p"], d["Median runtime (s)"], marker="o",
                            linewidth=2, color=color, label=method)
            axes[1][c].plot(d["p"], d["Model fits"], marker="o", linewidth=2,
                            color=color, label=method)
        axes[0][c].set_title(f"n = {n}")
        for r, label in enumerate(["Median runtime (s)", "Model fits"]):
            ax = axes[r][c]
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("Number of features p")
            if c == 0:
                ax.set_ylabel(label)
            style(ax)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Linear regression: testing every feature")
    fig.tight_layout()
    fig.savefig("step15_efficiency.png", dpi=200)
    plt.close(fig)


def plot_logistic(df):
    parts = list(dict.fromkeys(df["Part"]))
    sizes = sorted(df["n"].unique())
    colors = {"GLRT": COLORS[0], "Score": COLORS[1], "Wald": COLORS[2]}
    fig, axes = plt.subplots(len(parts), len(sizes),
                             figsize=(5 * len(sizes), 4 * len(parts)),
                             squeeze=False)
    for r, part in enumerate(parts):
        for c, n in enumerate(sizes):
            ax = axes[r][c]
            sub = df[(df["Part"] == part) & (df["n"] == n)]
            for method, color in colors.items():
                d = sub[sub["Method"] == method].sort_values("p or K")
                ax.plot(d["p or K"], d["Median runtime (s)"], marker="o",
                        linewidth=2, color=color,
                        label=f"{method}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("p (features tested)" if part.startswith("B1")
                          else "K (candidate features)")
            ax.set_ylabel("Median runtime (s)")
            ax.set_title(f"{part.split(' (')[0]}, n = {n}")
            style(ax)
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Logistic regression: B1 each null has its own restricted "
                 "model; B2 all candidates share one", fontsize=10)
    fig.tight_layout()
    fig.savefig("step15_logistic.png", dpi=200)
    plt.close(fig)


def plot_resampling(df):
    sizes = sorted(df["n"].unique())
    methods = list(RESAMPLING_METHODS)
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4.2),
                             squeeze=False)
    for c, n in enumerate(sizes):
        ax = axes[0][c]
        sub = df[df["n"] == n]
        base = sub[sub["B"] == 0]["Median runtime (s)"].item()
        ax.axhline(base, color="#9a9a94", linestyle="--", linewidth=1,
                   label="Asymptotic HC3 (no resampling)")
        for color, method in zip(COLORS, methods):
            d = sub[sub["Method"] == method].sort_values("B")
            ax.plot(d["B"], d["Median runtime (s)"], marker="o", linewidth=2,
                    color=color, label=method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of resamples B")
        ax.set_ylabel("Median runtime (s)")
        ax.set_title(f"n = {n}")
        style(ax)
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.suptitle("Resampling cost for one feature (one QR factorization each)")
    fig.tight_layout()
    fig.savefig("step15_resampling.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Verification against Statsmodels
# ---------------------------------------------------------------------------


def check():
    rng = np.random.default_rng(15)
    ok = True

    def report(name, passed, detail=""):
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
        return passed

    # Part A: all three linear implementations vs Statsmodels
    n, p = 300, 16
    X = rng.normal(size=(n, p))
    y = X[:, :3] @ np.array([1.0, -0.5, 0.2]) + rng.normal(size=n)
    D = with_intercept(X)
    full = sm.OLS(y, D).fit()
    ref = {s: np.empty(p) for s in ["GLRT", "Wald", "Score", "F"]}
    for j in range(p):
        restricted = sm.OLS(y, np.delete(D, j + 1, axis=1)).fit()
        rss0, rss1 = restricted.ssr, full.ssr
        ref["GLRT"][j] = n * np.log(rss0 / rss1)
        ref["Wald"][j] = n * (rss0 - rss1) / rss1
        ref["Score"][j] = n * sm.OLS(restricted.resid, D).fit().rsquared
        ref["F"][j] = full.compare_f_test(restricted)[0]
    for name, result in [("naive GLRT", linear_naive_glrt(D, y)),
                         ("naive Score", linear_naive_score(D, y)),
                         ("shared QR", linear_shared(D, y))]:
        err = max(np.max(np.abs(result[s] - ref[s]) / np.abs(ref[s]))
                  for s in result)
        ok &= report(f"Linear {name} vs Statsmodels ({len(result)} tests x "
                     f"{p} features)", err < 1e-8, f"max rel err={err:.1e}")

    # Part B: logistic fits and tests vs Statsmodels
    X, y = logistic_data(800, 10, rng)
    D = with_intercept(X)
    beta, ll, _, _ = logit_fit(D, y)
    sm_full = sm.Logit(y, D).fit(disp=0)
    ok &= report("Logistic Newton fit vs Statsmodels Logit (coefficients, "
                 "log-likelihood)",
                 np.allclose(beta, sm_full.params, atol=1e-8)
                 and np.isclose(ll, sm_full.llf))
    g, _ = logistic_backward_glrt(D, y)
    g_ref = np.array([2 * (sm_full.llf - sm.Logit(
        y, np.delete(D, j, axis=1)).fit(disp=0).llf) for j in range(1, 11)])
    ok &= report("Logistic backward GLRT vs Statsmodels",
                 np.allclose(g, g_ref, rtol=1e-7))
    w, _ = logistic_backward_wald(D, y)
    w_ref = (sm_full.params[1:] / sm_full.bse[1:]) ** 2
    ok &= report("Logistic backward Wald vs Statsmodels",
                 np.allclose(w, w_ref, rtol=1e-7))
    s, _ = logistic_backward_score(D, y)
    s_ref = []
    for j in range(1, 11):
        restricted = sm.GLM(y, np.delete(D, j, axis=1),
                            family=sm.families.Binomial()).fit()
        s_ref.append(restricted.score_test(
            exog_extra=D[:, [j]])[0].item())
    ok &= report("Logistic backward Score vs Statsmodels GLM.score_test",
                 np.allclose(s, s_ref, rtol=1e-6),
                 f"max rel err={np.max(np.abs(s - s_ref) / np.abs(s_ref)):.1e}")

    X, y = logistic_data(800, 8 + 6, rng)
    D0, C = with_intercept(X[:, :8]), X[:, 8:]
    sf, _ = logistic_forward_score(D0, C, y)
    base = sm.GLM(y, D0, family=sm.families.Binomial()).fit()
    sf_ref = [base.score_test(exog_extra=C[:, [c]])[0].item()
              for c in range(6)]
    ok &= report("Logistic forward Score (1 fit) vs Statsmodels "
                 "GLM.score_test", np.allclose(sf, sf_ref, rtol=1e-6))
    gf, _ = logistic_forward_glrt(D0, C, y)
    wf, _ = logistic_forward_wald(D0, C, y)
    gf_ref, wf_ref = [], []
    for c in range(6):
        aug = sm.Logit(y, np.column_stack([D0, C[:, c]])).fit(disp=0)
        gf_ref.append(2 * (aug.llf - base.llf))
        wf_ref.append((aug.params[-1] / aug.bse[-1]) ** 2)
    ok &= report("Logistic forward GLRT and Wald vs Statsmodels",
                 np.allclose(gf, gf_ref, rtol=1e-6)
                 and np.allclose(wf, wf_ref, rtol=1e-6))

    # Part C: timed resampling functions reproduce Steps 12 / 12b exactly
    from step_12_freeman_lane import permutation_tests
    from step_12b_wild_bootstrap import wild_bootstrap_hc3
    X, y = heteroscedastic_data(80, rng)
    B = 99
    ref12 = permutation_tests(X, y, 2, B, np.random.default_rng(7))
    for method in ["Raw-shuffle GLRT", "Freedman-Lane GLRT",
                   "Raw-shuffle HC3", "Freedman-Lane HC3"]:
        mine = RESAMPLING_METHODS[method](X, y, 2, B,
                                          np.random.default_rng(7))
        ok &= report(f"Step 15 {method} reproduces Step 12",
                     np.isclose(mine, ref12[method]),
                     f"({mine:.4f} vs {ref12[method]:.4f})")
    mine = wild_hc3(X, y, 2, B, np.random.default_rng(7))
    ref = wild_bootstrap_hc3(X, y, 2, B, np.random.default_rng(7))[
        "Wild-bootstrap HC3 (leverage-adjusted)"]
    ok &= report("Step 15 wild-bootstrap HC3 reproduces Step 12b",
                 np.isclose(mine, ref), f"({mine:.4f} vs {ref:.4f})")
    ok &= report("Asymptotic HC3 vs Statsmodels",
                 np.isclose(asymptotic_hc3(X, y, 2), sm.OLS(
                     y, with_intercept(X)).fit(cov_type="HC3").pvalues[3]))

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


# ---------------------------------------------------------------------------


def run_experiment(*args, **kwargs):
    with threadpool_limits(limits=1):
        _run_experiment(*args, **kwargs)


def _run_experiment(linear_n=(1000, 10000, 100000),
                   linear_p=(8, 16, 32, 64, 128),
                   logistic_n=(1000, 10000),
                   logistic_p=(8, 16, 32, 64),
                   logistic_K=(8, 16, 32, 64, 128),
                   resampling_n=(200, 1000, 5000),
                   resampling_B=(199, 999, 1999),
                   timing_reps=5, seed=15):
    env = environment()
    with open("step15_environment.txt", "w") as out:
        out.write(env + f"\nTiming: single-threaded (threadpoolctl "
                  f"limit = 1); median of {timing_reps} runs after one "
                  f"warm-up run, or 1 run when the warm-up exceeds "
                  f"{SLOW_CALL_SECONDS} s\n")
    print(env, flush=True)
    rng = np.random.default_rng(seed)

    print("\nPart A: linear regression", flush=True)
    linear = run_linear(linear_n, linear_p, timing_reps, rng)
    linear.to_csv("step15_linear_runtime.csv", index=False)

    print("\nPart B: logistic regression", flush=True)
    logistic = run_logistic(logistic_n, logistic_p, logistic_K,
                            timing_reps, rng)
    logistic.to_csv("step15_logistic_runtime.csv", index=False)

    print("\nPart C: resampling", flush=True)
    resampling = run_resampling(resampling_n, resampling_B, timing_reps, rng)
    resampling.to_csv("step15_resampling_runtime.csv", index=False)

    plot_linear(linear)
    plot_logistic(logistic)
    plot_resampling(resampling)

    pd.set_option("display.width", 200)
    print("\nPart A summary (median runtime, s):")
    print(linear.pivot_table(index=["n", "p"], columns="Method",
                             values="Median runtime (s)").round(5)
          .to_string())
    print("\nPart B summary (median runtime, s):")
    print(logistic.pivot_table(index=["Part", "n", "p or K"],
                               columns="Method",
                               values="Median runtime (s)").round(4)
          .to_string())
    print("\nPart C summary (median runtime, s):")
    print(resampling.pivot_table(index=["n", "B"], columns="Method",
                                 values="Median runtime (s)").round(4)
          .to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(linear_n=(500,), linear_p=(8, 32),
                       logistic_n=(500,), logistic_p=(8, 16),
                       logistic_K=(8, 16), resampling_n=(200,),
                       resampling_B=(199,), timing_reps=1)
    else:
        run_experiment()
