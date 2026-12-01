
# EDITED (Claude, 2026-10-30): Step 12 redesigned. Original version saved in
# backup_before_fix_2026-10-30/step_12_freeman_lane.py.
#
# What changed and why:
#   * Previously the noise SD depended on X3 while X8 was tested. With
#     independent predictors X8 is then unrelated to the heteroscedasticity,
#     and even the asymptotic GLRT stays near 5%, so the scenario could not
#     show whether studentization matters.
#   * Now the TESTED feature is X3, its true coefficient is set to zero
#     (beta = [3, 2, 0, 0.5, 0, 0, 0, 0]), and in the heteroscedastic
#     scenarios eps_i ~ N(0, (0.3 + X_i3^2)^2). H0: beta_3 = 0 is true, but
#     X3 is NOT independent of Y (it drives the noise variance), so neither
#     raw shuffling nor residual permutation is exact by construction.
#   * Six methods are compared on the same datasets:
#       GLRT statistic: asymptotic chi2, raw X3 shuffle, Freedman-Lane
#       HC3 statistic:  asymptotic chi2, raw X3 shuffle, Freedman-Lane
#   * Correlated homoscedastic scenarios (rho = 0.5, 0.9) are kept separate
#     to study predictor correlation on its own.
#   * Two sample sizes (n = 50, 200), Monte Carlo 95% intervals on every
#     rejection rate, and ECDF plots of the null p-values.
#   * All permutation statistics use the Frisch-Waugh-Lovell form (below),
#     checked against Statsmodels refits in verify_permutation.py.
#
# HC3 studentization is NOT assumed to make any permutation scheme valid;
# this script measures the empirical calibration.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2


def generate_data(n, beta, rho, heteroscedastic, rng, variance_feature=2):
    """Generate Gaussian predictors with optional correlation and heteroscedasticity."""

    p = len(beta)

    # Equicorrelated Gaussian predictors
    covariance = (
        rho * np.ones((p, p))
        + (1 - rho) * np.eye(p)
    )

    L = np.linalg.cholesky(covariance)
    X = rng.normal(size=(n, p)) @ L.T

    if heteroscedastic:
        # EDITED (Claude, 2026-10-30): the variance-driving feature is now a
        # parameter (default X3, index 2), and is the feature being tested.
        sigma = 0.3 + X[:, variance_feature] ** 2
    else:
        sigma = np.ones(n)

    epsilon = rng.normal(size=n) * sigma
    y = X @ beta + epsilon

    return X, y


def hc3_statistic_batch(Y, X_full, coefficient_index):
    """
    Calculate HC3 squared t-statistics for multiple response vectors.

    Y: B x n matrix of responses
    X_full: n x k design matrix, including intercept

    (Kept from the original Step 12; used as a reference in
    verify_permutation.py.)
    """

    n, k = X_full.shape

    XtX_inv = np.linalg.inv(X_full.T @ X_full)

    # OLS coefficients for every response
    # Shape: B x k
    beta_hat = (Y @ X_full) @ XtX_inv

    # Residuals: B x n
    residuals = Y - beta_hat @ X_full.T

    # Leverage values, same for every response
    leverage = np.sum(
        (X_full @ XtX_inv) * X_full,
        axis=1
    )

    # HC3 residual weights
    weights = (
        residuals / (1 - leverage)[None, :]
    ) ** 2

    # Diagonal element of HC3 covariance for the tested coefficient
    influence_column = (
        X_full @ XtX_inv
    )[:, coefficient_index]

    variance = np.sum(
        weights * influence_column[None, :] ** 2,
        axis=1
    )

    t_squared = (
        beta_hat[:, coefficient_index] ** 2
        / variance
    )

    return t_squared


def freedman_lane_hc3(
    X, y, feature_idx, B=999, rng=None
):
    """
    Freedman-Lane permutation test using HC3-studentized statistic.

    (Kept from the original Step 12 for reference; the experiment below
    uses permutation_tests(), which computes the same Freedman-Lane HC3
    p-value together with the other five methods.)
    """

    if rng is None:
        rng = np.random.default_rng()

    n, p = X.shape

    X_full = np.column_stack([np.ones(n), X])
    X_restricted = np.delete(X, feature_idx, axis=1)
    Z = np.column_stack([np.ones(n), X_restricted])

    Q, _ = np.linalg.qr(Z, mode="reduced")

    y_hat_restricted = Q @ (Q.T @ y)
    residuals_restricted = y - y_hat_restricted
    residuals_restricted -= residuals_restricted.mean()

    T_obs = hc3_statistic_batch(
        y[None, :], X_full, coefficient_index=feature_idx + 1
    )[0]

    permuted_residuals = np.empty((B, n))
    for b in range(B):
        permuted_residuals[b] = rng.permutation(residuals_restricted)

    Y_star = y_hat_restricted[None, :] + permuted_residuals

    T_perm = hc3_statistic_batch(
        Y_star, X_full, coefficient_index=feature_idx + 1
    )

    p_perm = (1 + np.sum(T_perm >= T_obs)) / (B + 1)
    p_asym = chi2.sf(T_obs, df=1)

    return T_obs, p_perm, p_asym


# EDITED (Claude, 2026-10-30): new function.
def fwl_statistics(ry, rx, leverage_restricted):
    """
    GLRT and HC3 statistics for one coefficient, via Frisch-Waugh-Lovell.

    ry: response residualized on the restricted design Z      (..., n)
    rx: tested feature residualized on Z                      (..., n)
    leverage_restricted: diagonal of the hat matrix of Z      (n,)

    Leading dimensions broadcast, so a stack of B permuted ry (Freedman-Lane)
    or B permuted rx (raw shuffle) is handled in one call.

    With Sxx = rx'rx and Sxy = rx'ry:
      beta_j  = Sxy / Sxx
      RSS0    = ry'ry,   RSS1 = RSS0 - Sxy^2 / Sxx,   G = n log(RSS0/RSS1)
      full residuals  e = ry - beta_j rx
      full leverage   h_i = h_Z,i + rx_i^2 / Sxx
      row j of (X'X)^{-1} X' equals rx' / Sxx, so
      Var_HC3(beta_j) = sum_i rx_i^2 e_i^2 / (1 - h_i)^2 / Sxx^2
      T_HC3 = beta_j^2 / Var_HC3(beta_j)
    """
    n = ry.shape[-1]
    sxx = np.sum(rx * rx, axis=-1)
    sxy = np.sum(rx * ry, axis=-1)
    beta_j = sxy / sxx

    rss0 = np.sum(ry * ry, axis=-1)
    rss1 = np.maximum(rss0 - sxy ** 2 / sxx, 1e-14)
    G = n * np.log(rss0 / rss1)

    e = ry - beta_j[..., None] * rx
    h = leverage_restricted + rx ** 2 / sxx[..., None]
    var_hc3 = np.sum((e / (1 - h)) ** 2 * rx ** 2, axis=-1) / sxx ** 2
    T_hc3 = beta_j ** 2 / var_hc3

    return G, T_hc3


# EDITED (Claude, 2026-10-30): new function.
def permutation_tests(X, y, feature_idx, B, rng):
    """
    Six p-values for H0: beta_j = 0 on one dataset.

    Raw shuffle:    permute column x_j, keep y and the other columns fixed.
    Freedman-Lane:  y* = yhat_0 + P e_0 with restricted fit (yhat_0, e_0),
                    full model refitted to y* with x_j in place.
    The same B permutations are used by both schemes.
    """
    n = len(y)
    xj = X[:, feature_idx]
    Z = np.column_stack([np.ones(n), np.delete(X, feature_idx, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)

    def residualize(A):
        return A - (A @ Q) @ Q.T

    ry = residualize(y)          # restricted residuals e_0
    rx = residualize(xj)
    if rx @ rx < 1e-12:
        raise ValueError("Tested feature is collinear with restricted design")

    G_obs, T_obs = fwl_statistics(ry, rx, hZ)

    # B random permutations of 0..n-1, one per row
    perm = np.argsort(rng.random((B, n)), axis=1)

    # Raw shuffle: ry fixed, x_j permuted then residualized on Z
    G_raw, T_raw = fwl_statistics(ry, residualize(xj[perm]), hZ)

    # Freedman-Lane: residualizing yhat_0 + P e_0 on Z removes yhat_0
    # (it lies in the column space of Z), leaving residualize(P e_0).
    # e_0 already has mean zero because Z contains the intercept.
    G_fl, T_fl = fwl_statistics(residualize(ry[perm]), rx, hZ)

    def perm_p(stats, observed):
        return (1 + np.sum(stats >= observed)) / (B + 1)

    return {
        "Asymptotic GLRT": chi2.sf(G_obs, 1),
        "Raw-shuffle GLRT": perm_p(G_raw, G_obs),
        "Freedman-Lane GLRT": perm_p(G_fl, G_obs),
        "Asymptotic HC3": chi2.sf(T_obs, 1),
        "Raw-shuffle HC3": perm_p(T_raw, T_obs),
        "Freedman-Lane HC3": perm_p(T_fl, T_obs),
    }


METHODS = [
    "Asymptotic GLRT", "Raw-shuffle GLRT", "Freedman-Lane GLRT",
    "Asymptotic HC3", "Raw-shuffle HC3", "Freedman-Lane HC3",
]

# EDITED (Claude, 2026-10-30): X3 is the tested feature and is null.
BETA = np.array([3, 2, 0, 0.5, 0, 0, 0, 0])
TESTED_FEATURE = 2

SCENARIOS = [
    {"Name": "Independent_Homoscedastic", "rho": 0.0, "hetero": False},
    {"Name": "Correlated_Homoscedastic_rho0.5", "rho": 0.5, "hetero": False},
    {"Name": "Correlated_Homoscedastic_rho0.9", "rho": 0.9, "hetero": False},
    {"Name": "Independent_Heteroscedastic", "rho": 0.0, "hetero": True},
    {"Name": "Correlated_Heteroscedastic_rho0.5", "rho": 0.5, "hetero": True},
]


# EDITED (Claude, 2026-10-30): rewritten for the six-method comparison.
def run_validation(
    repetitions=1000,
    B=999,
    sample_sizes=(50, 200),
    alpha=0.05,
    seed=123
):
    rng = np.random.default_rng(seed)

    results = []
    pvalue_records = []

    for scenario in SCENARIOS:
        for n in sample_sizes:

            pvalues = {method: [] for method in METHODS}

            for rep in range(repetitions):

                X, y = generate_data(
                    n=n,
                    beta=BETA,
                    rho=scenario["rho"],
                    heteroscedastic=scenario["hetero"],
                    rng=rng,
                    variance_feature=TESTED_FEATURE
                )

                for method, pval in permutation_tests(
                    X, y, TESTED_FEATURE, B, rng
                ).items():
                    pvalues[method].append(pval)

            for method in METHODS:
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

                for pval in values:
                    pvalue_records.append({
                        "Scenario": scenario["Name"],
                        "n": n,
                        "Method": method,
                        "p_value": pval
                    })

            print(f"Completed: {scenario['Name']}, n={n}", flush=True)

    result_df = pd.DataFrame(results)
    pvalue_df = pd.DataFrame(pvalue_records)

    result_df.to_csv("step12_calibration.csv", index=False)
    pvalue_df.to_csv("step12_null_pvalues.csv", index=False)

    wide = result_df.pivot_table(
        index=["Scenario", "n"], columns="Method",
        values="Type-I error (%)"
    )[METHODS]
    print("\nType-I error (%) at alpha = 5%, testing X3 (beta_3 = 0):")
    print(wide.round(1).to_string())

    plot_pvalue_ecdfs(pvalue_df)

    return result_df, pvalue_df


# EDITED (Claude, 2026-10-30): ECDF plots replace the overlaid histograms.
# A calibrated test has an ECDF on the diagonal; above the diagonal at small
# p means too many rejections (liberal), below means conservative.
def plot_pvalue_ecdfs(pvalue_df):
    reference_colors = {
        "Asymptotic": "#2a78d6",
        "Raw-shuffle": "#eb6834",
        "Freedman-Lane": "#1baf7a",
    }

    for (scenario, n), subset in pvalue_df.groupby(["Scenario", "n"]):

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)

        for ax, statistic in zip(axes, ["GLRT", "HC3"]):
            ax.plot([0, 1], [0, 1], color="#9a9a94", linestyle="--",
                    linewidth=1, label="Uniform (calibrated)")

            for reference, color in reference_colors.items():
                method = f"{reference} {statistic}"
                values = np.sort(
                    subset[subset["Method"] == method]["p_value"]
                )
                ecdf = np.arange(1, len(values) + 1) / len(values)
                ax.step(values, ecdf, where="post", color=color,
                        linewidth=2, label=reference)

            ax.axvline(0.05, color="#c3c2b7", linewidth=1)
            ax.set_title(f"{statistic} statistic")
            ax.set_xlabel("p-value")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        axes[0].set_ylabel("Empirical CDF of null p-values")
        axes[1].legend(loc="lower right", frameon=False)
        fig.suptitle(f"{scenario}, n={n}  (testing X3, beta_3 = 0)")
        fig.tight_layout()
        fig.savefig(f"step12_ecdf_{scenario}_n{n}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":

    import sys

    # EDITED (Claude, 2026-10-30): "python step_12_freeman_lane.py smoke"
    # runs a quick check; no argument runs the full experiment.
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        run_validation(repetitions=30, B=199, sample_sizes=(50,))
    else:
        run_validation(repetitions=1000, B=999, sample_sizes=(50, 200))
