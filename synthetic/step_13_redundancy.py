
# ADDED (Claude, 2026-10-30): Step 13, redundant features and features
# represented by other features. No existing script or output is modified.
#
# Question: can the tests tell apart a feature that is correlated with Y
# from one that adds information AFTER conditioning on the other features?
#
# Part 1  Exact redundancy        X2 = X1
#         The design is rank-deficient. Individual coefficient tests are
#         non-identifiable. We RECORD what the software returns (numbers,
#         warnings, errors) and separate that from what can validly be
#         concluded. The joint test H0: beta1 = beta2 = 0 is reported as a
#         separate result, with its degrees of freedom = rank difference.
# Part 2  Approximate redundancy  X2 = X1 + eta,  eta ~ N(0, s^2)
#         s in {1, 0.5, 0.2, 0.1, 0.05}. Null (beta2 = 0) and alternative
#         (beta2 = 0.3) are separate experiments; everything else is fixed.
# Part 3  Represented by a combination   X3 = X1 + X2 + eta
#         Does X3 add information once X1 and X2 are in the model?
#
# Two settings for the representing features' coefficients (b_rep):
#   b_rep = 1.0  the representing features are strongly relevant, so the
#                joint group test always rejects (uninformative about the
#                joint test, but shows the individual tests clearly)
#   b_rep = 0.2  weak representing features, so the joint test's power
#                varies with the redundancy level
#   b_rep = 0.0  with beta_tested = 0 the joint null is TRUE, so the joint
#                test's rejection rate is its size (calibration check)
#
# Model (Parts 2 and 3), homoscedastic Gaussian noise, sigma = 1:
#   Part 2: Y = b_rep*X1 + beta2*X2 + 0.5*X3 + 0*X4 + eps,      tested X2
#   Part 3: Y = b_rep*X1 + b_rep*X2 + beta3*X3 + 0*X4 + eps,    tested X3
#
# The tests answer DIFFERENT questions (column "Hypothesis" in the CSV):
#   individual tests  H0: beta_tested = 0 given all other features
#   joint F test      H0: all coefficients in the group are 0
#   marginal test     H0: no association between Y and the tested feature
#                     when it is the only predictor
#   X1, X2 (Part 3), X3 (Part 2), X4 and eta are independent N(0, 1) / N(0, s^2).
#
# For the tested feature, every repetition records: GLRT, MLE Wald, Score,
# partial F and HC3 p-values; the joint F test of the redundant group; a
# marginal test (Y regressed on the tested feature alone); Corr(X1, Xt),
# Corr(Xt, Y), partial correlations of Xt with Y given the representing
# features and given all other predictors; the design's condition number
# and smallest singular value.
#
# Theoretical power of the partial F test: given X, F has a noncentral
# F(1, n-k) distribution with noncentrality lambda = beta_t^2 ||M_Z x_t||^2
# / sigma^2, where M_Z removes the other columns. Here ||M_Z x_t||^2 =
# ||M_Z eta||^2 ~ s^2 chi2(n-k+1), so averaging the noncentral-F power over
# that chi2 gives the unconditional power under this Gaussian model
# (computed by numerical integration). A plug-in version using E[lambda]
# is also reported and labelled as an approximation.
#
# Usage:  python step_13_redundancy.py check   (verification against Statsmodels)
#         python step_13_redundancy.py smoke   (few repetitions)
#         python step_13_redundancy.py         (full experiment)

import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2, f, ncf

ALPHA = 0.05
SIGMA_ETA = (1.0, 0.5, 0.2, 0.1, 0.05)
B_REP = (1.0, 0.2, 0.0)   # coefficients of the representing features;
                          # 0.0 with beta_tested = 0 makes the joint null true
SAMPLE_SIZES = (100, 500)

PARTS = {
    "Part 2: X2 = X1 + eta": {
        "tested": 1,            # X2
        "representing": [0],    # X1
        "group": [0, 1],        # joint test {X1, X2}
        "effects": (0.0, 0.3),
    },
    "Part 3: X3 = X1 + X2 + eta": {
        "tested": 2,            # X3
        "representing": [0, 1],  # X1, X2
        "group": [0, 1, 2],     # joint test {X1, X2, X3}
        "effects": (0.0, 0.3),
    },
}


def generate(part, n, sigma_eta, effect, rng, b_rep=1.0):
    """Return predictors X (n x 4, no intercept) and response y."""
    Z = rng.normal(size=(n, 4))
    eta = sigma_eta * rng.normal(size=n)
    X = Z.copy()
    if part.startswith("Part 2"):
        X[:, 1] = X[:, 0] + eta
        beta = np.array([b_rep, effect, 0.5, 0.0])
    else:
        X[:, 2] = X[:, 0] + X[:, 1] + eta
        beta = np.array([b_rep, b_rep, effect, 0.0])
    y = X @ beta + rng.normal(size=n)
    return X, y


def with_intercept(X):
    return np.column_stack([np.ones(len(X)), X])


def rss(D, y):
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    return resid @ resid, coef, resid


def residualize(v, D):
    _, _, resid = rss(D, v)
    return resid


def partial_corr(a, b, D):
    ra, rb = residualize(a, D), residualize(b, D)
    return (ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb))


def compute_all(X, y, tested, representing, group):
    """All statistics for one dataset with a full-rank design."""
    n = len(y)
    D = with_intercept(X)
    k = D.shape[1]
    j = tested + 1                               # column in D

    rss1, coef, resid = rss(D, y)
    rss0, _, _ = rss(np.delete(D, j, axis=1), y)

    glrt = n * np.log(rss0 / rss1)
    wald = n * (rss0 - rss1) / rss1
    score = n * (1 - rss1 / rss0)
    F = (rss0 - rss1) / (rss1 / (n - k))

    # HC3 for the tested coefficient
    XtX_inv = np.linalg.inv(D.T @ D)
    A = D @ XtX_inv
    h = np.sum(A * D, axis=1)
    var_hc3 = np.sum(A[:, j] ** 2 * (resid / (1 - h)) ** 2)
    hc3 = coef[j] ** 2 / var_hc3

    # Joint F test of the group, numerator df = rank difference
    Dg = np.delete(D, [g + 1 for g in group], axis=1)
    rss0_g, _, _ = rss(Dg, y)
    q = np.linalg.matrix_rank(D) - np.linalg.matrix_rank(Dg)
    F_joint = ((rss0_g - rss1) / q) / (rss1 / (n - k))

    # Marginal test: Y on intercept + tested feature only
    Dm = with_intercept(X[:, [tested]])
    rss1_m, _, _ = rss(Dm, y)
    rss0_m = np.sum((y - y.mean()) ** 2)
    F_marg = (rss0_m - rss1_m) / (rss1_m / (n - 2))

    xt = X[:, tested]
    others = np.delete(D, j, axis=1)
    singular_values = np.linalg.svd(D, compute_uv=False)

    return {
        "p_GLRT": chi2.sf(glrt, 1),
        "p_Wald": chi2.sf(wald, 1),
        "p_Score": chi2.sf(score, 1),
        "p_F": f.sf(F, 1, n - k),
        "p_HC3": chi2.sf(hc3, 1),
        "p_Joint_F": f.sf(F_joint, q, n - k),
        "p_Marginal": f.sf(F_marg, 1, n - 2),
        "q_joint": q,
        "corr_X1_Xt": np.corrcoef(X[:, 0], xt)[0, 1],
        "corr_Xt_Y": np.corrcoef(xt, y)[0, 1],
        "pcorr_given_representing": partial_corr(
            xt, y, with_intercept(X[:, representing])),
        "pcorr_given_all_others": partial_corr(xt, y, others),
        "cond_number": singular_values[0] / singular_values[-1],
        "min_singular_value": singular_values[-1],
        # kept for the verification check
        "_stats": {"GLRT": glrt, "Wald": wald, "Score": score, "F": F,
                   "HC3": hc3, "F_joint": F_joint, "F_marg": F_marg},
    }


def theoretical_power_F(effect, sigma_eta, n, k=5, alpha=ALPHA, grid=4000):
    """
    Partial F power for the tested coefficient under the Gaussian model.
    Exact given X (noncentral F); averaged over ||M_Z eta||^2 ~ s^2 chi2(n-k+1)
    by quantile-grid integration. Also returns the plug-in approximation.
    """
    df2 = n - k
    crit = f.ppf(1 - alpha, 1, df2)
    if effect == 0:
        return alpha, alpha
    u = (np.arange(grid) + 0.5) / grid
    lam = effect ** 2 * sigma_eta ** 2 * chi2.ppf(u, n - k + 1)
    integrated = np.mean(ncf.sf(crit, 1, df2, lam))
    plug_in = ncf.sf(crit, 1, df2, effect ** 2 * sigma_eta ** 2 * (n - k + 1))
    return integrated, plug_in


# ---------------------------------------------------------------------------
# Part 1: exact redundancy
# ---------------------------------------------------------------------------

def exact_redundancy_demo(n=500, seed=2026):
    """
    One dataset with X2 = X1. Records what each computation returns and
    whether it is a valid statistical conclusion.
    """
    rng = np.random.default_rng(seed)
    X1, X3, X4 = rng.normal(size=(3, n))
    X = np.column_stack([X1, X1, X3, X4])          # X2 is an exact copy
    y = 1.0 * X1 + 0.5 * X3 + rng.normal(size=n)
    D = with_intercept(X)
    rows = []

    def add(quantity, value, validity):
        # Show tiny and huge numbers in scientific notation so rounding
        # noise (e.g. 1e-13) is not displayed as an exact 0.
        if isinstance(value, (float, np.floating)):
            value = f"{value:.6g}"
        rows.append({"Quantity": quantity, "Value": value,
                     "Valid statistical conclusion?": validity})

    sv = np.linalg.svd(D, compute_uv=False)
    rank = np.linalg.matrix_rank(D)
    add("Columns in full design (incl. intercept)", D.shape[1], "fact")
    add("Numerical rank of full design", rank, "fact")
    add("Smallest singular value", sv[-1], "fact (numerically zero)")
    add("Condition number (largest / smallest singular value)",
        sv[0] / sv[-1], "fact (effectively infinite)")

    # Direct inverse of X'X
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            inv = np.linalg.inv(D.T @ D)
        add("np.linalg.inv(X'X)", f"returned, max |entry| = "
            f"{np.max(np.abs(inv)):.3e}; warnings: {len(caught)}",
            "NO: entries are numerical noise, not a covariance")
    except np.linalg.LinAlgError as err:
        add("np.linalg.inv(X'X)", f"LinAlgError: {err}",
            "NO: no unique inverse exists")

    # Statsmodels silently uses the pseudo-inverse
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ols = sm.OLS(y, D).fit()
        hc3 = sm.OLS(y, D).fit(cov_type="HC3")
    add("Statsmodels df_model (rank-based)", ols.df_model, "fact")
    add("Statsmodels warnings raised during fit", len(caught), "fact")
    for name, idx in [("X1", 1), ("X2", 2)]:
        add(f"Statsmodels coefficient {name} (pseudo-inverse)",
            ols.params[idx],
            "NO: minimum-norm split of the total effect; any split "
            "b1 + b2 = const fits equally well")
        add(f"Statsmodels classical p-value {name}", ols.pvalues[idx],
            "NO: tests a non-identifiable coefficient")
        add(f"Statsmodels HC3 p-value {name}", hc3.pvalues[idx],
            "NO: tests a non-identifiable coefficient")
    add("Statsmodels coefficient X1 + X2", ols.params[1] + ols.params[2],
        "YES: the total effect of the shared column is identifiable")

    # RSS-based individual tests: dropping either copy does not change RSS
    rss1, _, _ = rss(D, y)
    df_resid = n - rank
    for name, idx in [("X1", 1), ("X2", 2)]:
        rss0, _, _ = rss(np.delete(D, idx, axis=1), y)
        F_ind = (rss0 - rss1) / (rss1 / df_resid)
        add(f"RSS0 - RSS1 when dropping {name}", rss0 - rss1,
            "fact (zero up to rounding)")
        add(f"Individual GLRT statistic for {name}", n * np.log(rss0 / rss1),
            "NO: rounding noise, not evidence; the hypothesis 'beta_j = 0' "
            "has no unique meaning here")
        add(f"Individual F statistic for {name}", F_ind,
            "NO: same reason")

    # Joint test of {X1, X2}: numerator df = rank difference = 1
    Dg = np.delete(D, [1, 2], axis=1)
    rss0_g, _, _ = rss(Dg, y)
    q_rank = rank - np.linalg.matrix_rank(Dg)
    F_rank = ((rss0_g - rss1) / q_rank) / (rss1 / df_resid)
    F_naive = ((rss0_g - rss1) / 2) / (rss1 / df_resid)
    add("Joint test {X1, X2}: numerator df from rank difference", q_rank,
        "fact (the two columns span one direction)")
    add("Joint F (df = rank difference)", F_rank, "YES")
    add("Joint F p-value (df = rank difference)",
        f.sf(F_rank, q_rank, df_resid),
        "YES: tests whether the shared information matters")
    add("Joint F with naive df = 2 (incorrect)", F_naive,
        "NO: halves the statistic by counting a non-existent dimension")
    restricted_sm = sm.OLS(y, Dg).fit()
    F_sm, p_sm, df_sm = ols.compare_f_test(restricted_sm)
    add("Statsmodels compare_f_test: df_diff", df_sm, "fact")
    add("Statsmodels compare_f_test: p-value", p_sm, "YES if df_diff = 1")

    table = pd.DataFrame(rows)
    return table


def exact_redundancy_joint_mc(repetitions, sample_sizes, rng,
                              effects=(0.0, 0.2)):
    """Rejection rates of the joint test and the individual tests, X2 = X1."""
    rows = []
    for effect in effects:
        for n in sample_sizes:
            joint, ind = [], []
            for _ in range(repetitions):
                X1, X3, X4 = rng.normal(size=(3, n))
                X = np.column_stack([X1, X1, X3, X4])
                y = effect * X1 + 0.5 * X3 + rng.normal(size=n)
                D = with_intercept(X)
                rank = np.linalg.matrix_rank(D)
                rss1, _, _ = rss(D, y)
                Dg = np.delete(D, [1, 2], axis=1)
                q = rank - np.linalg.matrix_rank(Dg)
                rss0_g, _, _ = rss(Dg, y)
                F_joint = ((rss0_g - rss1) / q) / (rss1 / (n - rank))
                joint.append(f.sf(F_joint, q, n - rank) < ALPHA)
                rss0, _, _ = rss(np.delete(D, 1, axis=1), y)
                F_ind = max(rss0 - rss1, 0.0) / (rss1 / (n - rank))
                ind.append(f.sf(F_ind, 1, n - rank) < ALPHA)
            for label, values in [("Joint F {X1, X2} (df = 1)", joint),
                                  ("Individual F for X1 (non-identifiable)",
                                   ind)]:
                rate = np.mean(values)
                rows.append({"beta (shared column)": effect, "n": n,
                             "Test": label, "Rejection (%)": 100 * rate,
                             **mc_interval(rate, repetitions)})
    return pd.DataFrame(rows)


def mc_interval(rate, repetitions):
    half = 1.96 * np.sqrt(rate * (1 - rate) / repetitions)
    return {"MC 95% CI low (%)": 100 * max(rate - half, 0),
            "MC 95% CI high (%)": 100 * min(rate + half, 1)}


# ---------------------------------------------------------------------------
# Parts 2 and 3
# ---------------------------------------------------------------------------

TESTS = ["GLRT", "Wald", "Score", "F", "HC3", "Joint_F", "Marginal"]

HYPOTHESIS = {
    **{t: "Individual: H0 beta_tested = 0 given all other features"
       for t in ["GLRT", "Wald", "Score", "F", "HC3"]},
    "Joint_F": "Joint: H0 all group coefficients = 0",
    "Marginal": "Marginal: H0 no association with tested feature alone",
}


def run_parts(repetitions, sample_sizes, rng):
    rate_rows, structure_rows = [], []

    cells = [(part, spec, b_rep, effect, n)
             for part, spec in PARTS.items()
             for b_rep in B_REP
             for effect in spec["effects"]
             for n in sample_sizes]

    for part, spec, b_rep, effect, n in cells:
        for s in SIGMA_ETA:
            records = [
                compute_all(*generate(part, n, s, effect, rng, b_rep),
                            spec["tested"], spec["representing"],
                            spec["group"])
                for _ in range(repetitions)
            ]
            base = {"Part": part, "b_rep": b_rep,
                    "beta_tested": effect, "n": n, "sigma_eta": s}

            for test in TESTS:
                rate = np.mean([r[f"p_{test}"] < ALPHA
                                for r in records])
                rate_rows.append({**base, "Test": test,
                                  "Hypothesis": HYPOTHESIS[test],
                                  "Rejection (%)": 100 * rate,
                                  **mc_interval(rate, repetitions)})

            theory, plug_in = theoretical_power_F(effect, s, n)
            structure_rows.append({
                **base,
                "mean Corr(X1, Xt)": np.mean(
                    [r["corr_X1_Xt"] for r in records]),
                "mean Corr(Xt, Y)": np.mean(
                    [r["corr_Xt_Y"] for r in records]),
                "mean partial Corr(Xt, Y | representing)": np.mean(
                    [r["pcorr_given_representing"] for r in records]),
                "mean partial Corr(Xt, Y | all others)": np.mean(
                    [r["pcorr_given_all_others"] for r in records]),
                "median condition number": np.median(
                    [r["cond_number"] for r in records]),
                "median smallest singular value": np.median(
                    [r["min_singular_value"] for r in records]),
                "Theoretical F power, integrated (%)": 100 * theory,
                "Theoretical F power, plug-in approx. (%)":
                    100 * plug_in,
            })
        print(f"Completed: {part}, b_rep={b_rep}, beta={effect}, n={n}",
              flush=True)

    return pd.DataFrame(rate_rows), pd.DataFrame(structure_rows)


def plot_rejections(rates, structure, part, b_rep):
    """Rejection rate vs redundancy level, one figure per part and b_rep."""
    colors = {"F": "#2a78d6", "HC3": "#eb6834", "Joint_F": "#1baf7a",
              "Marginal": "#e87ba4"}
    labels = {"F": "Partial F (individual)", "HC3": "HC3 (individual)",
              "Joint_F": "Joint F (group)",
              "Marginal": "Marginal test (Xt alone)"}
    # Distinct markers / line styles: the joint and marginal tests often
    # both sit at 100% and would otherwise hide each other.
    styles = {"F": ("o", 7, "-"), "HC3": ("o", 7, "-"),
              "Marginal": ("o", 10, ":"), "Joint_F": ("s", 5, "-")}

    rates = rates[(rates["Part"] == part) & (rates["b_rep"] == b_rep)]
    structure = structure[(structure["Part"] == part)
                          & (structure["b_rep"] == b_rep)]
    effects = sorted(rates["beta_tested"].unique())
    sizes = sorted(rates["n"].unique())

    fig, axes = plt.subplots(len(effects), len(sizes),
                             figsize=(5 * len(sizes), 3.8 * len(effects)),
                             sharex=True, sharey=True, squeeze=False)
    for r, effect in enumerate(effects):
        for c, n in enumerate(sizes):
            ax = axes[r][c]
            cell = (rates["beta_tested"] == effect) & (rates["n"] == n)
            for test in ["F", "HC3", "Marginal", "Joint_F"]:
                marker, size, line = styles[test]
                d = rates[cell & (rates["Test"] == test)].sort_values(
                    "sigma_eta")
                ax.plot(d["sigma_eta"], d["Rejection (%)"], marker=marker,
                        markersize=size, linewidth=2, linestyle=line,
                        color=colors[test], label=labels[test])
            if effect != 0:
                st = structure[(structure["beta_tested"] == effect)
                               & (structure["n"] == n)].sort_values(
                                   "sigma_eta")
                ax.plot(st["sigma_eta"],
                        st["Theoretical F power, integrated (%)"],
                        color="#9a9a94", linestyle="--", linewidth=1.5,
                        label="Partial F, theoretical")
            else:
                ax.axhline(5, color="#9a9a94", linestyle="--", linewidth=1,
                           label="Nominal 5%")
            ax.set_xscale("log")
            ax.set_ylim(0, 105)
            ax.set_title(f"beta_tested = {effect}, n = {n}")
            ax.grid(alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == len(effects) - 1:
                ax.set_xlabel("sigma_eta (smaller = more redundant)")
            if c == 0:
                ax.set_ylabel("Rejection rate (%)")

    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{part}   (representing coefficients = {b_rep})")
    fig.tight_layout()
    tag = "part2" if part.startswith("Part 2") else "part3"
    fig.savefig(f"step13_rejection_{tag}_brep{b_rep}.png", dpi=200)
    plt.close(fig)


def plot_correlations(structure, part, b_rep=1.0):
    """Marginal vs conditional association of the tested feature, null case."""
    st = structure[(structure["Part"] == part)
                   & (structure["b_rep"] == b_rep)
                   & (structure["beta_tested"] == 0)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for n, style in zip(sorted(st["n"].unique()), ["-", ":"]):
        d = st[st["n"] == n].sort_values("sigma_eta")
        ax.plot(d["sigma_eta"], d["mean Corr(Xt, Y)"], style, marker="o",
                color="#2a78d6", linewidth=2, label=f"Corr(Xt, Y), n={n}")
        ax.plot(d["sigma_eta"], d["mean partial Corr(Xt, Y | all others)"],
                style, marker="o", color="#eb6834", linewidth=2,
                label=f"partial Corr(Xt, Y | others), n={n}")
    ax.axhline(0, color="#9a9a94", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("sigma_eta (smaller = more redundant)")
    ax.set_ylabel("Mean correlation")
    ax.set_title(f"{part}, null, representing coefficients = {b_rep}")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    tag = "part2" if part.startswith("Part 2") else "part3"
    fig.savefig(f"step13_correlation_{tag}.png", dpi=200)
    plt.close(fig)


def plot_results(rates, structure):
    for part in PARTS:
        for b_rep in B_REP:
            plot_rejections(rates, structure, part, b_rep)
        plot_correlations(structure, part)


def run_experiment(repetitions=1000, sample_sizes=SAMPLE_SIZES, seed=2026):
    rng = np.random.default_rng(seed)

    demo = exact_redundancy_demo()
    demo.to_csv("step13_exact_redundancy_demo.csv", index=False)
    print("\nPart 1, exact redundancy (one dataset, n=500):")
    print(demo.to_string(index=False))

    joint_mc = exact_redundancy_joint_mc(repetitions, sample_sizes, rng)
    joint_mc.to_csv("step13_exact_redundancy_joint_test.csv", index=False)
    print("\nPart 1, rejection rates with X2 = X1:")
    print(joint_mc.round(2).to_string(index=False))

    rates, structure = run_parts(repetitions, sample_sizes, rng)
    rates.to_csv("step13_rejection_rates.csv", index=False)
    structure.to_csv("step13_correlation_structure.csv", index=False)

    wide = rates.pivot_table(
        index=["Part", "b_rep", "beta_tested", "n", "sigma_eta"],
        columns="Test", values="Rejection (%)")[TESTS]
    print("\nParts 2-3, rejection rate (%) for the tested feature:")
    print(wide.round(1).to_string())
    print("\nCorrelation structure and theoretical power:")
    print(structure.round(3).to_string(index=False))

    plot_results(rates, structure)


# ---------------------------------------------------------------------------
# Verification against Statsmodels
# ---------------------------------------------------------------------------

def check():
    rng = np.random.default_rng(7)
    ok = True

    def report(name, passed, detail=""):
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}")
        return passed

    for part, spec in PARTS.items():
        for s in (1.0, 0.05):
            X, y = generate(part, 120, s, 0.3, rng)
            res = compute_all(X, y, spec["tested"], spec["representing"],
                              spec["group"])
            st = res["_stats"]
            n, j = len(y), spec["tested"] + 1
            D = with_intercept(X)
            full = sm.OLS(y, D).fit()
            restricted = sm.OLS(y, np.delete(D, j, axis=1)).fit()
            rss0, rss1 = restricted.ssr, full.ssr
            ref = {
                "GLRT": n * np.log(rss0 / rss1),
                "Wald": n * (rss0 - rss1) / rss1,
                "Score": n * sm.OLS(restricted.resid, D).fit().rsquared,
                "F": full.compare_f_test(restricted)[0],
                "HC3": sm.OLS(y, D).fit(cov_type="HC3").tvalues[j] ** 2,
                "F_joint": full.compare_f_test(sm.OLS(
                    y, np.delete(D, [g + 1 for g in spec["group"]],
                                 axis=1)).fit())[0],
                "F_marg": sm.OLS(y, with_intercept(
                    X[:, [spec["tested"]]])).fit().tvalues[1] ** 2,
            }
            err = max(abs(st[k] - ref[k]) / max(abs(ref[k]), 1e-12)
                      for k in ref)
            ok &= report(f"{part[:6]} s={s}: 7 statistics vs Statsmodels",
                         err < 1e-7, f"max rel err={err:.1e}")
            ok &= report(f"{part[:6]} s={s}: W >= GLRT >= Score",
                         st["Wald"] >= st["GLRT"] >= st["Score"])
            ok &= report(f"{part[:6]} s={s}: joint-test df = group size",
                         res["q_joint"] == len(spec["group"]))

            # Partial correlation vs t-statistic identity:
            # r^2 = t^2 / (t^2 + df) for the full-model coefficient
            t2 = full.tvalues[j] ** 2
            r_ref = np.sign(full.params[j]) * np.sqrt(
                t2 / (t2 + full.df_resid))
            ok &= report(f"{part[:6]} s={s}: partial corr vs t identity",
                         np.isclose(res["pcorr_given_all_others"], r_ref),
                         f"{res['pcorr_given_all_others']:.4f} vs {r_ref:.4f}")
            ok &= report(f"{part[:6]} s={s}: condition number vs numpy",
                         np.isclose(res["cond_number"], np.linalg.cond(D)))

    # Theoretical power vs a direct simulation of the partial F test
    sim_rng = np.random.default_rng(11)
    for n, s in [(100, 0.5), (500, 0.1)]:
        theory, _ = theoretical_power_F(0.3, s, n)
        reps = 4000
        hits = np.mean([
            compute_all(*generate("Part 2", n, s, 0.3, sim_rng), 1, [0],
                        [0, 1])["p_F"] < ALPHA
            for _ in range(reps)])
        se = np.sqrt(theory * (1 - theory) / reps)
        ok &= report(f"Theoretical F power vs simulation (n={n}, s={s})",
                     abs(hits - theory) < 4 * se,
                     f"theory={theory:.3f} sim={hits:.3f}")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check()
    elif mode == "smoke":
        run_experiment(repetitions=30, sample_sizes=(100,))
    else:
        run_experiment()
