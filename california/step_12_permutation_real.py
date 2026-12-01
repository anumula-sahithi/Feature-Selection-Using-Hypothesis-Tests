
# ADDED (Claude, 2026-11-24): Step 12 (California Housing), real-data
# permutation testing and sensitivity checks. No existing script is modified.
#
# Part A (guide Step 3.4): permutation vs asymptotic p-values on the real
#   data, across all 8 features and several sample sizes. Random subsamples
#   (without replacement) of the cleaned data (row id 18397 removed). For
#   every subsample and feature:
#     asymptotic GLRT (chi-square), exact partial F,
#     raw-shuffle GLRT, Freedman-Lane GLRT,            (permutation)
#     asymptotic HC3, raw-shuffle HC3, Freedman-Lane HC3,
#     wild-bootstrap HC3 (raw and leverage-adjusted).  (bootstrap)
#   The permutation and bootstrap code is imported unchanged from synthetic
#   Steps 12 and 12b (checked there against Statsmodels refits).
# Part B (guide 6b.3): how the Freedman-Lane p-value stabilises as B grows,
#   on one fixed subsample. The B permutations are nested (the first B of
#   one set of B_max), so the curve shows a single estimate converging.
# Part C: sensitivity of the full-sample decisions to the data-cleaning rule:
#   full data, row 18397 removed, top-5 leverage rows removed, trimmed at the
#   99.5th percentile (same rules as step_8_influence.py), and row 18397
#   removed plus all rows at the target cap (MedHouseVal >= 5.0).
#   Tests: GLRT, partial F, HC3 and cluster-robust (0.5-degree cells).
#
# Usage (run from anywhere):
#   python3 step_12_permutation_real.py check   # correctness checks, ~1 min
#   python3 step_12_permutation_real.py smoke   # 5 subsamples, B=199, nothing saved
#   python3 step_12_permutation_real.py         # full run, roughly 5-15 min

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# EDITED (Claude, 2026-12-01): repository layout puts synthetic/ next to california/.
sys.path.insert(0, os.path.join(HERE, "..", "synthetic"))
from step_12_freeman_lane import fwl_statistics, permutation_tests  # noqa: E402
from step_12b_wild_bootstrap import wild_bootstrap_hc3              # noqa: E402
from step_10_wild_bootstrap_real import (                           # noqa: E402
    FEATURES, TARGET, SUSPECT_ID, classical_and_hc3, cluster_pvalues,
)

ALPHA = 0.05
CAP = 5.0
SIZES = (100, 500, 2000)
N_SUBSAMPLES = 200
B = 999
B_GRID = (99, 199, 499, 999, 1999, 4999, 9999)
B_CURVE_N = 200
SEEDS = {"subsample": 2031, "perm": 2032, "wild": 2033, "curve": 2034}

# Methods shown in the plots (all are saved to CSV).
PLOT_METHODS = ["Asymptotic GLRT", "Freedman-Lane GLRT", "Asymptotic HC3",
                "Freedman-Lane HC3", "Wild-bootstrap HC3 (raw)"]
COMPARE = [("Freedman-Lane GLRT", "Asymptotic GLRT"),
           ("Raw-shuffle GLRT", "Asymptotic GLRT"),
           ("Wild-bootstrap HC3 (raw)", "Asymptotic HC3"),
           ("Freedman-Lane HC3", "Asymptotic HC3")]


def load_data():
    df = pd.read_csv(os.path.join(HERE, "train.csv"))
    clean = df[df["id"] != SUSPECT_ID].reset_index(drop=True)
    return df, clean


def arrays(data):
    return (data[FEATURES].to_numpy(float), data[TARGET].to_numpy(float),
            data["id"].to_numpy())


def all_pvalues(X, y, ids, j, B, rng_perm, rng_wild):
    """Every p-value for H0: beta_j = 0 on one dataset."""
    p = permutation_tests(X, y, j, B, rng_perm)
    p.update(wild_bootstrap_hc3(X, y, j, B, rng_wild))
    p["Exact F"] = classical_and_hc3(X, y, j, ids)["F_p"]
    return p


def draw_subsamples(n_rows, sizes, count, rng):
    return {n: [rng.choice(n_rows, n, replace=False) for _ in range(count)]
            for n in sizes}


def fl_glrt_null(X, y, j, perm):
    """Observed GLRT and its Freedman-Lane permutation values (one per row of perm)."""
    n = len(y)
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)

    def residualize(A):
        return A - (A @ Q) @ Q.T

    ry, rx = residualize(y), residualize(X[:, j])
    G_obs, _ = fwl_statistics(ry, rx, hZ)
    G_fl, _ = fwl_statistics(residualize(ry[perm]), rx, hZ)
    return float(G_obs), G_fl


def p_curve(G_obs, G_null, b_grid):
    return {b: (1 + int(np.sum(G_null[:b] >= G_obs))) / (b + 1) for b in b_grid}


def scenarios(df, clean):
    """Data-cleaning rules; the first four follow step_8_influence.py."""
    X = df[FEATURES]
    h = sm.OLS(df[TARGET], sm.add_constant(X)).fit().get_influence().hat_matrix_diag
    top5 = np.ones(len(df), dtype=bool)
    top5[np.argsort(h)[-5:]] = False
    trim = np.ones(len(df), dtype=bool)
    for c in ["AveOccup", "AveRooms", "AveBedrms", "Population"]:
        trim &= (df[c] <= df[c].quantile(0.995)).to_numpy()
    return {
        "Full data": df,
        "Row 18397 removed": clean,
        "Top-5 leverage removed": df[top5],
        "Trimmed 99.5th pct": df[trim],
        "Row 18397 and capped target removed": clean[clean[TARGET] < CAP],
    }


# ---------------------------------------------------------------
# Part C: sensitivity of full-sample decisions
# ---------------------------------------------------------------
def sensitivity_table(df, clean):
    rows = []
    for name, data in scenarios(df, clean).items():
        data = data.reset_index(drop=True)
        X, y, ids = arrays(data)
        cl = cluster_pvalues(data)
        for j, feat in enumerate(FEATURES):
            s = classical_and_hc3(X, y, j, ids)
            rows.append({"scenario": name, "n": len(y), "feature": feat,
                         "GLRT_p": s["GLRT_p"], "F_p": s["F_p"],
                         "HC3_p": s["HC3_p"], "cluster_p": cl[feat]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Checks
# ---------------------------------------------------------------
def run_checks():
    failures = []

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failures.append(name)

    df, clean = load_data()

    # 1: subsamples come from the cleaned data, distinct rows, right size.
    subs = draw_subsamples(len(clean), (100, 2000), 5, np.random.default_rng(0))
    ok = all(len(np.unique(idx)) == n == len(idx) and
             SUSPECT_ID not in clean["id"].to_numpy()[idx]
             for n, lst in subs.items() for idx in lst)
    check("subsamples: distinct rows, correct size, row 18397 absent", ok)

    sub = clean.iloc[subs[100][0]].reset_index(drop=True)
    X, y, ids = arrays(sub)
    full = sm.OLS(y, sm.add_constant(X)).fit()
    hc3 = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")

    # 2: asymptotic p-values agree with Statsmodels / Step 10 helpers.
    ok = True
    for j in range(len(FEATURES)):
        p = permutation_tests(X, y, j, 9, np.random.default_rng(1))
        red = sm.OLS(y, sm.add_constant(np.delete(X, j, axis=1))).fit()
        G = len(y) * np.log(red.ssr / full.ssr)
        ok &= np.isclose(p["Asymptotic GLRT"], classical_and_hc3(X, y, j, ids)["GLRT_p"], rtol=1e-8)
        ok &= np.isclose(p["Asymptotic GLRT"], chi2.sf(G, 1), rtol=1e-6, atol=1e-12)
        ok &= np.isclose(p["Asymptotic HC3"], hc3.pvalues[j + 1], rtol=1e-6)
    check("asymptotic GLRT and HC3 p-values match Statsmodels (n=100, all features)", ok)

    # 3: Freedman-Lane null GLRT equals explicit refits on y* = yhat_0 + P e_0.
    j = FEATURES.index("Population")
    perm = np.argsort(np.random.default_rng(2).random((3, len(y))), axis=1)
    G_obs, G_fl = fl_glrt_null(X, y, j, perm)
    red = sm.OLS(y, sm.add_constant(np.delete(X, j, axis=1))).fit()
    ok = True
    for b in range(3):
        y_star = red.fittedvalues + red.resid[perm[b]]
        rss1 = sm.OLS(y_star, sm.add_constant(X)).fit().ssr
        rss0 = sm.OLS(y_star, sm.add_constant(np.delete(X, j, axis=1))).fit().ssr
        ok &= np.isclose(G_fl[b], len(y) * np.log(rss0 / rss1), rtol=1e-6)
    check("Freedman-Lane null GLRT equals explicit Statsmodels refits", ok)

    # 4: nested p-hat at B=999 equals permutation_tests with the same seed.
    ok = True
    for j in range(len(FEATURES)):
        perm = np.argsort(np.random.default_rng(3).random((1999, len(y))), axis=1)
        curve = p_curve(*fl_glrt_null(X, y, j, perm), (999, 1999))
        ref = permutation_tests(X, y, j, 999, np.random.default_rng(3))
        ok &= curve[999] == ref["Freedman-Lane GLRT"]
        ok &= all(np.isclose(p * (b + 1), round(p * (b + 1))) for b, p in curve.items())
    check("nested p-hat(B=999) equals permutation_tests; values on the 1/(B+1) grid", ok)

    # 5: wild-bootstrap p-values on the grid.
    w = wild_bootstrap_hc3(X, y, 0, 99, np.random.default_rng(4))
    check("wild-bootstrap p-values lie on the 1/(B+1) grid",
          all(np.isclose(v * 100, round(v * 100)) for v in w.values()))

    # 6: sensitivity scenarios reproduce step_8_influence.py outputs.
    sens = sensitivity_table(df, clean).set_index(["scenario", "feature"])
    files = {"Full data": "influence_full_data_37137.csv",
             "Row 18397 removed": "influence_drop_row_18397_only_37136.csv",
             "Top-5 leverage removed": "influence_drop_top-5_leverage_rows_37132.csv",
             "Trimmed 99.5th pct": "influence_trimmed_99.5th_pct_36446.csv"}
    for name, f in files.items():
        old = pd.read_csv(os.path.join(HERE, f), index_col=0)
        ok = all(np.isclose(sens.loc[(name, feat), a], old.loc[feat, b], rtol=1e-6, atol=1e-300)
                 for feat in FEATURES
                 for a, b in [("F_p", "classical_p"), ("HC3_p", "HC3_p"),
                              ("cluster_p", "cluster_p")])
        check(f"{name}: F, HC3, cluster p-values match {f}", ok)

    # 7: capped-target scenario.
    capped = int((clean[TARGET] >= CAP).sum())
    n_cap = sens.loc[("Row 18397 and capped target removed", "MedInc"), "n"]
    check(f"capped scenario drops {capped} rows ({capped / len(clean):.2%}) "
          f"and keeps n = {n_cap}", n_cap == len(clean) - capped and capped > 0)

    print("\nALL CHECKS PASSED" if not failures
          else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return not failures


# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------
FEATURE_COLORS = dict(zip(FEATURES, plt.get_cmap("tab10").colors[:8]))
METHOD_STYLE = {
    "Asymptotic GLRT": ("tab:blue", "-", "o"),
    "Freedman-Lane GLRT": ("tab:blue", "--", "s"),
    "Asymptotic HC3": ("tab:orange", "-", "o"),
    "Freedman-Lane HC3": ("tab:orange", "--", "s"),
    "Wild-bootstrap HC3 (raw)": ("tab:green", ":", "^"),
}


def plot_scatter(pv, sizes, B, path):
    pairs = [("Freedman-Lane GLRT", "Asymptotic GLRT"),
             ("Wild-bootstrap HC3 (raw)", "Asymptotic HC3")]
    floor = 1 / (B + 1)
    fig, axes = plt.subplots(len(sizes), 2, figsize=(11, 4.2 * len(sizes)),
                             squeeze=False)
    wide = pv.pivot_table(index=["n", "rep", "feature"], columns="method",
                          values="p").reset_index()
    for r, n in enumerate(sizes):
        d = wide[wide.n == n]
        for c, (perm_m, asym_m) in enumerate(pairs):
            ax = axes[r, c]
            for feat in FEATURES:
                s = d[d.feature == feat]
                ax.scatter(np.clip(s[asym_m], floor / 10, 1), s[perm_m], s=9,
                           alpha=0.55, color=FEATURE_COLORS[feat], label=feat)
            ax.plot([floor / 10, 1], [floor / 10, 1], "k--", lw=1)
            ax.axhline(ALPHA, color="grey", lw=0.6)
            ax.axvline(ALPHA, color="grey", lw=0.6)
            ax.axhline(floor, color="grey", lw=0.6, ls=":")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(floor / 10, 1.05); ax.set_ylim(floor / 2, 1.05)
            ax.set_xlabel(f"{asym_m} p-value"); ax.set_ylabel(f"{perm_m} p-value")
            ax.set_title(f"n = {n}: {perm_m} vs {asym_m}", fontsize=10)
    axes[0, 1].legend(fontsize=7, markerscale=1.5, loc="lower right")
    fig.suptitle("California (row 18397 removed): resampling vs asymptotic p-values "
                 f"over {pv.rep.nunique()} subsamples per n\n"
                 f"(dotted line: smallest attainable resampling p = 1/(B+1), B = {B}; "
                 "x-values below it are clipped)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_selection(rates, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    for ax, feat in zip(axes.flat, FEATURES):
        d = rates[rates.feature == feat]
        for m in PLOT_METHODS:
            col, ls, mk = METHOD_STYLE[m]
            s = d[d.method == m].sort_values("n")
            ax.plot(s.n, 100 * s.selection_rate, color=col, ls=ls, marker=mk,
                    lw=2, ms=6, label=m)
        ax.axhline(100 * ALPHA, color="grey", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_title(feat); ax.set_ylim(-3, 103)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Subsample size n")
    for ax in axes[:, 0]:
        ax.set_ylabel("Selected (% of subsamples)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Selection rate by feature and method, California subsamples "
                 f"(row 18397 removed, alpha = {ALPHA})", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_curve(curve, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for ax, feat in zip(axes.flat, FEATURES):
        d = curve[curve.feature == feat].sort_values("B")
        p_final = d.p_hat.iloc[-1]
        se = 2 * np.sqrt(p_final * (1 - p_final) / d.B)
        ax.fill_between(d.B, np.maximum(p_final - se, 1e-5), p_final + se,
                        color="tab:blue", alpha=0.15, label="final p ± 2 MC SE")
        ax.plot(d.B, d.p_hat, "o-", color="tab:blue", label="Freedman-Lane p-hat")
        ax.plot(d.B, 1 / (d.B + 1), ":", color="grey", label="floor 1/(B+1)")
        ax.axhline(d.p_asymptotic.iloc[0], color="tab:red", ls="--", lw=1,
                   label="asymptotic GLRT p")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(feat)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Number of permutations B")
    for ax in axes[:, 0]:
        ax.set_ylabel("p-value")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Stability of the permutation p-value as B grows "
                 f"(one subsample, n = {B_CURVE_N}, nested permutations)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------
# Main run
# ---------------------------------------------------------------
def run(sizes, n_subsamples, B, b_grid, save):
    df, clean = load_data()
    rng_sub = np.random.default_rng(SEEDS["subsample"])
    rng_perm = np.random.default_rng(SEEDS["perm"])
    rng_wild = np.random.default_rng(SEEDS["wild"])
    subs = draw_subsamples(len(clean), sizes, n_subsamples, rng_sub)

    # Part A
    records = []
    for n in sizes:
        print(f"\n=== Part A: n = {n}, {n_subsamples} subsamples, B = {B} ===", flush=True)
        for rep, idx in enumerate(subs[n]):
            X, y, ids = arrays(clean.iloc[idx])
            for j, feat in enumerate(FEATURES):
                for m, p in all_pvalues(X, y, ids, j, B, rng_perm, rng_wild).items():
                    records.append({"n": n, "rep": rep, "feature": feat,
                                    "method": m, "p": p})
            if (rep + 1) % max(1, n_subsamples // 5) == 0:
                print(f"  {rep + 1}/{n_subsamples} subsamples done", flush=True)
    pv = pd.DataFrame(records)

    rates = (pv.assign(selected=pv.p <= ALPHA)
             .groupby(["n", "feature", "method"])["selected"].mean()
             .rename("selection_rate").reset_index())
    wide = pv.pivot_table(index=["n", "rep", "feature"], columns="method",
                          values="p").reset_index()
    agree = []
    for (n, feat), d in wide.groupby(["n", "feature"]):
        for a, b in COMPARE:
            agree.append({"n": n, "feature": feat, "resampling": a, "asymptotic": b,
                          "median_abs_diff": float(np.median(np.abs(d[a] - d[b]))),
                          "decision_disagreement": float(np.mean((d[a] <= ALPHA) != (d[b] <= ALPHA)))})
    agree = pd.DataFrame(agree)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    order = ["Asymptotic GLRT", "Exact F", "Raw-shuffle GLRT", "Freedman-Lane GLRT",
             "Asymptotic HC3", "Raw-shuffle HC3", "Freedman-Lane HC3",
             "Wild-bootstrap HC3 (raw)", "Wild-bootstrap HC3 (leverage-adjusted)"]
    for n in sizes:
        t = rates[rates.n == n].pivot(index="feature", columns="method",
                                      values="selection_rate")[order]
        print(f"\n--- Selection rate (% of subsamples with p <= {ALPHA}), n = {n} ---")
        print((100 * t).round(1).to_string())
    print("\n--- Resampling vs asymptotic: share of subsamples where the decision differs (%) ---")
    print((100 * agree.pivot_table(index=["feature"], columns=["n", "resampling"],
                                   values="decision_disagreement")).round(1).to_string())

    # Part B
    print(f"\n=== Part B: p-hat vs B on one subsample of n = {B_CURVE_N} ===", flush=True)
    rng_c = np.random.default_rng(SEEDS["curve"])
    idx = rng_c.choice(len(clean), B_CURVE_N, replace=False)
    X, y, ids = arrays(clean.iloc[idx])
    perm = np.argsort(rng_c.random((max(b_grid), len(y))), axis=1)
    curve = []
    for j, feat in enumerate(FEATURES):
        G_obs, G_null = fl_glrt_null(X, y, j, perm)
        p_asym = classical_and_hc3(X, y, j, ids)["GLRT_p"]
        for b, p in p_curve(G_obs, G_null, b_grid).items():
            curve.append({"feature": feat, "B": b, "p_hat": p,
                          "mc_se": np.sqrt(p * (1 - p) / b), "p_asymptotic": p_asym})
    curve = pd.DataFrame(curve)
    print(curve.pivot(index="feature", columns="B", values="p_hat")
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("asymptotic GLRT p:", curve.groupby("feature").p_asymptotic.first()
          .to_string(float_format=lambda v: f"{v:.4g}").replace("\n", " | "))

    # Part C
    print("\n=== Part C: full-sample decisions under each cleaning rule ===", flush=True)
    sens = sensitivity_table(df, clean)
    for col in ["F_p", "HC3_p", "cluster_p"]:
        print(f"\n--- {col} ---")
        print(sens.pivot(index="feature", columns="scenario", values=col)
              [list(scenarios(df, clean))].to_string(float_format=lambda v: f"{v:.3g}"))
    print("\nn per scenario:", sens.groupby("scenario", sort=False).n.first().to_dict())
    print(f"Bonferroni threshold for 8 features: {ALPHA / 8:.5f}")

    if save:
        out = {"step12r_subsample_pvalues.csv": pv,
               "step12r_selection_rates.csv": rates,
               "step12r_agreement.csv": agree,
               "step12r_phat_vs_B.csv": curve,
               "step12r_sensitivity.csv": sens}
        for name, table in out.items():
            table.to_csv(os.path.join(HERE, name), index=False)
        plot_scatter(pv, sizes, B, os.path.join(HERE, "step12r_perm_vs_asymptotic.png"))
        plot_selection(rates, os.path.join(HERE, "step12r_selection_rates.png"))
        plot_curve(curve, os.path.join(HERE, "step12r_phat_vs_B.png"))
        print("\nSaved " + ", ".join(out) + ", step12r_perm_vs_asymptotic.png, "
              "step12r_selection_rates.png, step12r_phat_vs_B.png")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        sys.exit(0 if run_checks() else 1)
    elif mode == "smoke":
        run(sizes=(100, 500), n_subsamples=5, B=199, b_grid=(99, 199, 499, 999), save=False)
    else:
        run(sizes=SIZES, n_subsamples=N_SUBSAMPLES, B=B, b_grid=B_GRID, save=True)
