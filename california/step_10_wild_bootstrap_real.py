
# ADDED (Claude, 2026-10-30): Step 10 (California Housing), real-data
# restricted wild-bootstrap HC3 test, with and without row id 18397.
#
# Questions:
#   1. Does the wild-bootstrap HC3 p-value agree with the asymptotic HC3
#      p-value (chi-square, 1 df) on the real data?
#   2. Is the "HC3 makes AveOccup and Population nonsignificant" result
#      driven by row 18397 (AveOccup = 503, leverage 0.926)?
#   3. How stable is the bootstrap p-value across seeds and B? (The earlier
#      AveOccup value 0.814 has no script behind it; this run reports the
#      seed-to-seed spread so any single value can be put in context.)
#
# Method: the same restricted Rademacher wild bootstrap as synthetic Step 12b
# (validated there), computed through Frisch-Waugh-Lovell so no refit is
# needed per draw. fwl_statistics is imported from synthetic Step 12.
#   restricted fit (without X_j):  Yhat_0, e_0
#   Y*_i = Yhat_0,i + a_i e_0,i w_i,   w_i = +-1 with probability 1/2
#   "raw": a_i = 1;  "leverage_adjusted": a_i = 1 / sqrt(1 - h_Z,i)
#   p = (1 + #{T*_b >= T_obs}) / (B + 1)
# Signs are drawn in chunks from rng.random, so the p-value does not depend
# on the chunk size (checked below).
#
# Also saves the final comparison table per scenario and feature: GLRT, Wald,
# Score, partial F, asymptotic HC3, cluster-robust (0.5-degree cells, as in
# step_6_hc3.py), and both wild-bootstrap p-values, plus how much of the HC3
# variance the single largest row contributes.
#
# Usage (run from anywhere):
#   python3 step_10_wild_bootstrap_real.py check   # correctness checks, ~1 min
#   python3 step_10_wild_bootstrap_real.py smoke   # B=199, one seed, 2 features
#   python3 step_10_wild_bootstrap_real.py         # full run, ~20-40 min

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f as f_dist

HERE = os.path.dirname(os.path.abspath(__file__))
# EDITED (Claude, 2026-12-01): repository layout puts synthetic/ next to california/.
sys.path.insert(0, os.path.join(HERE, "..", "synthetic"))
from step_12_freeman_lane import fwl_statistics  # noqa: E402

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
TARGET = "MedHouseVal"
SUSPECT_ID = 18397
FOCUS = ["AveOccup", "Population"]

SEEDS = (2026, 2027, 2028)
B_VALUES = (999, 9999)
CHUNK = 200
ALPHA = 0.05


def load_scenarios():
    df = pd.read_csv(os.path.join(HERE, "train.csv"))
    return {
        "Full data": df.reset_index(drop=True),
        "Row 18397 removed": df[df["id"] != SUSPECT_ID].reset_index(drop=True),
    }


def restricted_pieces(X, y, j):
    """QR of the restricted design Z = [1, X without column j]."""
    n = len(y)
    Z = np.column_stack([np.ones(n), np.delete(X, j, axis=1)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    hZ = np.sum(Q ** 2, axis=1)
    e0 = y - Q @ (Q.T @ y)
    rx = X[:, j] - Q @ (Q.T @ X[:, j])
    return Q, hZ, e0, rx


def bootstrap_statistics(Q, hZ, rx, u, signs):
    """T* for a (m, n) block of signs; u is the scaled restricted residual."""
    v = signs * u
    # Y* = Yhat_0 + v; residualizing on Z removes Yhat_0, so only v remains.
    v -= (v @ Q) @ Q.T
    _, T_star = fwl_statistics(v, rx, hZ)
    return T_star


def wild_bootstrap_pvalues(X, y, j, B, seed, chunk=CHUNK):
    Q, hZ, e0, rx = restricted_pieces(X, y, j)
    _, T_obs = fwl_statistics(e0, rx, hZ)
    scaled = {"raw": e0, "leverage_adjusted": e0 / np.sqrt(1 - hZ)}
    exceed = dict.fromkeys(scaled, 0)

    rng = np.random.default_rng(seed)
    done = 0
    while done < B:
        m = min(chunk, B - done)
        signs = np.where(rng.random((m, len(y))) < 0.5, -1.0, 1.0)
        for name, u in scaled.items():
            T_star = bootstrap_statistics(Q, hZ, rx, u, signs)
            exceed[name] += int(np.sum(T_star >= T_obs))
        done += m

    return float(T_obs), {k: (1 + c) / (B + 1) for k, c in exceed.items()}


def classical_and_hc3(X, y, j, ids):
    """Five classical/HC3 statistics plus the largest single HC3 contribution."""
    n, k = len(y), X.shape[1] + 1
    Q, hZ, e0, rx = restricted_pieces(X, y, j)
    G, T_hc3 = fwl_statistics(e0, rx, hZ)

    sxx, sxy = rx @ rx, rx @ e0
    rss0 = e0 @ e0
    rss1 = rss0 - sxy ** 2 / sxx
    x = rss0 / rss1
    wald, score, F = n * (x - 1), n * (1 - 1 / x), (n - k) * (x - 1)

    # Share of the HC3 variance numerator owed to each row.
    e = e0 - (sxy / sxx) * rx
    h = hZ + rx ** 2 / sxx
    terms = (e / (1 - h)) ** 2 * rx ** 2
    top = int(np.argmax(terms))

    return {
        "GLRT": G, "GLRT_p": chi2.sf(G, 1),
        "Wald": wald, "Wald_p": chi2.sf(wald, 1),
        "Score": score, "Score_p": chi2.sf(score, 1),
        "F": F, "F_p": f_dist.sf(F, 1, n - k),
        "HC3": float(T_hc3), "HC3_p": chi2.sf(T_hc3, 1),
        "hc3_top_row_id": int(ids[top]),
        "hc3_top_row_share": terms[top] / terms.sum(),
        "hc3_top_row_leverage": h[top],
    }


def cluster_pvalues(data):
    cells = (np.floor(data["Latitude"] * 2).astype(int).astype(str) + "_" +
             np.floor(data["Longitude"] * 2).astype(int).astype(str))
    groups = pd.factorize(cells)[0]
    fit = sm.OLS(data[TARGET], sm.add_constant(data[FEATURES])).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    t2 = fit.tvalues[FEATURES] ** 2
    return pd.Series(chi2.sf(t2, 1), index=t2.index)


# ---------------------------------------------------------------
# Checks
# ---------------------------------------------------------------
def run_checks():
    failures = []

    def check(name, ok):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)
        if not ok:
            failures.append(name)

    scenarios = load_scenarios()
    old = None
    old_path = os.path.join(HERE, "full_vs_row_removed.csv")
    if os.path.exists(old_path):
        old = pd.read_csv(old_path).set_index(["scenario", "feature"])

    # 1-3: observed statistics against statsmodels and the saved CSV.
    for scenario, data in scenarios.items():
        X, y = data[FEATURES].to_numpy(float), data[TARGET].to_numpy(float)
        Xc = sm.add_constant(data[FEATURES])
        hc3 = sm.OLS(data[TARGET], Xc).fit(cov_type="HC3")
        ours = {f: classical_and_hc3(X, y, j, data["id"].to_numpy())
                for j, f in enumerate(FEATURES)}

        check(f"{scenario}: FWL HC3 equals statsmodels HC3 t^2 (all features)",
              all(np.isclose(ours[f]["HC3"], hc3.tvalues[f] ** 2, rtol=1e-6)
                  for f in FEATURES))

        reduced = sm.OLS(data[TARGET], sm.add_constant(
            data[[c for c in FEATURES if c != "AveOccup"]])).fit()
        _, _, e0, _ = restricted_pieces(X, y, FEATURES.index("AveOccup"))
        check(f"{scenario}: restricted residuals equal the reduced-model fit",
              np.allclose(e0, reduced.resid.to_numpy(), atol=1e-8))

        if old is not None:
            check(f"{scenario}: GLRT/Wald/Score/F/HC3 match full_vs_row_removed.csv",
                  all(np.isclose(ours[f][s], old.loc[(scenario, f), s], rtol=1e-6)
                      for f in FEATURES
                      for s in ["GLRT", "Wald", "Score", "F", "HC3"]))

    # 4: bootstrap statistics against explicit statsmodels refits on Y*.
    rng = np.random.default_rng(0)
    full = scenarios["Full data"]
    sub = full.iloc[rng.choice(len(full), 400, replace=False)].reset_index(drop=True)
    Xs, ys = sub[FEATURES].to_numpy(float), sub[TARGET].to_numpy(float)
    ok = True
    for feat in FOCUS:
        j = FEATURES.index(feat)
        Q, hZ, e0, rx = restricted_pieces(Xs, ys, j)
        yhat0 = ys - e0
        signs = np.where(rng.random((3, len(ys))) < 0.5, -1.0, 1.0)
        for u in [e0, e0 / np.sqrt(1 - hZ)]:
            T_star = bootstrap_statistics(Q, hZ, rx, u, signs)
            for b in range(3):
                refit = sm.OLS(yhat0 + signs[b] * u,
                               sm.add_constant(Xs)).fit(cov_type="HC3")
                ok &= np.isclose(T_star[b], refit.tvalues[j + 1] ** 2, rtol=1e-6)
    check("bootstrap T* equals explicit HC3 refits on Y* (both scalings)", ok)

    # 5: chunk size does not change the p-values.
    Xf, yf = full[FEATURES].to_numpy(float), full[TARGET].to_numpy(float)
    j = FEATURES.index("AveOccup")
    _, p_small = wild_bootstrap_pvalues(Xf, yf, j, B=99, seed=1, chunk=37)
    _, p_whole = wild_bootstrap_pvalues(Xf, yf, j, B=99, seed=1, chunk=99)
    check("p-values identical for chunk sizes 37 and 99", p_small == p_whole)

    # 6: p-values lie on the attainable grid.
    check("p-values lie in [1/(B+1), 1] on the 1/(B+1) grid",
          all(1 / 100 <= p <= 1 and np.isclose(p * 100, round(p * 100))
              for p in p_small.values()))

    print("\nALL CHECKS PASSED" if not failures
          else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return not failures


# ---------------------------------------------------------------
# Main run
# ---------------------------------------------------------------
def run(seeds, b_values, features, save):
    scenarios = load_scenarios()
    boot_rows, comp_rows = [], []

    for scenario, data in scenarios.items():
        X, y = data[FEATURES].to_numpy(float), data[TARGET].to_numpy(float)
        ids = data["id"].to_numpy()
        cl_p = cluster_pvalues(data)
        print(f"\n=== {scenario}: n = {len(y)} ===", flush=True)

        for feat in features:
            j = FEATURES.index(feat)
            stats = classical_and_hc3(X, y, j, ids)

            for B in b_values:
                for seed in seeds:
                    T_obs, p = wild_bootstrap_pvalues(X, y, j, B, seed)
                    for method, pv in p.items():
                        boot_rows.append({
                            "scenario": scenario, "feature": feat, "B": B,
                            "seed": seed, "method": method, "HC3": T_obs,
                            "p_boot": pv,
                            "mc_se": np.sqrt(pv * (1 - pv) / B),
                        })
                    print(f"  {feat:10s} B={B:5d} seed={seed}  "
                          f"raw p={p['raw']:.4f}  "
                          f"adj p={p['leverage_adjusted']:.4f}", flush=True)

            final = [r for r in boot_rows if r["scenario"] == scenario
                     and r["feature"] == feat and r["B"] == max(b_values)]
            summary = {}
            for method in ["raw", "leverage_adjusted"]:
                ps = [r["p_boot"] for r in final if r["method"] == method]
                summary[f"wild_{method}_p"] = float(np.median(ps))
                summary[f"wild_{method}_p_min"] = min(ps)
                summary[f"wild_{method}_p_max"] = max(ps)

            comp_rows.append({"scenario": scenario, "feature": feat,
                              "n": len(y), **stats,
                              "cluster_p": cl_p[feat], **summary})

    boot = pd.DataFrame(boot_rows)
    comp = pd.DataFrame(comp_rows)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    p_cols = ["F_p", "HC3_p", "wild_raw_p", "wild_leverage_adjusted_p",
              "cluster_p"]
    print(f"\n=== p-values (wild = median over seeds at B={max(b_values)}) ===")
    print(comp.set_index(["feature", "scenario"]).sort_index()[p_cols]
          .to_string(float_format=lambda v: f"{v:.3g}"))

    print("\n=== Seed-to-seed range of wild-bootstrap p-values ===")
    rng_tab = (boot.groupby(["feature", "scenario", "method", "B"])["p_boot"]
               .agg(["min", "median", "max"]))
    print(rng_tab.to_string(float_format=lambda v: f"{v:.4f}"))

    print("\n=== Largest single-row share of the HC3 variance numerator ===")
    print(comp.set_index(["feature", "scenario"]).sort_index()[
        ["hc3_top_row_id", "hc3_top_row_share", "hc3_top_row_leverage"]]
        .to_string(float_format=lambda v: f"{v:.3f}"))

    print(f"\n=== Decisions at alpha = {ALPHA} (True = reject H0) ===")
    print((comp.set_index(["feature", "scenario"]).sort_index()[p_cols]
           <= ALPHA).to_string())

    if save:
        boot.to_csv(os.path.join(HERE, "step10_wild_bootstrap_runs.csv"),
                    index=False)
        comp.to_csv(os.path.join(HERE, "step10_final_comparison.csv"),
                    index=False)
        print("\nSaved step10_wild_bootstrap_runs.csv, "
              "step10_final_comparison.csv")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        sys.exit(0 if run_checks() else 1)
    elif mode == "smoke":
        run(seeds=SEEDS[:1], b_values=(199,), features=FOCUS, save=False)
    else:
        run(seeds=SEEDS, b_values=B_VALUES, features=FEATURES, save=True)
