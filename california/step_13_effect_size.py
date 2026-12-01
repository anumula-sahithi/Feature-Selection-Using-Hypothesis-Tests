
# ADDED (Claude, 2026-11-24): Step 13 (California Housing), effect sizes
# under each data-cleaning rule. No existing script is modified.
#
# Question: Population becomes statistically significant under some cleaning
# rules (Step 12, Part C). Is that a meaningful contribution or just a tiny
# effect made detectable by n ~ 35,000? Effect sizes are reported for all 8
# features so Population can be compared with the others.
#
# Per scenario (the five rules of step_12_permutation_real.py) and feature:
#   coef               OLS coefficient
#   se_classical, se_hc3, se_cluster (0.5-degree cells, as in step_6_hc3.py)
#   ci95 (HC3 and cluster), normal approximation
#   std_coef           coef * sd(X_j) / sd(y): change in y, in SDs of y,
#                      for a 1-SD change in X_j with the others held fixed
#   effect_1sd         coef * sd(X_j): change in MedHouseVal (units of
#                      $100,000) for a 1-SD change in X_j
#   partial_r2         (RSS0 - RSS1) / RSS0: share of the variance left
#                      unexplained by the other 7 features that X_j explains
#   delta_r2           R2_full - R2_without_j = (RSS0 - RSS1) / TSS
#
# Usage (run from anywhere):
#   python3 step_13_effect_size.py check   # correctness checks, < 1 min
#   python3 step_13_effect_size.py         # full run, < 1 min

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from step_12_permutation_real import load_data, scenarios  # noqa: E402
from step_10_wild_bootstrap_real import FEATURES, TARGET    # noqa: E402

Z95 = norm.ppf(0.975)


def cluster_groups(data):
    cells = (np.floor(data["Latitude"] * 2).astype(int).astype(str) + "_" +
             np.floor(data["Longitude"] * 2).astype(int).astype(str))
    return pd.factorize(cells)[0]


def effect_sizes(data, name):
    data = data.reset_index(drop=True)
    y = data[TARGET]
    Xc = sm.add_constant(data[FEATURES])
    full = sm.OLS(y, Xc).fit()
    hc3 = sm.OLS(y, Xc).fit(cov_type="HC3")
    cl = sm.OLS(y, Xc).fit(cov_type="cluster",
                           cov_kwds={"groups": cluster_groups(data)})
    tss = float(((y - y.mean()) ** 2).sum())
    sd_y = y.std()

    rows = []
    for feat in FEATURES:
        reduced = sm.OLS(y, sm.add_constant(
            data[[c for c in FEATURES if c != feat]])).fit()
        b, sd_x = full.params[feat], data[feat].std()
        drop = reduced.ssr - full.ssr
        rows.append({
            "scenario": name, "n": len(y), "feature": feat,
            "coef": b,
            "se_classical": full.bse[feat], "se_hc3": hc3.bse[feat],
            "se_cluster": cl.bse[feat],
            "ci95_hc3_low": b - Z95 * hc3.bse[feat], "ci95_hc3_high": b + Z95 * hc3.bse[feat],
            "ci95_cluster_low": b - Z95 * cl.bse[feat], "ci95_cluster_high": b + Z95 * cl.bse[feat],
            "p_hc3": hc3.pvalues[feat], "p_cluster": cl.pvalues[feat],
            "sd_x": sd_x, "std_coef": b * sd_x / sd_y, "effect_1sd": b * sd_x,
            "partial_r2": drop / reduced.ssr, "delta_r2": drop / tss,
            "r2_full": full.rsquared,
        })
    return rows


def run_all():
    df, clean = load_data()
    rows = []
    for name, data in scenarios(df, clean).items():
        rows += effect_sizes(data, name)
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

    res = run_all()
    sens = pd.read_csv(os.path.join(HERE, "step12r_sensitivity.csv"))
    m = res.merge(sens, on=["scenario", "feature", "n"])
    check("every scenario/feature matched to step12r_sensitivity.csv",
          len(m) == len(res) == 40)

    # HC3 and cluster p-values reproduce Step 12, Part C.
    check("HC3 p-values match step12r_sensitivity.csv",
          np.allclose(m.p_hc3, m.HC3_p, rtol=1e-6, atol=1e-300))
    check("cluster p-values match step12r_sensitivity.csv",
          np.allclose(m.p_cluster, m.cluster_p, rtol=1e-6, atol=1e-300))

    # Partial R^2 identity: partial_r2 = t^2 / (t^2 + df_resid), classical t.
    t2 = (res.coef / res.se_classical) ** 2
    df_resid = res.n - len(FEATURES) - 1
    check("partial R^2 equals t^2 / (t^2 + df) for every row",
          np.allclose(res.partial_r2, t2 / (t2 + df_resid), rtol=1e-8))

    # Standardized coefficient equals the coefficient from standardized data.
    df, clean = load_data()
    z = (clean[FEATURES + [TARGET]] - clean[FEATURES + [TARGET]].mean()) / clean[FEATURES + [TARGET]].std()
    zfit = sm.OLS(z[TARGET], sm.add_constant(z[FEATURES])).fit()
    sub = res[res.scenario == "Row 18397 removed"].set_index("feature")
    check("std_coef equals OLS on standardized data (row 18397 removed)",
          np.allclose(sub.loc[FEATURES, "std_coef"], zfit.params[FEATURES], rtol=1e-8))

    # delta R^2 equals the drop in Statsmodels R^2 when the feature is removed.
    y = clean[TARGET]
    r2_full = sm.OLS(y, sm.add_constant(clean[FEATURES])).fit().rsquared
    r2_red = sm.OLS(y, sm.add_constant(clean[[c for c in FEATURES if c != "Population"]])).fit().rsquared
    check("delta R^2 (Population, row 18397 removed) equals R^2 drop from Statsmodels",
          np.isclose(sub.loc["Population", "delta_r2"], r2_full - r2_red, rtol=1e-8))

    print("\nALL CHECKS PASSED" if not failures
          else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    return not failures


# ---------------------------------------------------------------
# Main run
# ---------------------------------------------------------------
def run():
    res = run_all()
    order = list(dict.fromkeys(res.scenario))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    pop = res[res.feature == "Population"].set_index("scenario").loc[order]
    print("=== Population under each cleaning rule ===")
    print(pop[["n", "coef", "se_hc3", "se_cluster", "ci95_cluster_low", "ci95_cluster_high",
               "p_hc3", "p_cluster", "std_coef", "effect_1sd", "partial_r2", "delta_r2"]]
          .to_string(float_format=lambda v: f"{v:.4g}"))

    for col, label in [("std_coef", "Standardized coefficient"),
                       ("partial_r2", "Partial R^2"),
                       ("delta_r2", "Change in R^2 when the feature is removed")]:
        print(f"\n=== {label}, all features ===")
        print(res.pivot(index="feature", columns="scenario", values=col)[order]
              .to_string(float_format=lambda v: f"{v:.3g}"))

    print("\n=== Model R^2 per scenario ===")
    print(res.groupby("scenario", sort=False).r2_full.first().to_string(
        float_format=lambda v: f"{v:.4f}"))

    out = os.path.join(HERE, "step13_effect_sizes.csv")
    res.to_csv(out, index=False)
    print(f"\nSaved {os.path.basename(out)}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        sys.exit(0 if run_checks() else 1)
    else:
        run()
