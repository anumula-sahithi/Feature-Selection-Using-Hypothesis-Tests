import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f as f_dist

df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
scenarios = {"Full data": df, "Row 18397 removed": df[df["id"] != 18397]}

rows = []
for scenario, data in scenarios.items():
    data = data.reset_index(drop=True)
    y = data["MedHouseVal"]
    X = sm.add_constant(data[features])
    n, k = len(data), X.shape[1]
    full = sm.OLS(y, X).fit()
    hc3 = sm.OLS(y, X).fit(cov_type="HC3")
    rss1 = full.ssr

    for feat in features:
        reduced = sm.OLS(
            y, sm.add_constant(data[[c for c in features if c != feat]])).fit()
        rss0 = reduced.ssr

        glrt = n * np.log(rss0 / rss1)
        wald = n * (rss0 - rss1) / rss1
        score = n * (1 - rss1 / rss0)
        F = (rss0 - rss1) / (rss1 / (n - k))
        hc3_w = hc3.tvalues[feat] ** 2

        # correctness checks
        assert wald + 1e-8 >= glrt >= score - 1e-8
        assert np.isclose(f_dist.sf(F, 1, n - k), full.pvalues[feat],
                          rtol=1e-6, atol=0)

        rows.append({
            "scenario": scenario, "feature": feat, "n": n,
            "GLRT": glrt, "GLRT_p": chi2.sf(glrt, 1),
            "Wald": wald, "Wald_p": chi2.sf(wald, 1),
            "Score": score, "Score_p": chi2.sf(score, 1),
            "F": F, "F_p": f_dist.sf(F, 1, n - k),
            "HC3": hc3_w, "HC3_p": chi2.sf(hc3_w, 1),
        })

res = pd.DataFrame(rows)
res.to_csv("full_vs_row_removed.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
stat_cols = ["GLRT", "Wald", "Score", "F", "HC3"]
p_cols = [c + "_p" for c in stat_cols]

for scenario in scenarios:
    sub = res[res.scenario == scenario].set_index("feature")
    print(f"\n=== {scenario} (n = {sub['n'].iloc[0]}): statistics ===")
    print(sub[stat_cols].to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"--- {scenario}: p-values ---")
    print(sub[p_cols].to_string(float_format=lambda v: f"{v:.2e}"))

print("\n=== AveOccup and Population, both scenarios (p-values) ===")
focus = res[res.feature.isin(["AveOccup", "Population"])]
print(focus.set_index(["feature", "scenario"])[p_cols]
      .to_string(float_format=lambda v: f"{v:.2e}"))
print("\nSaved full_vs_row_removed.csv")