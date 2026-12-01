import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
y, X = df["MedHouseVal"], df[features]

cells = (np.floor(df["Latitude"] * 2).astype(int).astype(str) + "_" +
         np.floor(df["Longitude"] * 2).astype(int).astype(str))
groups = pd.factorize(cells)[0]

h = sm.OLS(y, sm.add_constant(X)).fit().get_influence().hat_matrix_diag
top5 = np.argsort(h)[-5:]

trim = np.ones(len(df), dtype=bool)
for c in ["AveOccup", "AveRooms", "AveBedrms", "Population"]:
    trim &= (df[c] <= df[c].quantile(0.995)).to_numpy()

not_row = (df["id"] != 18397).to_numpy()
not_top5 = np.ones(len(df), dtype=bool); not_top5[top5] = False

scenarios = {
    "full data": np.ones(len(df), dtype=bool),
    "drop row 18397 only": not_row,
    "drop top-5 leverage rows": not_top5,
    "trimmed (99.5th pct)": trim,
}

for name, mask in scenarios.items():
    print(f"\n=== {name}: n = {mask.sum()} ===", flush=True)

    Xs = sm.add_constant(X.loc[mask])
    ys = y.loc[mask]
    g = groups[mask]

    classical = sm.OLS(ys, Xs).fit()
    hc3 = sm.OLS(ys, Xs).fit(cov_type="HC3")

    clus = sm.OLS(ys, Xs).fit(
        cov_type="cluster",
        cov_kwds={"groups": g}
    )

    clus_t = sm.OLS(ys, Xs).fit(
        cov_type="cluster",
        cov_kwds={"groups": g},
        use_t=True
    )

    out = pd.DataFrame({
        "classical_stat": classical.tvalues[features] ** 2,
        "HC3_stat": hc3.tvalues[features] ** 2,
        "cluster_stat": clus.tvalues[features] ** 2,
        "classical_p": classical.pvalues[features],
        "HC3_p": hc3.pvalues[features],
        "cluster_p": clus.pvalues[features],
        "cluster_t_p": clus_t.pvalues[features],
    })

    print(out.to_string(float_format=lambda v: f"{v:.4g}"),
          flush=True)

    filename = (
        "influence_" + name.replace(" ", "_")
        .replace("(", "").replace(")", "")
        + "_" + str(int(mask.sum())) + ".csv"
    )
    out.to_csv(filename)
    print(f"Saved: {filename}", flush=True)

print("\nAll four scenarios completed!", flush=True)
