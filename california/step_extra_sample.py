import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(4)
df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
y, X = df["MedHouseVal"], df[features]
pos = int(np.flatnonzero(df["id"].to_numpy() == 18397)[0])
others = np.delete(np.arange(len(df)), pos)
n, reps = 5000, 200

rows = []
for has_row in [True, False]:
    for rep in range(reps):
        idx = rng.choice(others, n - 1 if has_row else n, replace=False)
        if has_row:
            idx = np.append(idx, pos)
        Xs, ys = sm.add_constant(X.iloc[idx]), y.iloc[idx]
        fits = {"classical": sm.OLS(ys, Xs).fit(),
                "HC3": sm.OLS(ys, Xs).fit(cov_type="HC3")}
        for name, fit in fits.items():
            bh = multipletests(fit.pvalues[features].values, alpha=0.05,
                               method="fdr_bh")[0]
            for i, f in enumerate(features):
                rows.append({"has_row": has_row, "rep": rep, "test": name,
                             "feature": f, "BH": bh[i]})
res = pd.DataFrame(rows)
sel = res[res.feature.isin(["AveOccup", "Population"])]
print(sel.groupby(["test", "feature", "has_row"])["BH"].mean()
         .unstack("has_row").round(3))