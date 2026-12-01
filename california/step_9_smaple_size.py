import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
y, X = df["MedHouseVal"], df[features]
N = len(df)
sizes, reps = [200, 500, 1000, 5000, N], 50

rows = []
for n in sizes:
    for rep in range(1 if n == N else reps):
        idx = np.arange(N) if n == N else rng.choice(N, n, replace=False)
        Xs, ys = sm.add_constant(X.iloc[idx]), y.iloc[idx]
        fits = {"classical": sm.OLS(ys, Xs).fit(),
                "HC3": sm.OLS(ys, Xs).fit(cov_type="HC3")}
        for name, fit in fits.items():
            pv = fit.pvalues[features].values
            bh = multipletests(pv, alpha=0.05, method="fdr_bh")[0]
            bon = multipletests(pv, alpha=0.05, method="bonferroni")[0]
            for i, feat in enumerate(features):
                rows.append({"n": n, "test": name, "feature": feat, "p": pv[i],
                             "reject": pv[i] < 0.05, "BH": bh[i], "Bonferroni": bon[i]})
res = pd.DataFrame(rows)
res.to_csv("sample_size_results.csv", index=False)

pd.set_option("display.width", 250)
for metric in ["reject", "BH", "Bonferroni"]:
    print(f"\nFraction of subsamples selecting each feature: {metric}")
    tab = res.groupby(["test", "feature", "n"])[metric].mean().unstack("n")
    print(tab.round(2).to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, name in zip(axes, ["classical", "HC3"]):
    sub = res[res.test == name].groupby(["feature", "n"])["BH"].mean().unstack("n")
    for feat in features:
        ax.plot(sub.columns, sub.loc[feat], marker="o", label=feat)
    ax.set_xscale("log"); ax.set_title(f"{name}: selected by BH (FDR 5%)")
    ax.set_xlabel("sample size n")
axes[0].set_ylabel("fraction of subsamples")
axes[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("sample_size_selection.png", dpi=150)
print("\nSaved sample_size_results.csv and sample_size_selection.png")