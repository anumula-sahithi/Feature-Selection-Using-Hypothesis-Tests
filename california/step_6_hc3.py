import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.diagnostic import het_breuschpagan, het_white

# ---------------------------------------------------------------
# PART A: type-I error of GLRT vs HC3 Wald in simulation
# ---------------------------------------------------------------
rng = np.random.default_rng(1)
p, reps, alpha = 8, 2000, 0.05
beta = np.array([1.0, 0.5, 0.3, 0, 0, 0, 0, 0])   # features 0-2 real, 3-7 null
rho = 0.5
cov = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
L = np.linalg.cholesky(cov)

def simulate(n, mode):
    X = rng.standard_normal((n, p)) @ L.T
    if mode == "gaussian":
        e = rng.standard_normal(n)
    elif mode == "heavy_tail":
        e = rng.standard_t(3, n)
    elif mode == "hetero":      # CHANGE THIS LINE if your Step 4 used a different form
        e = rng.standard_normal(n) * (0.3 + X[:, 3] ** 2)
    elif mode == "censored":
        e = rng.standard_normal(n)
    y = X @ beta + e
    if mode == "censored":
        y = np.minimum(y, np.quantile(y, 0.90))
    return X, y

def both_pvals(X, y):
    """GLRT and HC3-Wald p-values for every feature, from one full fit."""
    n = len(y)
    Xf = np.column_stack([np.ones(n), X])
    XtX_inv = np.linalg.inv(Xf.T @ Xf)
    b = XtX_inv @ Xf.T @ y
    e = y - Xf @ b
    rss1 = e @ e
    h = np.einsum("ij,jk,ik->i", Xf, XtX_inv, Xf)          # leverages
    w = (e / (1 - h)) ** 2                                  # HC3 weights
    V = XtX_inv @ (Xf.T * w) @ Xf @ XtX_inv
    hc3_p = chi2.sf(b[1:] ** 2 / np.diag(V)[1:], 1)
    glrt_p = np.empty(p)
    for j in range(p):
        Xr = np.delete(Xf, j + 1, axis=1)
        br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
        rr = y - Xr @ br
        glrt_p[j] = chi2.sf(n * np.log((rr @ rr) / rss1), 1)
    return glrt_p, hc3_p

print("PART A: type-I error on null features 3-7 (nominal 0.05)")
for mode in []:
    for n in [100, 500, 2000]:
        G, H = [], []
        for _ in range(reps):
            g, hc = both_pvals(*simulate(n, mode))
            G.append(g); H.append(hc)
        G, H = np.array(G), np.array(H)
        print(f"{mode:11s} n={n:5d}  GLRT {np.round((G[:, 3:] < alpha).mean(0), 3)}"
              f"  HC3 {np.round((H[:, 3:] < alpha).mean(0), 3)}")

# ---------------------------------------------------------------
# PART B: real-data diagnostics
# ---------------------------------------------------------------
df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
X = df[features]
y = df["MedHouseVal"]
Xc = sm.add_constant(X)
fit = sm.OLS(y, Xc).fit()

print("\nPART B1: heteroscedasticity tests on the full model")
bp = het_breuschpagan(fit.resid, Xc)
print(f"Breusch-Pagan LM = {bp[0]:.1f}, p = {bp[1]:.3e}")

# Standardize predictors for the White test's auxiliary regression.
Xs = sm.add_constant((X - X.mean()) / X.std())

try:
    wh = het_white(fit.resid, Xs)
    print(f"White LM = {wh[0]:.1f}, p = {wh[1]:.3e}")
except AssertionError:
    print(
        "White test skipped due to a numerical rank issue; "
        "Breusch-Pagan test already completed."
    )

print("\nPART B2: leverage")
h = fit.get_influence().hat_matrix_diag
print(f"mean leverage = {h.mean():.5f}, max = {h.max():.4f}, "
      f"rows with h > 10*mean: {(h > 10 * h.mean()).sum()}")
top = df.assign(leverage=h).nlargest(10, "leverage")
print(top[["id", "leverage"] + features].to_string(index=False))

print("\nPART B3: HC3 after trimming extreme rows")
keep = np.ones(len(df), dtype=bool)
for c in ["AveOccup", "AveRooms", "AveBedrms", "Population"]:
    keep &= df[c] <= df[c].quantile(0.995)
print(f"rows kept: {keep.sum()} of {len(df)}")
fit_t = sm.OLS(y[keep], sm.add_constant(X[keep])).fit(cov_type="HC3")

print("\nPART B4: geographic cluster-robust (0.5-degree cells)")
cells = (np.floor(df["Latitude"] * 2).astype(int).astype(str) + "_" +
         np.floor(df["Longitude"] * 2).astype(int).astype(str))
groups = pd.factorize(cells)[0]
print(f"number of clusters: {groups.max() + 1}")
fit_c = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": groups})
fit_h = sm.OLS(y, Xc).fit(cov_type="HC3")

tab = pd.DataFrame({
    "classical_t2": fit.tvalues[features] ** 2,
    "HC3": fit_h.tvalues[features] ** 2,
    "HC3_trimmed": fit_t.tvalues[features] ** 2,
    "cluster": fit_c.tvalues[features] ** 2,
})
for c in ["HC3", "HC3_trimmed", "cluster"]:
    tab[c + "_p"] = chi2.sf(tab[c], 1)
pd.set_option("display.width", 250)
print("\nWald statistics (chi-square, 1 df) and p-values by covariance estimator")
print(tab.to_string(float_format=lambda v: f"{v:.4g}"))
tab.to_csv("robust_comparison.csv")