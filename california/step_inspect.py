import numpy as np
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
names = ["const"] + features
X = sm.add_constant(df[features]).to_numpy()
y = df["MedHouseVal"].to_numpy()
n, k = X.shape

# one fit, everything in closed form
XtX_inv = np.linalg.inv(X.T @ X)
beta = XtX_inv @ X.T @ y
e = y - X @ beta
h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)            # leverage
s2 = e @ e / (n - k)
se = np.sqrt(s2 * np.diag(XtX_inv))                     # full-model standard errors

# externally studentized residuals
s2_i = ((n - k) * s2 - e ** 2 / (1 - h)) / (n - k - 1)
df["leverage"] = h
df["stud_resid"] = e / np.sqrt(s2_i * (1 - h))

# exact leave-one-out change in every coefficient, all rows at once:
# beta_(i) - beta = -(X'X)^-1 x_i e_i / (1 - h_i)
loo_change = -(X @ XtX_inv) * (e / (1 - h))[:, None]
for name in ["AveOccup", "Population"]:
    j = names.index(name)
    df["dSE_" + name] = loo_change[:, j] / se[j]        # change in full-model SE units

# correctness check against one real refit without row 18397
i0 = int(np.flatnonzero(df["id"].to_numpy() == 18397)[0])
keep = np.arange(n) != i0
refit = sm.OLS(y[keep], X[keep]).fit().params
assert np.allclose(refit, beta + loo_change[i0], rtol=1e-6, atol=1e-9), "closed form disagrees with refit"
print("Check passed: closed-form leave-one-out equals a real refit for row 18397\n")

pd.set_option("display.width", 250)
fmt = lambda v: f"{v:.4g}"
cols = ["id", "AveOccup", "Population", "AveRooms", "AveBedrms",
        "MedHouseVal", "leverage", "stud_resid"]

print("=== 15 highest-leverage rows ===")
print(df.nlargest(15, "leverage")[cols].to_string(index=False, float_format=fmt))

print("\n=== 10 largest |studentized residuals| ===")
print(df.loc[df["stud_resid"].abs().nlargest(10).index, cols].to_string(index=False, float_format=fmt))
print(f"rows with |studentized residual| > 4: {(df['stud_resid'].abs() > 4).sum()}")

print("\n=== Most frequent Population values ===")
vc = df["Population"].value_counts()
print(vc.head(8).to_string())
print(f"\nRows with Population = {vc.index[0]}:")
print(df[df["Population"] == vc.index[0]][cols].to_string(index=False, float_format=fmt))

for name in ["AveOccup", "Population"]:
    c = "dSE_" + name
    a = df[c].abs()
    print(f"\n=== {name}: 10 largest coefficient changes when one row is dropped "
          f"(in full-model SE units) ===")
    print(df.loc[a.nlargest(10).index, ["id", name, "leverage", "stud_resid", c]]
            .to_string(index=False, float_format=fmt))
    print(f"rows changing the coefficient by > 0.1 SE: {(a > 0.1).sum()}, "
          f"> 0.5 SE: {(a > 0.5).sum()}, > 1 SE: {(a > 1).sum()}")

df[["id", "leverage", "stud_resid", "dSE_AveOccup", "dSE_Population"]].to_csv(
    "influence_all_rows.csv", index=False)
print("\nSaved influence_all_rows.csv")