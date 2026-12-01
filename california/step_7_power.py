import numpy as np
import pandas as pd
from scipy.stats import chi2, kstest

rng = np.random.default_rng(2)
p, reps, alpha, J = 8, 2000, 0.05, 3          # J = tested feature
rho = 0.5
cov = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
L = np.linalg.cholesky(cov)

def simulate(n, effect):
    """Gaussian errors, same design as before; only beta[J] changes."""
    X = rng.standard_normal((n, p)) @ L.T
    beta = np.array([1.0, 0.5, 0.3, 0, 0, 0, 0, 0])
    beta[J] = effect
    return X, X @ beta + rng.standard_normal(n)

def glrt_hc3_p(X, y, j):
    n = len(y)
    Xf = np.column_stack([np.ones(n), X])
    XtX_inv = np.linalg.inv(Xf.T @ Xf)
    b = XtX_inv @ Xf.T @ y
    e = y - Xf @ b
    rss1 = e @ e
    h = np.einsum("ij,jk,ik->i", Xf, XtX_inv, Xf)
    w = (e / (1 - h)) ** 2
    V = XtX_inv @ (Xf.T * w) @ Xf @ XtX_inv
    hc3 = chi2.sf(b[j + 1] ** 2 / V[j + 1, j + 1], 1)
    Xr = np.delete(Xf, j + 1, axis=1)
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    rr = y - Xr @ br
    glrt = chi2.sf(n * np.log((rr @ rr) / rss1), 1)
    return glrt, hc3

# Part 1: KS calibration diagnostic under the null (effect = 0)
print("PART 1: KS test of null p-values vs Uniform(0,1), Gaussian errors")
for n in [100, 500, 2000]:
    P = np.array([glrt_hc3_p(*simulate(n, 0.0), J) for _ in range(reps)])
    for name, col in [("GLRT", 0), ("HC3", 1)]:
        ks = kstest(P[:, col], "uniform")
        print(f"  n={n:5d} {name:5s} KS stat={ks.statistic:.4f}  p={ks.pvalue:.3f}  "
              f"type-I={np.mean(P[:, col] < alpha):.3f}")

# Part 2: power curves
print("\nPART 2: power at alpha = 0.05 (Gaussian errors, tested feature 3)")
rows = []
for n in [200, 500, 2000]:
    for effect in [0.02, 0.05, 0.1, 0.3]:
        P = np.array([glrt_hc3_p(*simulate(n, effect), J) for _ in range(reps)])
        rows.append({"n": n, "effect": effect,
                     "power_GLRT": np.mean(P[:, 0] < alpha),
                     "power_HC3": np.mean(P[:, 1] < alpha)})
power = pd.DataFrame(rows)
print(power.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
power.to_csv("power_curve.csv", index=False)