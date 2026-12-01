
import numpy as np
from scipy.stats import chi2

rng = np.random.default_rng(1)

p = 8
reps = 2000
alpha = 0.05

# Features 0, 1, 2 have nonzero coefficients.
# Features 3, 4, 5, 6, 7 are null features.
beta = np.array([1.0, 0.5, 0.3, 0, 0, 0, 0, 0])

rho = 0.5
cov = rho * np.ones((p, p)) + (1 - rho) * np.eye(p)
L = np.linalg.cholesky(cov)


def rss(X, y):
    coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ coefficients
    return residuals @ residuals


def simulate(n, mode):
    X = rng.standard_normal((n, p)) @ L.T

    if mode == "gaussian":
        errors = rng.standard_normal(n)

    elif mode == "heavy_tail":
        errors = rng.standard_t(3, n)

    elif mode == "hetero":
        # Error variance depends on null feature 3
        errors = rng.standard_normal(n) * (
            0.3 + X[:, 3] ** 2
        )

    elif mode == "censored":
        errors = rng.standard_normal(n)

    y = X @ beta + errors

    if mode == "censored":
        # Controlled upper-capping experiment
        cap = np.quantile(y, 0.90)
        y = np.minimum(y, cap)

    return X, y


def glrt_pvalues(X, y):
    n = len(y)
    X_full = np.column_stack([np.ones(n), X])

    rss_full = rss(X_full, y)
    pvalues = []

    for j in range(p):
        # Remove feature j while retaining the intercept
        X_restricted = np.delete(X_full, j + 1, axis=1)
        rss_restricted = rss(X_restricted, y)

        statistic = n * np.log(rss_restricted / rss_full)
        pvalues.append(chi2.sf(statistic, df=1))

    return np.array(pvalues)


modes = ["gaussian", "heavy_tail", "hetero", "censored"]
sample_sizes = [100, 500, 2000]

print("Nominal significance level:", alpha)
print("Repetitions per setting:", reps)
print("Testing null features 3, 4, 5, 6, 7\n")

for mode in modes:
    for n in sample_sizes:
        rejection_counts = np.zeros(5)

        for _ in range(reps):
            X, y = simulate(n, mode)
            pvalues = glrt_pvalues(X, y)

            # Indices 3 onward correspond to the five null features
            rejection_counts += (
                pvalues[3:] < alpha
            )

        type1_rates = rejection_counts / reps

        print(
            f"{mode:11s} n={n:5d} "
            f"Type-I rates={np.round(type1_rates, 3)}"
        )
