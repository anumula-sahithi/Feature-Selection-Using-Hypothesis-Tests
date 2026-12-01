
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

np.random.seed(42)

# EDITED (Claude, 2026-10-30): NOTE on interpreting the false-alarm column.
# This script uses the same seed (42) and the same draw order as
# step_5_sample.py, so X and the noise are identical in both scripts.
# For a null feature j, every statistic depends only on RSS0/RSS1, and both
# are computed from y residualized on the other predictors; the signal part
# X_{-j} beta_{-j} lies in that span and is removed. The null statistics
# therefore depend only on the noise, not on beta, so the false-alarm rates
# here equal those in sample_size_results.csv exactly. They are the SAME
# random draws, not an independent replication. Only the power column
# differs between the strong- and weak-signal experiments.

sample_sizes = [100, 200, 500, 1000]
num_simulations = 1000
alpha = 0.05

# Weak signals
true_beta = np.array([0.3, 0.2, -0.1, 0.05, 0, 0, 0, 0])
p = len(true_beta)

test_names = ["GLRT", "Wald", "Score", "F-test"]
results = []


def test_one_coefficient(X, y, j):
    n, p = X.shape

    # Full model: includes all features and an intercept
    X_full = sm.add_constant(X)
    full = sm.OLS(y, X_full).fit()

    # Restricted model: excludes feature j
    X_reduced = np.delete(X, j, axis=1)
    X_reduced = sm.add_constant(X_reduced)
    restricted = sm.OLS(y, X_reduced).fit()

    rss1 = np.sum(full.resid ** 2)
    rss0 = np.sum(restricted.resid ** 2)

    # Protect against tiny numerical discrepancies
    rss1 = max(rss1, np.finfo(float).tiny)
    rss0 = max(rss0, rss1)

    ratio = rss0 / rss1

    # 1. Generalized likelihood ratio test (asymptotic chi-square)
    lr_stat = n * np.log(ratio)
    p_glrt = chi2.sf(max(lr_stat, 0.0), df=1)

    # 2. Wald test using the MLE of noise variance: RSS1 / n
    wald_stat = n * (ratio - 1)
    p_wald = chi2.sf(max(wald_stat, 0.0), df=1)

    # 3. Score test using the restricted-model MLE variance: RSS0 / n
    xj = X[:, j]
    X_other = sm.add_constant(np.delete(X, j, axis=1))
    xj_resid = sm.OLS(xj, X_other).fit().resid

    score_numerator = np.dot(xj_resid, restricted.resid) ** 2
    score_denominator = (rss0 / n) * np.dot(xj_resid, xj_resid)

    if score_denominator <= 0:
        score_stat = 0.0
    else:
        score_stat = score_numerator / score_denominator

    p_score = chi2.sf(max(score_stat, 0.0), df=1)

    # 4. Classical partial F-test
    _, p_f, _ = full.compare_f_test(restricted)

    return {
        "GLRT": p_glrt,
        "Wald": p_wald,
        "Score": p_score,
        "F-test": p_f
    }


for n in sample_sizes:
    print(f"Running n={n}...", flush=True)

    false_alarms = {name: 0 for name in test_names}
    detections = {name: 0 for name in test_names}

    for _ in range(num_simulations):
        # Independent standard-normal features
        X = np.random.normal(size=(n, p))

        # Gaussian observation noise
        noise = np.random.normal(size=n)

        # Generate synthetic response
        y = X @ true_beta + noise

        # Test every feature
        for j in range(p):
            pvalues = test_one_coefficient(X, y, j)
            rejected = {
                name: pvalues[name] < alpha
                for name in test_names
            }

            for name in test_names:
                if true_beta[j] == 0:
                    false_alarms[name] += int(rejected[name])
                else:
                    detections[name] += int(rejected[name])

    # Average over 4 null features and 4 non-null features
    for name in test_names:
        results.append({
            "n": n,
            "Test": name,
            "False alarm (%)":
                100 * false_alarms[name] / (num_simulations * 4),
            "Power (%)":
                100 * detections[name] / (num_simulations * 4)
        })

df = pd.DataFrame(results)

print("\nWeak-signal results:")
print(df.round(2).to_string(index=False))

df.to_csv("weak_signal_results.csv", index=False)
print("\nSaved weak_signal_results.csv")
