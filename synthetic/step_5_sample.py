
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

# --------------------------------------------------
# 1. Experiment settings
# --------------------------------------------------
np.random.seed(42)

# EDITED (Claude, 2026-10-30): NOTE: step_6_weak.py reuses this seed and
# draw order, so its false-alarm rates match these exactly (shared random
# draws, not an independent replication). See the note in step_6_weak.py.

sample_sizes = [100, 200, 500, 1000]
num_simulations = 1000
alpha = 0.05

true_beta = np.array([3, 2, -1, 0.5, 0, 0, 0, 0])
p = len(true_beta)

test_names = ["GLRT", "Wald", "Score", "F-test"]
results = []


# --------------------------------------------------
# 2. Test one coefficient
# --------------------------------------------------
def test_one_coefficient(X, y, j):
    """
    Test H0: beta_j = 0 against H1: beta_j != 0.

    X: predictors without intercept, shape (n, p)
    y: target vector
    j: zero-based index of the feature

    GLRT, Wald, and Score use asymptotic chi-square
    reference distributions.
    The classical partial F-test uses its exact
    finite-sample reference under Gaussian errors.
    """

    n, p = X.shape
    k = p + 1  # Full model parameters, including intercept

    # Full model: includes every predictor
    X_full = sm.add_constant(X)
    full = sm.OLS(y, X_full).fit()

    # Restricted model: excludes feature j
    X_other = np.delete(X, j, axis=1)
    X_restricted = sm.add_constant(X_other)
    restricted = sm.OLS(y, X_restricted).fit()

    rss1 = full.ssr
    rss0 = restricted.ssr

    # Ratio of restricted to full RSS
    ratio = rss0 / rss1

    # --------------------------------------------------
    # 1. GLRT: likelihood-ratio statistic
    # GLRT = n * log(RSS0 / RSS1)
    # --------------------------------------------------
    glrt_stat = n * np.log(ratio)
    p_glrt = chi2.sf(max(glrt_stat, 0), df=1)

    # --------------------------------------------------
    # 2. Wald: MLE variance formulation
    # Wald = n * (RSS0 - RSS1) / RSS1
    # --------------------------------------------------
    wald_stat = n * (rss0 - rss1) / rss1
    p_wald = chi2.sf(max(wald_stat, 0), df=1)

    # --------------------------------------------------
    # 3. Score: evaluated under the restricted model
    # Score = n * (RSS0 - RSS1) / RSS0
    # --------------------------------------------------
    xj_resid = sm.OLS(
        X[:, j], X_restricted
    ).fit().resid

    sigma2_0 = rss0 / n

    score_stat = (
        np.dot(xj_resid, restricted.resid) ** 2
        / (sigma2_0 * np.dot(xj_resid, xj_resid))
    )

    p_score = chi2.sf(max(score_stat, 0), df=1)

    # --------------------------------------------------
    # 4. Classical partial F-test
    # F = ((RSS0 - RSS1) / 1) / (RSS1 / (n - k))
    # --------------------------------------------------
    f_stat, p_f, _ = full.compare_f_test(restricted)

    return {
        "GLRT": p_glrt,
        "Wald": p_wald,
        "Score": p_score,
        "F-test": p_f
    }


# --------------------------------------------------
# 3. Run simulations for each sample size
# --------------------------------------------------
for n in sample_sizes:
    print(f"Running n={n}...", flush=True)

    false_alarms = {name: 0 for name in test_names}
    detections = {name: 0 for name in test_names}

    for simulation in range(num_simulations):

        # Generate independent standard-normal predictors
        X = np.random.normal(size=(n, p))

        # Generate independent Gaussian noise
        noise = np.random.normal(size=n)

        # Generate target from the known linear model
        y = X @ true_beta + noise

        # Test each feature separately
        for j in range(p):
            pvalues = test_one_coefficient(X, y, j)

            for name in test_names:
                rejected = pvalues[name] < alpha

                if true_beta[j] == 0:
                    # False rejection of a true null
                    false_alarms[name] += int(rejected)
                else:
                    # Correct rejection of a false null
                    detections[name] += int(rejected)

    # --------------------------------------------------
    # 4. Calculate empirical rates
    # --------------------------------------------------
    n_null = np.sum(true_beta == 0)
    n_alt = np.sum(true_beta != 0)

    for name in test_names:
        results.append({
            "n": n,
            "Test": name,
            "False alarm (%)": (
                100 * false_alarms[name]
                / (num_simulations * n_null)
            ),
            "Power (%)": (
                100 * detections[name]
                / (num_simulations * n_alt)
            )
        })


# --------------------------------------------------
# 5. Display and save results
# --------------------------------------------------
results_df = pd.DataFrame(results)

print("\nSimulation results:")
print(results_df.round(2).to_string(index=False))

results_df.to_csv(
    "sample_size_results.csv",
    index=False
)

print("\nSaved results to sample_size_results.csv")
