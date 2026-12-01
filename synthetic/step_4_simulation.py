
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f

rng = np.random.default_rng(42)

# Experiment settings
n = 500
p = 8
repetitions = 1000
alpha = 0.05

true_beta = np.array([3, 2, -1, 0.5, 0, 0, 0, 0])
features = [f"X{i}" for i in range(1, p + 1)]

# Store whether each test rejects each feature
tests = ["GLRT", "Wald", "Score", "F-test"]
rejections = {
    test: np.zeros((repetitions, p), dtype=bool)
    for test in tests
}

for rep in range(repetitions):
    # Generate a fresh dataset
    X = rng.normal(size=(n, p))
    noise = rng.normal(size=n)
    y = X @ true_beta + noise

    X_df = pd.DataFrame(X, columns=features)
    X_full = sm.add_constant(X_df)
    full = sm.OLS(y, X_full).fit()

    rss_full = np.sum(full.resid ** 2)
    df_resid = full.df_resid
    sigma2_hat = rss_full / df_resid

    for j, feature in enumerate(features):
        reduced_features = [
            name for name in features if name != feature
        ]

        X_reduced = sm.add_constant(X_df[reduced_features])
        reduced = sm.OLS(y, X_reduced).fit()
        rss_reduced = np.sum(reduced.resid ** 2)

        # GLRT
        lr = n * np.log(rss_reduced / rss_full)
        p_glrt = chi2.sf(lr, 1)

        # Wald
        # EDITED (Claude, 2026-10-30): previously (beta / se)**2 with the
        # Statsmodels SE (RSS1/(n-k)), i.e. the squared t-statistic = F.
        # Now the MLE Wald statistic W = n * (RSS0 - RSS1) / RSS1.
        # Seed and data generation are unchanged, so the random draws are
        # identical to the original run; only the Wald column can change.
        wald = n * (rss_reduced - rss_full) / rss_full
        p_wald = chi2.sf(wald, 1)

        # Score: evaluated under the reduced (null) model
        score = n * (rss_reduced - rss_full) / rss_reduced
        p_score = chi2.sf(score, 1)

        # Exact classical partial F test
        f_stat = (
            (rss_reduced - rss_full) / (rss_full / df_resid)
        )
        p_f = f.sf(f_stat, 1, df_resid)

        pvalues = [p_glrt, p_wald, p_score, p_f]

        for test, pvalue in zip(tests, pvalues):
            rejections[test][rep, j] = pvalue < alpha

# Summarize results
rows = []

for test in tests:
    decisions = rejections[test]

    # Average rejection rates over true null and alternative features
    false_alarm = decisions[:, 4:].mean()
    power = decisions[:, :4].mean()

    rows.append({
        "Test": test,
        "False-alarm rate": false_alarm,
        "Power": power
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

summary.to_csv("simulation_summary.csv", index=False)
print("\nSaved results to simulation_summary.csv")
