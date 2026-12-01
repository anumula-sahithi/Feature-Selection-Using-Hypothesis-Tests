
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f

# Load the same synthetic dataset
df = pd.read_csv("synthetic_regression.csv")

features = [f"X{i}" for i in range(1, 9)]
y = df["Y"]
n = len(df)

# Fit the full regression model
X_full = sm.add_constant(df[features])
model = sm.OLS(y, X_full).fit()

rss_full = np.sum(model.resid ** 2)
sigma2_hat = rss_full / model.df_resid

results = []

for feature in features:
    reduced_features = [x for x in features if x != feature]

    # Fit reduced model
    X_reduced = sm.add_constant(df[reduced_features])
    reduced_model = sm.OLS(y, X_reduced).fit()
    rss_reduced = np.sum(reduced_model.resid ** 2)

    # 1. GLRT
    lr_stat = n * np.log(rss_reduced / rss_full)
    glrt_p = chi2.sf(lr_stat, 1)

    # 2. Wald test
    # EDITED (Claude, 2026-10-30): previously (beta / se)**2 with the
    # Statsmodels SE, which uses RSS1/(n-k). That is the squared t-statistic
    # (= partial F), not the MLE Wald statistic. Now uses the MLE variance
    # RSS1/n, giving W = n * (RSS0 - RSS1) / RSS1.
    wald_stat = n * (rss_reduced - rss_full) / rss_full
    wald_p = chi2.sf(wald_stat, 1)

    # 3. Score test for a single coefficient
    # Score test under the null model
    score_stat = n * (rss_reduced - rss_full) / rss_reduced
    score_p = chi2.sf(score_stat, df=1) 
    # 4. Classical partial F test
    f_stat = (
        (rss_reduced - rss_full)
        / (rss_full / model.df_resid)
    )
    f_p = f.sf(f_stat, 1, model.df_resid)

    # EDITED (Claude, 2026-10-30): consistency checks.
    # With x = RSS0/RSS1 >= 1:  x - 1 >= log(x) >= 1 - 1/x, so W >= G >= S.
    # For one coefficient, the partial F equals the squared OLS t-statistic.
    t_squared = (model.params[feature] / model.bse[feature]) ** 2
    assert wald_stat >= lr_stat >= score_stat, feature
    assert np.isclose(f_stat, t_squared, rtol=1e-8), feature

    results.append({
        "Feature": feature,
        # EDITED (Claude, 2026-10-30): also save the statistics, not only
        # p-values, so the ordering W >= G >= S is visible in the CSV.
        "Wald stat": wald_stat,
        "GLRT stat": lr_stat,
        "Score stat": score_stat,
        "F stat": f_stat,
        "t^2 (OLS)": t_squared,
        "GLRT p": glrt_p,
        "Wald p": wald_p,
        "Score p": score_p,
        "F-test p": f_p
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False, float_format=lambda x: f"{x:.6g}"))

results_df.to_csv("test_comparison.csv", index=False)
print("\nSaved results to test_comparison.csv")
# EDITED (Claude, 2026-10-30)
print("Checks passed: W >= GLRT >= Score and F = t^2 for every feature")
