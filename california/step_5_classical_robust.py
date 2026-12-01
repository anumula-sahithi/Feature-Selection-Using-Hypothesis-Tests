import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f

df = pd.read_csv("train.csv")
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]
y = df["MedHouseVal"]
X = df[features]
n = len(y)

X_full = sm.add_constant(X)
full = sm.OLS(y, X_full).fit()
hc3 = sm.OLS(y, X_full).fit(cov_type="HC3")   # same coefficients, robust covariance
k = X_full.shape[1]                            # 8 predictors + intercept = 9
rss1 = full.ssr

results = []
for feature in features:
    restricted = sm.OLS(y, sm.add_constant(X.drop(columns=feature))).fit()
    rss0 = restricted.ssr

    # Classical statistics (MLE variance, sigma^2_hat = RSS / n)
    lr = n * np.log(rss0 / rss1)
    wald = n * (rss0 - rss1) / rss1
    score = n * (1 - rss1 / rss0)
    # Cross-check: score = n * R^2 of restricted residuals regressed on full X
    score_aux = n * sm.OLS(restricted.resid, X_full).fit().rsquared
    assert abs(score - score_aux) < 1e-6 * max(1.0, score)

    f_stat = (rss0 - rss1) / (rss1 / (n - k))

    # HC3 robust Wald for beta_j in the full model
    hc3_wald = hc3.tvalues[feature] ** 2

    # Ordering W >= LR >= LM is exact for these three MLE-based statistics
    assert wald + 1e-8 >= lr >= score - 1e-8

    # F p-value must equal the statsmodels OLS t-test p-value
    assert np.isclose(f.sf(f_stat, 1, n - k), full.pvalues[feature], rtol=1e-6, atol=0)

    results.append({
        "Feature": feature,
        "coef": full.params[feature],
        "GLRT_stat": lr,       "GLRT_p": chi2.sf(lr, 1),
        "Wald_MLE_stat": wald, "Wald_MLE_p": chi2.sf(wald, 1),
        "Score_stat": score,   "Score_p": chi2.sf(score, 1),
        "Partial_F": f_stat,   "Partial_F_p": f.sf(f_stat, 1, n - k),
        "HC3_Wald_stat": hc3_wald, "HC3_Wald_p": chi2.sf(hc3_wald, 1),
    })

result_df = pd.DataFrame(results)
result_df.to_csv("classical_robust_test_results.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
show = result_df.copy()
for c in ["GLRT_p", "Wald_MLE_p", "Score_p", "Partial_F_p", "HC3_Wald_p"]:
    show[c] = show[c].map(lambda v: f"{v:.3e}")
for c in ["coef", "GLRT_stat", "Wald_MLE_stat", "Score_stat", "Partial_F", "HC3_Wald_stat"]:
    show[c] = show[c].map(lambda v: f"{v:.4g}")

print(f"Observations: {n}   Full-model RSS: {rss1:.6f}")
print(show.to_string(index=False))
print("\nSaved classical_robust_test_results.csv")