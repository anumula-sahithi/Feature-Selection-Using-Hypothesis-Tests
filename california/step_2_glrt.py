
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, f

# Load the dataset
df = pd.read_csv("train.csv")

features = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]
target = "MedHouseVal"

X = df[features]
y = df[target]

# Include an intercept in both models
X_full = sm.add_constant(X, has_constant="add")
full_model = sm.OLS(y, X_full).fit()

n = len(y)
k = X_full.shape[1]  # 8 predictors + intercept

results = []

for feature in features:
    # Restricted model: remove the feature being tested
    restricted_features = [col for col in features if col != feature]
    X_restricted = sm.add_constant(
        X[restricted_features], has_constant="add"
    )
    restricted_model = sm.OLS(y, X_restricted).fit()

    rss_full = np.sum(full_model.resid ** 2)
    rss_restricted = np.sum(restricted_model.resid ** 2)

    # Generalized likelihood-ratio statistic
    glrt_stat = n * np.log(rss_restricted / rss_full)
    glrt_p = chi2.sf(glrt_stat, df=1)

    # Classical partial F-test
    f_stat = (
        (rss_restricted - rss_full)
        / (rss_full / (n - k))
    )
    f_p = f.sf(f_stat, 1, n - k)

    results.append({
        "Feature": feature,
        "RSS_restricted": rss_restricted,
        "RSS_full": rss_full,
        "GLRT_statistic": glrt_stat,
        "GLRT_p_value": glrt_p,
        "F_statistic": f_stat,
        "F_p_value": f_p
    })

results_df = pd.DataFrame(results)
results_df["GLRT_p_value"] = results_df["GLRT_p_value"].map(
    lambda p: f"{p:.6e}"
)
results_df["F_p_value"] = results_df["F_p_value"].map(
    lambda p: f"{p:.6e}"
)

print(results_df.to_string(index=False))
