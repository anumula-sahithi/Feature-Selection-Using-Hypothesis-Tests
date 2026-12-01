
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2

# Load the dataset
df = pd.read_csv("synthetic_regression.csv")

features = [f"X{i}" for i in range(1, 9)]
y = df["Y"]

# Fit the full model
X_full = sm.add_constant(df[features])
full_model = sm.OLS(y, X_full).fit()

n = len(df)
rss_full = np.sum(full_model.resid ** 2)

results = []

# Test each feature individually
for feature in features:
    reduced_features = [
        f for f in features if f != feature
    ]

    X_reduced = sm.add_constant(df[reduced_features])
    reduced_model = sm.OLS(y, X_reduced).fit()

    rss_reduced = np.sum(reduced_model.resid ** 2)

    # Likelihood-ratio statistic
    lr_stat = n * np.log(rss_reduced / rss_full)

    # Asymptotic p-value
    p_value = chi2.sf(lr_stat, df=1)

    results.append({
        "Feature": feature,
        "True coefficient": (
            full_model.params[feature]
            if feature in full_model.params.index
            else np.nan
        ),
        "LR statistic": lr_stat,
        "p-value": p_value,
        "Reject at 5%": p_value < 0.05
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))
