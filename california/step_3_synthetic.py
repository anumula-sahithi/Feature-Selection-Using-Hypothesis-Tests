
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2
import statsmodels.api as sm

rng = np.random.default_rng(42)

n = 500
p = 8
repetitions = 2000
alpha = 0.05
tested_feature = 2  # Test the third feature

# Generate correlated predictors
correlation = 0.4
cov = np.full((p, p), correlation)
np.fill_diagonal(cov, 1.0)

X = rng.multivariate_normal(
    mean=np.zeros(p),
    cov=cov,
    size=n
)

X_design = sm.add_constant(X, has_constant="add")

# True coefficients for the eight predictors
beta = np.array([1.0, 0.8, 0.0, 0.0, 0.5, 0.0, -0.6, 0.0])

def glrt_pvalue(X_design, y, feature_index):
    """Test one predictor; feature_index is 0-based, excluding intercept."""
    full_fit = sm.OLS(y, X_design).fit()

    # Remove the selected predictor; column 0 is the intercept
    keep = [
        j for j in range(X_design.shape[1])
        if j != feature_index + 1
    ]
    restricted_fit = sm.OLS(y, X_design[:, keep]).fit()

    rss_full = np.sum(full_fit.resid ** 2)
    rss_restricted = np.sum(restricted_fit.resid ** 2)

    statistic = len(y) * np.log(rss_restricted / rss_full)
    pvalue = chi2.sf(statistic, df=1)

    return pvalue

# Experiment A: Null hypothesis is true
# The tested feature has coefficient zero.
null_pvalues = []

for _ in range(repetitions):
    noise = rng.normal(0, 1, n)
    y = X_design @ np.r_[1.0, beta] + noise

    null_pvalues.append(
        glrt_pvalue(X_design, y, tested_feature)
    )

null_pvalues = np.array(null_pvalues)
type1_error = np.mean(null_pvalues < alpha)

# Experiment B: Alternative hypothesis is true
# Give the tested feature a nonzero coefficient.
beta_alt = beta.copy()
beta_alt[tested_feature] = 0.3

alternative_pvalues = []

for _ in range(repetitions):
    noise = rng.normal(0, 1, n)
    y = X_design @ np.r_[1.0, beta_alt] + noise

    alternative_pvalues.append(
        glrt_pvalue(X_design, y, tested_feature)
    )

alternative_pvalues = np.array(alternative_pvalues)
power = np.mean(alternative_pvalues < alpha)

print(f"Repetitions: {repetitions}")
print(f"Significance level: {alpha}")
print(f"Empirical Type-I error: {type1_error:.4f}")
print(f"Empirical power: {power:.4f}")

# Plot null p-values: they should be approximately uniform
plt.figure(figsize=(7, 5))
plt.hist(null_pvalues, bins=20, range=(0, 1),
         edgecolor="black")
plt.axhline(
    repetitions / 20,
    linestyle="--",
    label="Expected count under uniformity"
)
plt.xlabel("GLRT p-value under the null")
plt.ylabel("Count")
plt.title("Synthetic Null Calibration")
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_null_calibration.png", dpi=150)
plt.close()

print("Saved synthetic_null_calibration.png")
