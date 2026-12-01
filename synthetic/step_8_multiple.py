
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

np.random.seed(42)

sample_sizes = [100, 200, 500, 1000]
num_simulations = 1000
alpha = 0.05

true_beta = np.array([3, 2, -1, 0.5, 0, 0, 0, 0])
p = len(true_beta)

results = []

for n in sample_sizes:
    print(f"Running n={n}...", flush=True)

    counts = {
        "Uncorrected": {"false": 0, "true": 0},
        "Bonferroni": {"false": 0, "true": 0},
        "Benjamini-Hochberg": {"false": 0, "true": 0}
    }

    total_null = 0
    total_nonnull = 0

    for _ in range(num_simulations):
        X = np.random.normal(size=(n, p))
        noise = np.random.normal(size=n)
        y = X @ true_beta + noise

        model = sm.OLS(y, sm.add_constant(X)).fit()

        # Two-sided p-values for the eight slopes
        pvalues = model.pvalues[1:]

        rejected_uncorrected = pvalues < alpha

        rejected_bonf = multipletests(
            pvalues, alpha=alpha, method="bonferroni"
        )[0]

        rejected_bh = multipletests(
            pvalues, alpha=alpha, method="fdr_bh"
        )[0]

        decisions = {
            "Uncorrected": rejected_uncorrected,
            "Bonferroni": rejected_bonf,
            "Benjamini-Hochberg": rejected_bh
        }

        null_mask = true_beta == 0
        nonnull_mask = true_beta != 0

        for method, rejected in decisions.items():
            counts[method]["false"] += np.sum(
                rejected[null_mask]
            )
            counts[method]["true"] += np.sum(
                rejected[nonnull_mask]
            )

        total_null += np.sum(null_mask)
        total_nonnull += np.sum(nonnull_mask)

    for method in counts:
        results.append({
            "n": n,
            "Method": method,
            "Null-feature rejection rate (%)":
                100 * counts[method]["false"] / total_null,
            "Power (%)":
                100 * counts[method]["true"] / total_nonnull
        })

df = pd.DataFrame(results)

print("\nMultiple-testing results:")
print(df.round(2).to_string(index=False))

df.to_csv("multiple_testing_results.csv", index=False)
print("\nSaved multiple_testing_results.csv")
