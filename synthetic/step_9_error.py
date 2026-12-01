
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

methods = ["Uncorrected", "Bonferroni", "Benjamini-Hochberg"]
results = []

null_mask = true_beta == 0
nonnull_mask = true_beta != 0

for n in sample_sizes:
    print(f"Running n={n}...", flush=True)

    metrics = {
        method: {
            "fwer": 0,
            "fdp_sum": 0.0,
            "power_sum": 0.0
        }
        for method in methods
    }

    for _ in range(num_simulations):
        # Generate synthetic regression data
        X = np.random.normal(size=(n, p))
        noise = np.random.normal(size=n)
        y = X @ true_beta + noise

        # Fit the full regression model
        model = sm.OLS(y, sm.add_constant(X)).fit()
        pvalues = model.pvalues[1:]

        # Obtain feature-selection decisions
        decisions = {
            "Uncorrected": pvalues < alpha,

            "Bonferroni": multipletests(
                pvalues,
                alpha=alpha,
                method="bonferroni"
            )[0],

            "Benjamini-Hochberg": multipletests(
                pvalues,
                alpha=alpha,
                method="fdr_bh"
            )[0]
        }

        for method, rejected in decisions.items():
            # Number of rejected true-null hypotheses
            false_positives = np.sum(rejected & null_mask)

            # Total number of rejected hypotheses
            total_selected = np.sum(rejected)

            # FWER indicator: at least one false positive
            metrics[method]["fwer"] += int(
                false_positives > 0
            )

            # False discovery proportion for this dataset
            fdp = (
                false_positives / total_selected
                if total_selected > 0
                else 0.0
            )
            metrics[method]["fdp_sum"] += fdp

            # Power among the four truly nonzero features
            detected = np.sum(rejected & nonnull_mask)
            power = detected / np.sum(nonnull_mask)

            metrics[method]["power_sum"] += power

    # Average the metrics across simulation repetitions
    for method in methods:
        results.append({
            "n": n,
            "Method": method,
            "FWER (%)": (
                100 * metrics[method]["fwer"]
                / num_simulations
            ),
            "FDR (%)": (
                100 * metrics[method]["fdp_sum"]
                / num_simulations
            ),
            "Power (%)": (
                100 * metrics[method]["power_sum"]
                / num_simulations
            )
        })

df = pd.DataFrame(results)

print("\nEmpirical error-control results:")
print(df.round(2).to_string(index=False))

df.to_csv("error_metrics_results.csv", index=False)
print("\nSaved error_metrics_results.csv")
