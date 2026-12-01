
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind


def permutation_test(x, y, B=999, rng=None):
    """Two-sided permutation test using difference in sample means."""

    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(x)
    y = np.asarray(y)

    n, m = len(x), len(y)
    observed = x.mean() - y.mean()

    pooled = np.concatenate([x, y])
    permuted_stats = np.empty(B)

    for b in range(B):
        shuffled = rng.permutation(pooled)
        permuted_stats[b] = (
            shuffled[:n].mean() - shuffled[n:].mean()
        )

    p_value = (
        1 + np.sum(np.abs(permuted_stats) >= abs(observed))
    ) / (B + 1)

    return observed, p_value, permuted_stats


def generate_samples(n, distribution, shift, rng):
    """Generate two samples. shift is applied to the second sample."""

    if distribution == "Gaussian":
        x = rng.normal(0, 1, n)
        y = rng.normal(shift, 1, n)

    elif distribution == "Skewed":
        # Gamma distribution centered to have mean zero
        x = rng.gamma(shape=2, scale=1, size=n) - 2
        y = rng.gamma(shape=2, scale=1, size=n) - 2 + shift

    else:
        raise ValueError("Unknown distribution")

    return x, y


def run_experiment(
    repetitions=1000,
    B=999,
    sample_sizes=(30, 50, 100),
    alpha=0.05,
    seed=42
):
    rng = np.random.default_rng(seed)
    results = []

    for distribution in ["Gaussian", "Skewed"]:
        for n in sample_sizes:

            for setting, shift in [
                ("Null", 0.0),
                ("Alternative", 0.5)
            ]:

                perm_rejections = 0
                t_rejections = 0

                for _ in range(repetitions):

                    x, y = generate_samples(
                        n, distribution, shift, rng
                    )

                    _, p_perm, _ = permutation_test(
                        x, y, B=B, rng=rng
                    )

                    # Welch's two-sample t-test
                    p_t = ttest_ind(
                        x, y, equal_var=False
                    ).pvalue

                    perm_rejections += (p_perm <= alpha)
                    t_rejections += (p_t <= alpha)

                results.append({
                    "Distribution": distribution,
                    "n_per_group": n,
                    "Setting": setting,
                    "Permutation rejection (%)":
                        100 * perm_rejections / repetitions,
                    "Welch t-test rejection (%)":
                        100 * t_rejections / repetitions
                })

                print(
                    distribution, n, setting,
                    "completed"
                )

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        "step10_two_sample_results.csv", index=False
    )

    print("\nResults:")
    print(results_df.round(3).to_string(index=False))

    return results_df


if __name__ == "__main__":

    results = run_experiment(
        repetitions=1000,
        B=999
    )

    # Plot type-I error and power
    for distribution in results["Distribution"].unique():

        subset = results[
            results["Distribution"] == distribution
        ]

        for setting in ["Null", "Alternative"]:

            plot_data = subset[
                subset["Setting"] == setting
            ]

            plt.figure(figsize=(7, 4))

            plt.plot(
                plot_data["n_per_group"],
                plot_data["Permutation rejection (%)"],
                marker="o",
                label="Permutation"
            )

            plt.plot(
                plot_data["n_per_group"],
                plot_data["Welch t-test rejection (%)"],
                marker="s",
                label="Welch t-test"
            )

            if setting == "Null":
                plt.axhline(
                    5, linestyle="--", label="Nominal 5%"
                )

            plt.xlabel("Sample size per group")
            plt.ylabel("Rejection rate (%)")
            plt.title(f"{distribution}: {setting}")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                f"step10_{distribution}_{setting}.png",
                dpi=200
            )
            plt.close()
