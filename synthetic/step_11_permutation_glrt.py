
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2


def generate_data(n, beta, rng):
    p = len(beta)
    X = rng.normal(size=(n, p))
    epsilon = rng.normal(size=n)
    y = X @ beta + epsilon
    return X, y


def permutation_glrt(X, y, feature_idx, B, rng):
    """
    Raw feature-column permutation GLRT.

    Restricted model excludes the tested feature.
    Only the tested predictor column is shuffled.
    """

    n, p = X.shape

    # Restricted design matrix
    Xr = np.delete(X, feature_idx, axis=1)
    Z = np.column_stack([np.ones(n), Xr])

    # QR decomposition
    Q, _ = np.linalg.qr(Z, mode="reduced")

    # Restricted-model residuals
    ry = y - Q @ (Q.T @ y)
    RSS0 = ry @ ry

    # Observed feature residualized against restricted model
    xj = X[:, feature_idx]
    rx = xj - Q @ (Q.T @ xj)

    denominator = rx @ rx
    if denominator < 1e-12:
        raise ValueError("Tested feature is collinear with restricted design")

    improvement = (rx @ ry) ** 2 / denominator
    RSS1 = max(RSS0 - improvement, 1e-14)

    G_obs = n * np.log(RSS0 / RSS1)

    # Asymptotic p-value
    p_asym = chi2.sf(G_obs, 1)

    # Generate shuffled feature columns
    X_perm = np.empty((B, n))
    for b in range(B):
        X_perm[b] = rng.permutation(xj)

    # Residualize every shuffled feature against restricted design
    projection = X_perm @ Q
    X_perm_res = X_perm - projection @ Q.T

    numerator = X_perm_res @ ry
    denominator = np.sum(X_perm_res ** 2, axis=1)

    improvements = numerator ** 2 / denominator
    RSS1_perm = np.maximum(RSS0 - improvements, 1e-14)

    G_perm = n * np.log(RSS0 / RSS1_perm)

    p_perm = (
        1 + np.sum(G_perm >= G_obs)
    ) / (B + 1)

    return G_obs, p_asym, p_perm


def run_experiment(
    repetitions=1000,
    B=999,
    sample_sizes=(100, 200, 500, 1000),
    seed=123
):
    rng = np.random.default_rng(seed)

    configurations = {
        "Strong": np.array([3, 2, -1, 0.5, 0, 0, 0, 0]),
        "Weak": np.array([0.3, 0.2, -0.1, 0.05, 0, 0, 0, 0])
    }

    results = []
    all_null_pvalues = []

    for signal_name, beta in configurations.items():

        null_features = np.where(beta == 0)[0]
        relevant_features = np.where(beta != 0)[0]

        for n in sample_sizes:

            perm_null = []
            asym_null = []
            perm_power = []
            asym_power = []
            # EDITED (Claude, 2026-10-30): per-feature power tracking
            perm_power_by_feature = {j: [] for j in relevant_features}

            for rep in range(repetitions):

                X, y = generate_data(n, beta, rng)

                for j in range(len(beta)):

                    _, p_asym, p_perm = permutation_glrt(
                        X, y, j, B, rng
                    )

                    if j in null_features:
                        perm_null.append(p_perm)
                        asym_null.append(p_asym)
                    else:
                        perm_power.append(p_perm <= 0.05)
                        asym_power.append(p_asym <= 0.05)
                        perm_power_by_feature[j].append(p_perm <= 0.05)

            row = {
                "Signal": signal_name,
                "n": n,
                "Permutation FA (%)":
                    100 * np.mean(np.array(perm_null) <= 0.05),
                "Asymptotic FA (%)":
                    100 * np.mean(np.array(asym_null) <= 0.05),
                "Permutation Power (%)":
                    100 * np.mean(perm_power),
                "Asymptotic Power (%)":
                    100 * np.mean(asym_power)
            }
            # EDITED (Claude, 2026-10-30): pooled power mixes very different
            # effect sizes, so also
            # report permutation power for each relevant feature.
            for j in relevant_features:
                row[f"Perm Power X{j + 1} (beta={beta[j]}) (%)"] = (
                    100 * np.mean(perm_power_by_feature[j])
                )
            results.append(row)

            for pval in perm_null:
                all_null_pvalues.append({
                    "Signal": signal_name,
                    "n": n,
                    "p_value": pval
                })

            print(
                f"Completed {signal_name}, n={n}"
            )

    results_df = pd.DataFrame(results)
    null_df = pd.DataFrame(all_null_pvalues)

    results_df.to_csv(
        "step11_permutation_glrt_results.csv",
        index=False
    )
    null_df.to_csv(
        "step11_null_pvalues.csv",
        index=False
    )

    print("\nSummary:")
    print(results_df.round(3).to_string(index=False))

    # Null p-value histograms
    for signal in configurations:
        for n in sample_sizes:

            vals = null_df[
                (null_df["Signal"] == signal) &
                (null_df["n"] == n)
            ]["p_value"]

            plt.figure(figsize=(6, 4))
            plt.hist(vals, bins=10, range=(0, 1),
                     edgecolor="black")
            plt.axhline(
                len(vals) / 10,
                linestyle="--",
                label="Uniform expected count"
            )
            plt.xlabel("Permutation p-value")
            plt.ylabel("Frequency")
            plt.title(f"Null p-values: {signal}, n={n}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                f"step11_null_{signal}_n{n}.png",
                dpi=200
            )
            plt.close()

    return results_df, null_df


if __name__ == "__main__":

    # EDITED (Claude, 2026-10-30): switched from smoke test to full settings
    # after verify_permutation.py passed.
    # (Smoke test used repetitions=20, B=199, sample_sizes=(100, 200).)
    results, null_pvalues = run_experiment(
        repetitions=1000,
        B=999,
        sample_sizes=(100, 200, 500, 1000)
    )
