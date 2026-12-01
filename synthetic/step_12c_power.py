
# ADDED (Claude, 2026-10-30): Step 12c, power experiment.
# Steps 11, 12, 12b and their outputs are not modified.
#
# Same design as Step 12 / 12b (scenarios, n = 50 and 200, 1000 repetitions,
# B = 999, alpha = 0.05, noise SD 0.3 + X3^2 in heteroscedastic scenarios),
# but the tested coefficient is non-zero:
#   H0: beta_3 = 0   vs   H1: beta_3 = 0.2   (weak)
#                          H1: beta_3 = 0.5   (moderate; run in the same job
#                                              in case 0.2 has very low power)
#   beta = [3, 2, beta_3, 0.5, 0, 0, 0, 0]
#
# Paired design: in every repetition ONE dataset is generated and every
# method is applied to it. The implementations are imported unchanged from
# Step 12 (permutation_tests) and Step 12b (wild_bootstrap_hc3).
#
# Methods in the primary comparison (size controlled in Steps 12/12b):
#   homoscedastic:   Asymptotic HC3, Wild-bootstrap HC3, Permutation GLRT
#   heteroscedastic: Asymptotic HC3, Wild-bootstrap HC3
# All methods are still computed and saved in step12_power_details.csv,
# flagged with "Primary comparison" = False where size was not controlled.
# Power of a method whose size is inflated is not a meaningful comparison.
#
# Built-in check: with beta_3 = 0 and Step 12b's seeds (123, 456), this
# script must reproduce step12b_null_pvalues.csv exactly
# ("python step_12c_power.py check").

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from step_12_freeman_lane import (
    generate_data, permutation_tests, TESTED_FEATURE, SCENARIOS,
)
from step_12b_wild_bootstrap import wild_bootstrap_hc3

EFFECTS = (0.2, 0.5)

# Display name -> name returned by permutation_tests / wild_bootstrap_hc3
METHODS = {
    "Asymptotic HC3": "Asymptotic HC3",
    "Wild-bootstrap HC3 (leverage-adjusted)":
        "Wild-bootstrap HC3 (leverage-adjusted)",
    "Wild-bootstrap HC3 (raw)": "Wild-bootstrap HC3 (raw)",
    "Permutation GLRT": "Raw-shuffle GLRT",
    "Freedman-Lane GLRT": "Freedman-Lane GLRT",
    "Asymptotic GLRT": "Asymptotic GLRT",
    "Raw-shuffle HC3": "Raw-shuffle HC3",
    "Freedman-Lane HC3": "Freedman-Lane HC3",
}

PRIMARY = {
    False: ["Asymptotic HC3", "Wild-bootstrap HC3 (leverage-adjusted)",
            "Permutation GLRT"],
    True: ["Asymptotic HC3", "Wild-bootstrap HC3 (leverage-adjusted)"],
}


def beta_with_effect(beta_3):
    return np.array([3, 2, beta_3, 0.5, 0, 0, 0, 0])


def simulate(effect, scenarios, sample_sizes, repetitions, B,
             rng, rng_boot):
    """Yield one record of p-values per (scenario, n, repetition)."""
    beta = beta_with_effect(effect)
    for scenario in scenarios:
        for n in sample_sizes:
            for rep in range(repetitions):
                # Same calls, in the same order, as Step 12b
                X, y = generate_data(
                    n=n,
                    beta=beta,
                    rho=scenario["rho"],
                    heteroscedastic=scenario["hetero"],
                    rng=rng,
                    variance_feature=TESTED_FEATURE
                )
                pvalues = permutation_tests(X, y, TESTED_FEATURE, B, rng)
                pvalues.update(
                    wild_bootstrap_hc3(X, y, TESTED_FEATURE, B, rng_boot)
                )
                yield scenario, n, rep, pvalues
            print(f"Completed: beta_3={effect}, {scenario['Name']}, n={n}",
                  flush=True)


def run_power(
    effects=EFFECTS,
    repetitions=1000,
    B=999,
    sample_sizes=(50, 200),
    alpha=0.05,
    seed=789,
    bootstrap_seed=790
):
    rng = np.random.default_rng(seed)
    rng_boot = np.random.default_rng(bootstrap_seed)

    rows = []
    for effect in effects:
        records = list(simulate(effect, SCENARIOS, sample_sizes,
                                repetitions, B, rng, rng_boot))

        for scenario in SCENARIOS:
            for n in sample_sizes:
                cell = [r[3] for r in records
                        if r[0] is scenario and r[1] == n]

                for method, source in METHODS.items():
                    values = np.array([p[source] for p in cell])
                    rejections = int(np.sum(values <= alpha))
                    power = rejections / len(values)
                    # Monte Carlo 95% interval (normal approximation)
                    half_width = 1.96 * np.sqrt(
                        power * (1 - power) / len(values)
                    )
                    rows.append({
                        "beta_3": effect,
                        "Scenario": scenario["Name"],
                        "rho": scenario["rho"],
                        "Heteroscedastic": scenario["hetero"],
                        "n": n,
                        "Method": method,
                        "Primary comparison":
                            method in PRIMARY[scenario["hetero"]],
                        "Rejections": rejections,
                        "Repetitions": len(values),
                        "Power (%)": 100 * power,
                        "MC 95% CI low (%)": 100 * max(power - half_width, 0),
                        "MC 95% CI high (%)":
                            100 * min(power + half_width, 1),
                    })

    details = pd.DataFrame(rows)
    details.to_csv("step12_power_details.csv", index=False)

    primary = details[details["Primary comparison"]].drop(
        columns=["Primary comparison", "Rejections", "Repetitions"]
    )
    primary.to_csv("step12_power.csv", index=False)

    for effect in effects:
        wide = primary[primary["beta_3"] == effect].pivot_table(
            index=["Scenario", "n"], columns="Method", values="Power (%)"
        )
        print(f"\nPower (%) at alpha = 5%, beta_3 = {effect}:")
        print(wide.round(1).to_string())

    plot_power(primary, sample_sizes)
    return details


def plot_power(primary, sample_sizes):
    colors = {
        "Asymptotic HC3": "#2a78d6",
        "Wild-bootstrap HC3 (leverage-adjusted)": "#008300",
        "Permutation GLRT": "#eb6834",
    }

    for scenario, subset in primary.groupby("Scenario", sort=False):
        effects = sorted(subset["beta_3"].unique())
        fig, axes = plt.subplots(1, len(effects), figsize=(5 * len(effects), 4),
                                 sharey=True, squeeze=False)

        for ax, effect in zip(axes[0], effects):
            # Small horizontal offset per method so identical values
            # do not hide each other.
            for offset, (method, color) in zip((-4, 0, 4), colors.items()):
                data = subset[(subset["beta_3"] == effect)
                              & (subset["Method"] == method)].sort_values("n")
                if data.empty:
                    continue
                yerr = [data["Power (%)"] - data["MC 95% CI low (%)"],
                        data["MC 95% CI high (%)"] - data["Power (%)"]]
                ax.errorbar(data["n"] + offset, data["Power (%)"], yerr=yerr,
                            color=color, linewidth=2, marker="o",
                            markersize=7, capsize=4, label=method)

            ax.set_title(f"beta_3 = {effect}")
            ax.set_xlabel("Sample size n")
            ax.set_xticks(list(sample_sizes))
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        axes[0][0].set_ylabel("Power (%)")
        axes[0][0].legend(loc="upper left", frameon=False, fontsize=8)
        fig.suptitle(f"Power, {scenario}  (testing X3)")
        fig.tight_layout()
        fig.savefig(f"step12_power_{scenario}.png", dpi=200)
        plt.close(fig)


def check_reproduces_step12b(repetitions=30):
    """
    With beta_3 = 0 and Step 12b's seeds, the first repetitions of the first
    scenario at n = 50 must equal step12b_null_pvalues.csv exactly.
    """
    rng = np.random.default_rng(123)
    rng_boot = np.random.default_rng(456)
    old = pd.read_csv("step12b_null_pvalues.csv")

    max_diff, compared = 0.0, 0
    for scenario, n, rep, pvalues in simulate(
            0.0, SCENARIOS[:1], (50,), repetitions, 999, rng, rng_boot):
        for method, pval in pvalues.items():
            ref = old[(old["Scenario"] == scenario["Name"]) & (old["n"] == n)
                      & (old["rep"] == rep) & (old["Method"] == method)]
            max_diff = max(max_diff, abs(ref["p_value"].item() - pval))
            compared += 1

    ok = max_diff < 1e-12
    print(f"[{'PASS' if ok else 'FAIL'}] beta_3 = 0 reproduces Step 12b: "
          f"{compared} p-values compared, max |diff| = {max_diff:.2e}")
    return ok


if __name__ == "__main__":

    # "check": reproduce Step 12b with beta_3 = 0.
    # "smoke": quick run with few repetitions.
    # no argument: full experiment.
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "check":
        check_reproduces_step12b()
    elif mode == "smoke":
        run_power(repetitions=30, B=199)
    else:
        run_power()
