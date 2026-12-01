
import pandas as pd
import matplotlib.pyplot as plt

strong = pd.read_csv("sample_size_results.csv")
weak = pd.read_csv("weak_signal_results.csv")

# Plot 1: False-alarm rates for the weak-signal experiment
# EDITED (Claude, 2026-10-30): NOTE: these false-alarm rates are identical to
# the strong-signal ones (same seed and draws; null statistics do not depend
# on beta). See the note in step_6_weak.py.
plt.figure(figsize=(8, 5))

for test in weak["Test"].unique():
    data = weak[weak["Test"] == test]
    plt.plot(
        data["n"],
        data["False alarm (%)"],
        marker="o",
        label=test
    )

plt.axhline(5, linestyle="--", label="Nominal 5%")
plt.xlabel("Sample size")
plt.ylabel("False-alarm rate (%)")
plt.title("False-Alarm Rate vs Sample Size")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("false_alarm_vs_sample_size.png", dpi=300)
plt.close()

# Plot 2: Strong-signal power
plt.figure(figsize=(8, 5))

for test in strong["Test"].unique():
    data = strong[strong["Test"] == test]
    plt.plot(
        data["n"],
        data["Power (%)"],
        marker="o",
        label=test
    )

plt.xlabel("Sample size")
plt.ylabel("Power (%)")
plt.title("Power vs Sample Size: Strong Signals")
plt.ylim(0, 105)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("strong_signal_power.png", dpi=300)
plt.close()

# Plot 3: Weak-signal power
plt.figure(figsize=(8, 5))

for test in weak["Test"].unique():
    data = weak[weak["Test"] == test]
    plt.plot(
        data["n"],
        data["Power (%)"],
        marker="o",
        label=test
    )

plt.xlabel("Sample size")
plt.ylabel("Power (%)")
plt.title("Power vs Sample Size: Weak Signals")
plt.ylim(0, 105)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("weak_signal_power.png", dpi=300)
plt.close()

print("Saved:")
print("  false_alarm_vs_sample_size.png")
print("  strong_signal_power.png")
print("  weak_signal_power.png")
