
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the training data
df = pd.read_csv("train.csv")

# 2. Remove the identifier
df = df.drop(columns=["id"], errors="ignore")

target = "MedHouseVal"
features = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# 3. Basic dataset report
print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))
print("Features:", features)
print("Target:", target)
print("Missing values:\n", df[features + [target]].isnull().sum())

# 4. Fraction of target values at the cap
cap_fraction = (df[target] >= 5.0).mean()
print(f"\nFraction with MedHouseVal >= 5.0: {cap_fraction:.4%}")

# 5. Minimum and maximum values
print("\nMinimum values:")
print(df[features + [target]].min())

print("\nMaximum values:")
print(df[features + [target]].max())

# 6. Target histogram
plt.figure(figsize=(8, 5))
plt.hist(df[target], bins=40, edgecolor="black")
plt.xlabel("Median House Value")
plt.ylabel("Number of observations")
plt.title("Distribution of MedHouseVal")
plt.tight_layout()
plt.savefig("target_histogram.png", dpi=150)
plt.show()

# 7. Checkpoint
print("\nCHECKPOINT")
print(f"Target: {target}")
print(f"Number of predictors: {len(features)}")
print("Model: Gaussian linear regression")
print("Assumption: Y = X beta + epsilon,")
print("where epsilon ~ N(0, sigma^2 I).")
