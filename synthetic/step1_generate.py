
import numpy as np
import pandas as pd

# 1. Make results reproducible
np.random.seed(42)

# 2. Dataset dimensions
n = 500
p = 8

# 3. Generate eight independent features
X = np.random.normal(0, 1, size=(n, p))

# 4. Specify the true coefficients
true_coefficients = np.array([
    3, 2, -1, 0.5, 0, 0, 0, 0
])

# 5. Generate Gaussian noise
epsilon = np.random.normal(0, 1, size=n)

# 6. Generate the target
y = X @ true_coefficients + epsilon

# 7. Create the dataset
columns = [f"X{i}" for i in range(1, p + 1)]
df = pd.DataFrame(X, columns=columns)
df["Y"] = y

# 8. Save the dataset
df.to_csv("synthetic_regression.csv", index=False)

# 9. Verify the output
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nTrue coefficients:")
for feature, coefficient in zip(columns, true_coefficients):
    print(f"{feature}: {coefficient}")

print("\nSaved as synthetic_regression.csv")
