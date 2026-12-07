
# Experiment No. 10: Principal Component Analysis (PCA)
# Aim: To reduce the dimensionality of the Parkinson's dataset.

# Step 1: Import the required libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Step 2: Load the dataset
data = pd.read_csv("ParkinsonDatabase - ParkinsonDatabase.csv")

print("First five records:")
print(data.head())

print("\nOriginal dataset shape:", data.shape)

# Step 3: Separate the target and identifier columns
# Status is kept for visualization, not used as PCA input.
# Recording is an identifier, so it is excluded.
status = data["Status"]
X = data.drop(columns=["Status", "Recording"])

# Keep only numerical features for PCA
X = X.select_dtypes(include="number")

print("\nNumber of features before PCA:", X.shape[1])

# Step 4: Handle missing values, if any
X = X.fillna(X.median())

# Step 5: Standardize the features
# PCA is sensitive to differences in feature scales.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 6: Apply PCA and retain 95% of the variance
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# Step 7: Display dimensionality reduction results
print("\nNumber of components after PCA:", pca.n_components_)
print("Original number of features:", X.shape[1])
print("Reduced dataset shape:", X_pca.shape)

print(
    "\nTotal variance retained:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)

# Step 8: Display the variance explained by each component
print("\nVariance explained by each principal component:")
for i, variance in enumerate(pca.explained_variance_ratio_):
    print(f"PC{i + 1}: {variance * 100:.2f}%")

# Step 9: Visualize the first two principal components
# Use Status only to distinguish the recorded classes.
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))

for label in sorted(status.unique()):
    mask = (status == label).to_numpy()

    plt.scatter(
        X_2d[mask, 0],
        X_2d[mask, 1],
        label=f"Status {label}",
        alpha=0.7
    )

plt.title("PCA: Parkinson's Dataset in 2D")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.show()

# Step 10: Plot cumulative explained variance
cumulative_variance = pca.explained_variance_ratio_.cumsum()

plt.figure(figsize=(8, 5))
plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance * 100,
    marker="o"
)

plt.axhline(y=95, linestyle="--", label="95% variance")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Variance Explained (%)")
plt.title("PCA - Cumulative Explained Variance")
plt.legend()
plt.grid(True)
plt.show()

# Step 11: Save the reduced dataset
pc_columns = [
    f"PC{i + 1}" for i in range(X_pca.shape[1])
]

reduced_data = pd.DataFrame(
    X_pca,
    columns=pc_columns
)

# Preserve Status for later reference
reduced_data["Status"] = status.to_numpy()

reduced_data.to_csv("Parkinson_PCA_Reduced.csv", index=False)

print("\nReduced dataset saved as Parkinson_PCA_Reduced.csv")
print("PCA experiment completed successfully!")
