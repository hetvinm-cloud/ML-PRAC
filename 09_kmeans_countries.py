
# Experiment No. 9: K-Means Clustering
# Aim: To group countries based on their economic well-being.

# Step 1: Import the required libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Step 2: Load the dataset
data = pd.read_csv("Country_data - Country_data.csv")

# Display the first five records
print("First five records:")
print(data.head())

# Step 3: Separate country names from numerical features
countries = data["country"]

# Country names are not numerical features, so exclude them
X = data.drop("country", axis=1)

# Step 4: Scale the features
# Scaling prevents large-valued features from dominating clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: Find the optimal K using the Elbow Method
wcss = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow curve
plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Inertia)")
plt.xticks(range(1, 11))
plt.grid(True)
plt.show()

# Step 6: Train the final K-Means model
# The experiment expects K = 3
kmeans = KMeans(
    n_clusters=3,
    init="k-means++",
    random_state=42,
    n_init=10
)

# Assign each country to a cluster
data["Cluster"] = kmeans.fit_predict(X_scaled)

# Step 7: Display countries grouped by cluster
for cluster_number in sorted(data["Cluster"].unique()):
    print(f"\nCluster {cluster_number}:")
    print(
        data.loc[
            data["Cluster"] == cluster_number, "country"
        ].to_string(index=False)
    )

# Step 8: Display the number of countries in each cluster
print("\nNumber of countries in each cluster:")
print(data["Cluster"].value_counts().sort_index())

# Step 9: Visualize clusters using PCA
# PCA reduces the nine features to two dimensions for plotting
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 6))

for cluster_number in sorted(data["Cluster"].unique()):
    mask = data["Cluster"] == cluster_number

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=f"Cluster {cluster_number}"
    )

plt.title("K-Means Clustering of Countries (K=3)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.show()

# Step 10: Save the clustered dataset
data.to_csv("Country_Clusters.csv", index=False)

print("\nClustered data saved to Country_Clusters.csv")
print("\nExperiment completed successfully!")
