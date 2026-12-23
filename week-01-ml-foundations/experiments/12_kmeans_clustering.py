
"""
Lesson 16: K-Means Clustering
Unsupervised Machine Learning

Concepts:
1. Synthetic dataset generation
2. Feature scaling
3. Elbow method
4. Silhouette analysis
5. K-Means clustering
6. Cluster visualization
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: GENERATE DATASET
# ============================================================

X, _ = make_blobs(
    n_samples=500,
    centers=4,
    n_features=2,
    cluster_std=0.75,
    random_state=42
)

print("\n========== DATASET INFORMATION ==========")
print(f"Dataset Shape: {X.shape}")
print(f"Total Samples: {X.shape[0]}")
print(f"Total Features: {X.shape[1]}")


# ============================================================
# STEP 2: FEATURE SCALING
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE SCALING ==========")
print(f"Scaled Dataset Shape: {X_scaled.shape}")
print(f"Feature Means:\n{X_scaled.mean(axis=0)}")
print(f"Feature Standard Deviations:\n{X_scaled.std(axis=0)}")


# ============================================================
# STEP 3: ELBOW METHOD
# ============================================================

k_values = range(1, 11)
inertia_values = []

print("\n========== ELBOW METHOD ==========")

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    kmeans.fit(X_scaled)

    # IMPORTANT: Append inside the loop
    inertia_values.append(kmeans.inertia_)

    # IMPORTANT: Print inside the loop
    print(f"K = {k} | Inertia = {kmeans.inertia_:.4f}")


# Plot Elbow Graph
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia (WCSS)")
plt.xticks(list(k_values))
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 4: SILHOUETTE ANALYSIS
# ============================================================

silhouette_k_values = range(2, 11)
silhouette_values = []

print("\n========== SILHOUETTE ANALYSIS ==========")

for k in silhouette_k_values:

    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        cluster_labels
    )

    # Append every K's silhouette score
    silhouette_values.append(score)

    print(f"K = {k} | Silhouette Score = {score:.4f}")


# Plot Silhouette Graph
plt.figure(figsize=(9, 5))

plt.plot(
    list(silhouette_k_values),
    silhouette_values,
    marker="o"
)

plt.title("Silhouette Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(silhouette_k_values))
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 5: FINAL K-MEANS MODEL
# ============================================================

# This dataset was generated with 4 centers.
# We use K=4 for this learning exercise.

optimal_k = 4

final_model = KMeans(
    n_clusters=optimal_k,
    init="k-means++",
    n_init=10,
    random_state=42
)

cluster_labels = final_model.fit_predict(X_scaled)

centroids = final_model.cluster_centers_

final_inertia = final_model.inertia_

final_silhouette = silhouette_score(
    X_scaled,
    cluster_labels
)


# ============================================================
# STEP 6: FINAL RESULTS
# ============================================================

print("\n========== FINAL K-MEANS RESULTS ==========")

print(f"Selected K: {optimal_k}")
print(f"Final Inertia: {final_inertia:.4f}")
print(f"Final Silhouette Score: {final_silhouette:.4f}")

print("\nCluster Centroids:")
print(centroids)

print("\nCluster Distribution:")

unique_labels, cluster_counts = np.unique(
    cluster_labels,
    return_counts=True
)

for label, count in zip(unique_labels, cluster_counts):
    print(f"Cluster {label}: {count} samples")


# ============================================================
# STEP 7: VISUALIZE FINAL CLUSTERS
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=cluster_labels,
    cmap="viridis",
    s=35,
    alpha=0.7
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    c="red",
    edgecolors="black",
    label="Centroids"
)

plt.title("K-Means Clustering (K=4)")
plt.xlabel("Feature 1 (Scaled)")
plt.ylabel("Feature 2 (Scaled)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


print("\nK-Means Clustering Completed Successfully!")
