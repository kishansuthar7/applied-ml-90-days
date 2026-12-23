
"""
Lesson 17: DBSCAN Clustering
Unsupervised Machine Learning

Concepts:
1. Density-based clustering
2. Epsilon and min_samples
3. Core, border and noise points
4. K-distance graph
5. Parameter sensitivity analysis
6. Silhouette evaluation excluding noise
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: GENERATE SYNTHETIC DATASET
# ============================================================

X, _ = make_moons(
    n_samples=500,
    noise=0.08,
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
print(f"Feature Means: {X_scaled.mean(axis=0)}")
print(f"Feature Standard Deviations: {X_scaled.std(axis=0)}")


# ============================================================
# STEP 3: K-DISTANCE GRAPH
# ============================================================

MIN_SAMPLES = 5

neighbors = NearestNeighbors(
    n_neighbors=MIN_SAMPLES
)

neighbors.fit(X_scaled)

distances, indices = neighbors.kneighbors(X_scaled)

# Get distance to the kth nearest neighbour
k_distances = np.sort(distances[:, -1])

print("\n========== K-DISTANCE INFORMATION ==========")
print(f"Minimum K-Distance: {k_distances.min():.4f}")
print(f"Maximum K-Distance: {k_distances.max():.4f}")

plt.figure(figsize=(9, 5))

plt.plot(k_distances)

plt.axhline(
    y=0.20,
    linestyle="--",
    label="Candidate eps = 0.20"
)

plt.title("K-Distance Graph")
plt.xlabel("Data Points (Sorted)")
plt.ylabel(f"Distance to {MIN_SAMPLES}th Nearest Neighbour")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 4: EPS SENSITIVITY ANALYSIS
# ============================================================

eps_values = [0.15, 0.20, 0.25, 0.30, 0.35]

print("\n========== EPS SENSITIVITY ANALYSIS ==========")

for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=MIN_SAMPLES
    )

    labels = model.fit_predict(X_scaled)

    # Ignore noise while counting actual clusters
    non_noise_mask = labels != -1
    non_noise_labels = labels[non_noise_mask]

    unique_clusters = np.unique(non_noise_labels)

    cluster_count = len(unique_clusters)
    noise_count = np.sum(labels == -1)

    print(f"\neps = {eps}")
    print(f"Number of Clusters: {cluster_count}")
    print(f"Noise Points: {noise_count}")

    # Calculate silhouette only on non-noise samples
    # and only when at least two clusters exist.
    if (
        cluster_count >= 2
        and len(non_noise_labels) > cluster_count
    ):

        score = silhouette_score(
            X_scaled[non_noise_mask],
            non_noise_labels
        )

        print(f"Silhouette Score (non-noise): {score:.4f}")

    else:
        print("Silhouette Score: Not applicable")


# ============================================================
# STEP 5: FINAL DBSCAN MODEL
# ============================================================

# Candidate selected after inspecting K-distance
# graph and comparing different eps values.

EPS = 0.20

dbscan = DBSCAN(
    eps=EPS,
    min_samples=MIN_SAMPLES
)

cluster_labels = dbscan.fit_predict(X_scaled)


# ============================================================
# STEP 6: FINAL MODEL EVALUATION
# ============================================================

unique_labels = np.unique(cluster_labels)

cluster_ids = unique_labels[unique_labels != -1]

noise_mask = cluster_labels == -1
non_noise_mask = ~noise_mask

noise_count = np.sum(noise_mask)
noise_percentage = (noise_count / len(X_scaled)) * 100

print("\n========== FINAL DBSCAN RESULTS ==========")

print(f"Selected EPS: {EPS}")
print(f"Selected MIN_SAMPLES: {MIN_SAMPLES}")
print(f"Number of Clusters: {len(cluster_ids)}")
print(f"Noise Points: {noise_count}")
print(f"Noise Percentage: {noise_percentage:.2f}%")

print("\nCluster Distribution:")

for cluster_id in cluster_ids:

    count = np.sum(cluster_labels == cluster_id)

    print(f"Cluster {cluster_id}: {count} samples")


# ============================================================
# STEP 7: CORE, BORDER AND NOISE POINTS
# ============================================================

core_mask = np.zeros(
    len(X_scaled),
    dtype=bool
)

core_mask[dbscan.core_sample_indices_] = True

border_mask = non_noise_mask & (~core_mask)

print("\n========== POINT CLASSIFICATION ==========")
print(f"Core Points: {np.sum(core_mask)}")
print(f"Border Points: {np.sum(border_mask)}")
print(f"Noise Points: {noise_count}")


# ============================================================
# STEP 8: SILHOUETTE SCORE
# ============================================================

print("\n========== SILHOUETTE EVALUATION ==========")

if (
    len(cluster_ids) >= 2
    and np.sum(non_noise_mask) > len(cluster_ids)
):

    final_silhouette = silhouette_score(
        X_scaled[non_noise_mask],
        cluster_labels[non_noise_mask]
    )

    print(
        "Silhouette Score (excluding noise): "
        f"{final_silhouette:.4f}"
    )

else:

    print(
        "Silhouette Score cannot be calculated "
        "because fewer than two valid clusters exist."
    )


# ============================================================
# STEP 9: VISUALIZE FINAL CLUSTERS
# ============================================================

plt.figure(figsize=(10, 6))

# Plot clustered points
plt.scatter(
    X_scaled[non_noise_mask, 0],
    X_scaled[non_noise_mask, 1],
    c=cluster_labels[non_noise_mask],
    cmap="viridis",
    s=35,
    alpha=0.75,
    label="Clustered Points"
)

# Highlight core points
plt.scatter(
    X_scaled[core_mask, 0],
    X_scaled[core_mask, 1],
    facecolors="none",
    edgecolors="red",
    s=75,
    linewidths=1.2,
    label="Core Points"
)

# Highlight noise points
plt.scatter(
    X_scaled[noise_mask, 0],
    X_scaled[noise_mask, 1],
    c="black",
    marker="x",
    s=65,
    label="Noise Points"
)

plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1 (Scaled)")
plt.ylabel("Feature 2 (Scaled)")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


print("\nDBSCAN Clustering Completed Successfully!")
