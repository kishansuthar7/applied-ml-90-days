
"""
Lesson 18: Hierarchical Clustering
Unsupervised Machine Learning

Concepts:
1. Agglomerative clustering
2. Single linkage
3. Complete linkage
4. Average linkage
5. Ward linkage
6. Dendrogram visualization
7. Silhouette evaluation
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: GENERATE DATASET
# ============================================================

X, _ = make_blobs(
    n_samples=120,
    centers=4,
    n_features=2,
    cluster_std=0.80,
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
# STEP 3: COMPARE LINKAGE METHODS
# ============================================================

N_CLUSTERS = 4

linkage_methods = [
    "single",
    "complete",
    "average",
    "ward"
]

linkage_results = {}

print("\n========== LINKAGE METHOD COMPARISON ==========")

for method in linkage_methods:

    model = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        metric="euclidean",
        linkage=method
    )

    labels = model.fit_predict(X_scaled)

    linkage_results[method] = labels

    unique_labels, counts = np.unique(
        labels,
        return_counts=True
    )

    print(f"\nLinkage: {method}")
    print(f"Number of Clusters: {len(unique_labels)}")

    print("Cluster Distribution:")

    for label, count in zip(unique_labels, counts):
        print(f"Cluster {label}: {count} samples")

    score = silhouette_score(
        X_scaled,
        labels
    )

    print(f"Silhouette Score: {score:.4f}")


# ============================================================
# STEP 4: VISUALIZE LINKAGE COMPARISON
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 11)
)

for ax, method in zip(axes.flat, linkage_methods):

    labels = linkage_results[method]

    ax.scatter(
        X_scaled[:, 0],
        X_scaled[:, 1],
        c=labels,
        cmap="viridis",
        s=35,
        alpha=0.75
    )

    ax.set_title(
        f"{method.capitalize()} Linkage",
        pad=12
    )

    ax.set_xlabel("Feature 1 (Scaled)", labelpad=8)
    ax.set_ylabel("Feature 2 (Scaled)", labelpad=8)

    ax.grid(True)

fig.suptitle(
    "Comparison of Hierarchical Linkage Methods",
    fontsize=14,
    y=0.99
)

fig.subplots_adjust(
    hspace=0.38,
    wspace=0.28,
    top=0.92,
    bottom=0.08
)

plt.show()


# ============================================================
# STEP 5: GENERATE WARD LINKAGE MATRIX
# ============================================================

linkage_matrix = linkage(
    X_scaled,
    method="ward",
    metric="euclidean"
)

print("\n========== LINKAGE MATRIX INFORMATION ==========")

print(f"Linkage Matrix Shape: {linkage_matrix.shape}")

print("\nFirst Five Rows:")
print(linkage_matrix[:5])


# ============================================================
# STEP 6: CALCULATE DENDROGRAM CUT THRESHOLD
# ============================================================

n_samples = len(X_scaled)

# Each merge reduces the number of clusters by one.
# Find a threshold between the merge that leaves
# four clusters and the next merge that leaves three.

lower_height = linkage_matrix[
    n_samples - N_CLUSTERS - 1,
    2
]

upper_height = linkage_matrix[
    n_samples - N_CLUSTERS,
    2
]

cut_threshold = (lower_height + upper_height) / 2

print("\n========== DENDROGRAM CUT INFORMATION ==========")

print(f"Requested Clusters: {N_CLUSTERS}")
print(f"Lower Merge Height: {lower_height:.4f}")
print(f"Upper Merge Height: {upper_height:.4f}")
print(f"Suggested Cut Threshold: {cut_threshold:.4f}")


# ============================================================
# STEP 7: PLOT DENDROGRAM
# ============================================================

plt.figure(figsize=(14, 7))

dendrogram(
    linkage_matrix,
    no_labels=True,
    color_threshold=cut_threshold
)

plt.axhline(
    y=cut_threshold,
    color="red",
    linestyle="--",
    label=f"Cut Threshold = {cut_threshold:.3f}"
)

plt.title("Hierarchical Clustering Dendrogram (Ward)")
plt.xlabel("Data Points")
plt.ylabel("Merge Distance")
plt.legend()
plt.grid(axis="y")

plt.tight_layout()
plt.show()


# ============================================================
# STEP 8: FINAL AGGLOMERATIVE MODEL
# ============================================================

final_model = AgglomerativeClustering(
    n_clusters=N_CLUSTERS,
    metric="euclidean",
    linkage="ward"
)

final_labels = final_model.fit_predict(X_scaled)


# ============================================================
# STEP 9: FINAL EVALUATION
# ============================================================

final_score = silhouette_score(
    X_scaled,
    final_labels
)

unique_labels, counts = np.unique(
    final_labels,
    return_counts=True
)

print("\n========== FINAL HIERARCHICAL RESULTS ==========")

print(f"Selected Linkage: Ward")
print(f"Selected Clusters: {N_CLUSTERS}")
print(f"Silhouette Score: {final_score:.4f}")

print("\nCluster Distribution:")

for label, count in zip(unique_labels, counts):
    print(f"Cluster {label}: {count} samples")


# ============================================================
# STEP 10: FINAL CLUSTER VISUALIZATION
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=final_labels,
    cmap="viridis",
    s=40,
    alpha=0.75
)

plt.title("Final Agglomerative Clustering (Ward)")
plt.xlabel("Feature 1 (Scaled)")
plt.ylabel("Feature 2 (Scaled)")
plt.grid(True)

plt.tight_layout()
plt.show()


print("\nHierarchical Clustering Completed Successfully!")
