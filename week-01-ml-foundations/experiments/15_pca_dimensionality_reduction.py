
"""
Lesson 19: Principal Component Analysis (PCA)

Unsupervised Learning
Dimensionality Reduction

Concepts:
1. Feature standardization
2. PCA
3. Explained variance ratio
4. Cumulative explained variance
5. Dimensionality reduction
6. Reconstruction error
7. PCA visualization
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data
y = dataset.target

print("\n========== DATASET INFORMATION ==========")

print(f"Dataset Shape: {X.shape}")
print(f"Total Samples: {X.shape[0]}")
print(f"Original Features: {X.shape[1]}")

print("\nClass Distribution:")

for label, count in zip(
    *np.unique(y, return_counts=True)
):
    print(f"{dataset.target_names[label]}: {count}")


# ============================================================
# STEP 2: FEATURE STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE SCALING ==========")

print(f"Scaled Dataset Shape: {X_scaled.shape}")

print(f"Mean of Features: {X_scaled.mean(axis=0)[:5]}")

print(
    "Standard Deviations: ",
    X_scaled.std(axis=0)[:5]
)


# ============================================================
# STEP 3: APPLY PCA WITH ALL COMPONENTS
# ============================================================

pca_full = PCA()

X_pca_full = pca_full.fit_transform(X_scaled)

explained_variance = pca_full.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance)

print("\n========== PCA INFORMATION ==========")

print(f"Original Shape: {X_scaled.shape}")
print(f"PCA Shape: {X_pca_full.shape}")

print("\nIndividual Explained Variance:")

for i, variance in enumerate(explained_variance):

    print(
        f"PC{i + 1}: {variance * 100:.2f}%"
    )

print("\nCumulative Explained Variance:")

for i, variance in enumerate(cumulative_variance):

    print(
        f"PC1 to PC{i + 1}: {variance * 100:.2f}%"
    )


# ============================================================
# STEP 4: DETERMINE COMPONENTS FOR 95% VARIANCE
# ============================================================

TARGET_VARIANCE = 0.95

optimal_components = np.argmax(
    cumulative_variance >= TARGET_VARIANCE
) + 1

print("\n========== COMPONENT SELECTION ==========")

print(f"Target Explained Variance: {TARGET_VARIANCE * 100}%")

print(f"Required Components: {optimal_components}")

print(
    "Actual Cumulative Variance: "
    f"{cumulative_variance[optimal_components - 1] * 100:.2f}%"
)


# ============================================================
# STEP 5: APPLY PCA WITH 95% VARIANCE
# ============================================================

pca_95 = PCA(
    n_components=TARGET_VARIANCE
)

X_pca_95 = pca_95.fit_transform(X_scaled)

print("\n========== DIMENSIONALITY REDUCTION ==========")

print(f"Original Shape: {X_scaled.shape}")
print(f"Reduced Shape: {X_pca_95.shape}")

print(
    f"Number of Components: {pca_95.n_components_}"
)

print(
    "Retained Variance: "
    f"{pca_95.explained_variance_ratio_.sum() * 100:.2f}%"
)


# ============================================================
# STEP 6: RECONSTRUCT DATA
# ============================================================

X_reduced_reconstructed = pca_95.inverse_transform(
    X_pca_95
)

reconstruction_mse = np.mean(
    (X_scaled - X_reduced_reconstructed) ** 2
)

print("\n========== RECONSTRUCTION ERROR ==========")

print(
    f"Reconstruction MSE: {reconstruction_mse:.6f}"
)


# ============================================================
# STEP 7: VISUALIZE EXPLAINED VARIANCE
# ============================================================

components = np.arange(1, len(explained_variance) + 1)

plt.figure(figsize=(10, 5))

plt.bar(
    components,
    explained_variance * 100,
    label="Individual Variance"
)

plt.plot(
    components,
    cumulative_variance * 100,
    marker="o",
    color="red",
    label="Cumulative Variance"
)

plt.axhline(
    y=95,
    linestyle="--",
    label="95% Variance Threshold"
)

plt.xlabel("Principal Components")
plt.ylabel("Explained Variance (%)")

plt.title("PCA Explained Variance Analysis")

plt.xticks(components)
plt.legend()
plt.grid(True, axis="y")

plt.tight_layout()
plt.show()


# ============================================================
# STEP 8: VISUALIZE DATA IN 2D
# ============================================================

pca_2d = PCA(
    n_components=2
)

X_pca_2d = pca_2d.fit_transform(X_scaled)

print("\n========== 2D PCA INFORMATION ==========")

print(f"Original Shape: {X_scaled.shape}")
print(f"2D PCA Shape: {X_pca_2d.shape}")

print(
    "Variance Explained by PC1 and PC2: "
    f"{pca_2d.explained_variance_ratio_.sum() * 100:.2f}%"
)


plt.figure(figsize=(9, 6))

for label, class_name in enumerate(dataset.target_names):

    mask = y == label

    plt.scatter(
        X_pca_2d[mask, 0],
        X_pca_2d[mask, 1],
        s=35,
        alpha=0.7,
        label=class_name
    )

plt.title("Breast Cancer Dataset - PCA 2D Projection")

plt.xlabel(
    f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.2f}% variance)"
)

plt.ylabel(
    f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.2f}% variance)"
)

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# ============================================================
# STEP 9: COMPONENT LOADINGS
# ============================================================

print("\n========== PCA COMPONENT LOADINGS ==========")

for component_number, component in enumerate(
    pca_2d.components_
):

    print(f"\nPrincipal Component {component_number + 1}:")

    top_indices = np.argsort(
        np.abs(component)
    )[::-1][:5]

    for index in top_indices:

        print(
            f"{dataset.feature_names[index]}: "
            f"{component[index]:.4f}"
        )


print("\nPCA Dimensionality Reduction Completed Successfully!")
