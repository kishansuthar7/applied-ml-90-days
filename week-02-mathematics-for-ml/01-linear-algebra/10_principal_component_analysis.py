
"""
MATHEMATICS FOR MACHINE LEARNING
LESSON 10: PRINCIPAL COMPONENT ANALYSIS (PCA)

Topics:
1. Synthetic dataset generation
2. Mean centering and standardization
3. Covariance matrix
4. Eigenvalue decomposition
5. Principal component selection
6. Explained variance ratio
7. Dimensionality reduction
8. Reconstruction error
9. SVD-based PCA verification

Implementation: NumPy from scratch.
"""

import numpy as np

# ============================================================
# 1. VALIDATE DATASET
# ============================================================

def validate_dataset(X: np.ndarray) -> np.ndarray:
    """Validate a finite 2D dataset."""

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("Dataset must be a 2D array.")

    if X.shape[0] < 2:
        raise ValueError("At least two samples are required.")

    if X.shape[1] < 1:
        raise ValueError("Dataset must contain at least one feature.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Dataset must contain finite values.")

    return X


# ============================================================
# 2. GENERATE SYNTHETIC CORRELATED DATASET
# ============================================================

def generate_dataset(
    samples: int = 500,
    seed: int = 42
) -> np.ndarray:

    rng = np.random.default_rng(seed)

    # Two hidden independent factors.
    latent_1 = rng.normal(size=samples)
    latent_2 = rng.normal(size=samples)

    # Independent noise.
    noise = rng.normal(size=(samples, 4))

    # Four features generated from correlated latent factors.
    feature_1 = (
        10 * latent_1
        + 0.2 * noise[:, 0]
    )

    feature_2 = (
        5 * latent_1
        + 2 * latent_2
        + 0.5 * noise[:, 1]
    )

    feature_3 = (
        2 * latent_1
        + 6 * latent_2
        + 0.3 * noise[:, 2]
    )

    feature_4 = (
        0.5 * latent_1
        + 0.3 * latent_2
        + 3 * noise[:, 3]
    )

    X = np.column_stack([
        feature_1,
        feature_2,
        feature_3,
        feature_4
    ])

    return X


# ============================================================
# 3. STANDARDIZE DATASET
# ============================================================

def standardize_features(
    X: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    X = validate_dataset(X)

    # Calculate feature-wise means.
    mean = np.mean(X, axis=0)

    # Use sample standard deviation (ddof=1).
    scale = np.std(X, axis=0, ddof=1)

    if np.any(scale <= 0):
        raise ValueError(
            "All features must have positive variance."
        )

    # Center and scale every feature.
    X_scaled = (X - mean) / scale

    return X_scaled, mean, scale


# ============================================================
# 4. CALCULATE COVARIANCE MATRIX
# ============================================================

def calculate_covariance(
    X_scaled: np.ndarray
) -> np.ndarray:

    X_scaled = validate_dataset(X_scaled)

    n_samples = X_scaled.shape[0]

    covariance = (
        X_scaled.T @ X_scaled
    ) / (n_samples - 1)

    return covariance


# ============================================================
# 5. FIT PCA USING EIGENVALUE DECOMPOSITION
# ============================================================

def fit_pca(
    X: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    X_scaled, _mean, _scale = standardize_features(X)

    covariance = calculate_covariance(X_scaled)

    # Covariance matrix is symmetric.
    # eigh is preferred for symmetric matrices.
    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    # Sort eigenvalues in descending order.
    sorted_indices = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[sorted_indices]

    # Corresponding eigenvectors as columns.
    components = eigenvectors[:, sorted_indices]

    # Remove tiny negative values caused by floating-point
    # numerical precision. Material negative values indicate
    # a problem and should not be silently accepted.
    tolerance = (
        np.finfo(float).eps
        * max(covariance.shape)
        * max(1.0, np.max(np.abs(eigenvalues)))
    )

    if np.any(eigenvalues < -tolerance):
        raise ArithmeticError(
            "Covariance matrix has materially negative eigenvalues."
        )

    eigenvalues = np.maximum(eigenvalues, 0.0)

    return eigenvalues, components, X_scaled


# ============================================================
# 6. EXPLAINED VARIANCE
# ============================================================

def calculate_explained_variance(
    eigenvalues: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    total_variance = np.sum(eigenvalues)

    if total_variance <= 0:
        raise ValueError(
            "Total variance must be positive."
        )

    explained_variance_ratio = (
        eigenvalues / total_variance
    )

    cumulative_variance_ratio = np.cumsum(
        explained_variance_ratio
    )

    return (
        explained_variance_ratio,
        cumulative_variance_ratio
    )


# ============================================================
# 7. TRANSFORM DATASET
# ============================================================

def transform_data(
    X_scaled: np.ndarray,
    components: np.ndarray,
    n_components: int
) -> np.ndarray:

    X_scaled = validate_dataset(X_scaled)

    n_features = X_scaled.shape[1]

    if not isinstance(n_components, int):
        raise TypeError("n_components must be an integer.")

    if not 1 <= n_components <= n_features:
        raise ValueError(
            "n_components must be between 1 and feature count."
        )

    selected_components = components[:, :n_components]

    # Project original data into principal component space.
    Z = X_scaled @ selected_components

    return Z


# ============================================================
# 8. RECONSTRUCT DATASET
# ============================================================

def reconstruct_data(
    Z: np.ndarray,
    components: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray
) -> np.ndarray:

    Z = validate_dataset(Z)

    n_components = Z.shape[1]

    selected_components = components[:, :n_components]

    # Reconstruct in standardized feature space.
    X_scaled_reconstructed = (
        Z @ selected_components.T
    )

    # Return to original feature scale.
    X_reconstructed = (
        X_scaled_reconstructed * scale + mean
    )

    return X_reconstructed


# ============================================================
# 9. PCA USING SVD
# ============================================================

def calculate_pca_using_svd(
    X_scaled: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    X_scaled = validate_dataset(X_scaled)

    n_samples = X_scaled.shape[0]

    # SVD of standardized, centered data.
    _U, singular_values, Vt = np.linalg.svd(
        X_scaled,
        full_matrices=False
    )

    # Covariance eigenvalues = S^2 / (n - 1).
    eigenvalues = (
        singular_values ** 2
    ) / (n_samples - 1)

    # Principal directions are columns of V.
    components = Vt.T

    return eigenvalues, components


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 10: PRINCIPAL COMPONENT ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: DATASET
    # --------------------------------------------------------

    X = generate_dataset(
        samples=500,
        seed=42
    )

    print("\n[1] ORIGINAL DATASET")

    print("Dataset shape:", X.shape)
    print("Number of samples:", X.shape[0])
    print("Number of features:", X.shape[1])

    print("\nFirst five observations:")
    print(X[:5])

    # --------------------------------------------------------
    # STEP 2: STANDARDIZATION
    # --------------------------------------------------------

    X_scaled, mean, scale = standardize_features(X)

    print("\n[2] STANDARDIZATION")

    print("Feature means:")
    print(mean)

    print("\nFeature standard deviations:")
    print(scale)

    print("\nStandardized feature means:")
    print(np.mean(X_scaled, axis=0))

    print("\nStandardized feature standard deviations:")
    print(np.std(X_scaled, axis=0, ddof=1))

    # --------------------------------------------------------
    # STEP 3: COVARIANCE MATRIX
    # --------------------------------------------------------

    covariance = calculate_covariance(X_scaled)

    print("\n[3] COVARIANCE MATRIX")

    print("Covariance matrix shape:", covariance.shape)
    print(covariance)

    # --------------------------------------------------------
    # STEP 4: EIGENVALUE DECOMPOSITION
    # --------------------------------------------------------

    eigenvalues, components, X_scaled = fit_pca(X)

    print("\n[4] EIGENVALUE DECOMPOSITION")

    print("Eigenvalues:")
    print(eigenvalues)

    print("\nPrincipal component directions:")
    print(components)

    # --------------------------------------------------------
    # STEP 5: EXPLAINED VARIANCE
    # --------------------------------------------------------

    explained_variance_ratio, cumulative_ratio = (
        calculate_explained_variance(eigenvalues)
    )

    print("\n[5] EXPLAINED VARIANCE")

    for index in range(len(eigenvalues)):

        print(
            f"PC{index + 1}: "
            f"Explained variance = "
            f"{explained_variance_ratio[index]:.4%}, "
            f"Cumulative = "
            f"{cumulative_ratio[index]:.4%}"
        )

    # Number of components required to retain at least
    # 95 percent of the total variance.
    k_95 = int(
        np.searchsorted(
            cumulative_ratio,
            0.95
        ) + 1
    )

    print("\nComponents required for 95% variance:", k_95)

    # --------------------------------------------------------
    # STEP 6: DIMENSIONALITY REDUCTION
    # --------------------------------------------------------

    n_components = 2

    Z = transform_data(
        X_scaled,
        components,
        n_components
    )

    print("\n[6] DIMENSIONALITY REDUCTION")

    print("Original shape:", X.shape)
    print("Reduced shape:", Z.shape)

    print("\nFirst five transformed observations:")
    print(Z[:5])

    retained_variance = np.sum(
        explained_variance_ratio[:n_components]
    )

    print(
        "\nVariance retained by two components:",
        f"{retained_variance:.4%}"
    )

    # --------------------------------------------------------
    # STEP 7: RECONSTRUCTION
    # --------------------------------------------------------

    X_reconstructed = reconstruct_data(
        Z,
        components,
        mean,
        scale
    )

    reconstruction_error = np.linalg.norm(
        X - X_reconstructed,
        ord="fro"
    )

    print("\n[7] RECONSTRUCTION")

    print("Original data shape:", X.shape)
    print("Reconstructed shape:", X_reconstructed.shape)

    print("Frobenius reconstruction error:")
    print(reconstruction_error)

    # Compare against one-component reconstruction.
    Z_one = transform_data(
        X_scaled,
        components,
        n_components=1
    )

    X_reconstructed_one = reconstruct_data(
        Z_one,
        components,
        mean,
        scale
    )

    error_one = np.linalg.norm(
        X - X_reconstructed_one,
        ord="fro"
    )

    print("\nRank-1 reconstruction error:", error_one)
    print("Rank-2 reconstruction error:", reconstruction_error)

    # --------------------------------------------------------
    # STEP 8: VERIFY PCA USING SVD
    # --------------------------------------------------------

    svd_eigenvalues, svd_components = (
        calculate_pca_using_svd(X_scaled)
    )

    print("\n[8] SVD-BASED PCA VERIFICATION")

    print("Eigenvalues from covariance decomposition:")
    print(eigenvalues)

    print("\nEigenvalues from SVD:")
    print(svd_eigenvalues)

    print("\nAbsolute eigenvector alignment:")
    alignment = np.abs(
        np.sum(
            components * svd_components,
            axis=0
        )
    )

    print(alignment)

    # Eigenvector signs are arbitrary, so compare
    # absolute alignment rather than signed values.
    assert np.allclose(
        eigenvalues,
        svd_eigenvalues,
        atol=1e-10
    )

    assert np.allclose(
        alignment,
        np.ones(X.shape[1]),
        atol=1e-8
    )

    # --------------------------------------------------------
    # STEP 9: FINAL SELF-CHECKS
    # --------------------------------------------------------

    assert X.shape == (500, 4)

    assert np.allclose(
        np.mean(X_scaled, axis=0),
        0,
        atol=1e-10
    )

    assert np.allclose(
        np.std(X_scaled, axis=0, ddof=1),
        1,
        atol=1e-10
    )

    assert np.allclose(
        covariance,
        covariance.T,
        atol=1e-10
    )

    assert np.all(
        eigenvalues[:-1] >= eigenvalues[1:]
    )

    assert np.all(
        eigenvalues >= 0
    )

    assert np.isclose(
        np.sum(explained_variance_ratio),
        1.0
    )

    assert np.all(
        cumulative_ratio[:-1] <= cumulative_ratio[1:]
    )

    assert np.allclose(
        components.T @ components,
        np.eye(X.shape[1]),
        atol=1e-10
    )

    assert Z.shape == (500, n_components)

    assert reconstruction_error < error_one

    assert X_reconstructed.shape == X.shape

    print("\n" + "=" * 70)
    print("ALL PCA CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
