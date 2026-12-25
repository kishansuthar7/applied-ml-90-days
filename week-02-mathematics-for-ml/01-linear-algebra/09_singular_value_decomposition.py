
"""
MATHEMATICS FOR MACHINE LEARNING
LESSON 09: SINGULAR VALUE DECOMPOSITION

Topics:
1. Singular Value Decomposition
2. U, Sigma and V matrices
3. Reconstruction
4. Singular values and matrix rank
5. Low-rank approximation
6. Moore-Penrose pseudoinverse
7. Numerical verification
"""

import numpy as np

# ============================================================
# 1. VALIDATE MATRIX
# ============================================================

def validate_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate a finite 2D matrix."""

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain finite values.")

    return matrix


# ============================================================
# 2. CALCULATE SVD
# ============================================================

def calculate_svd(matrix: np.ndarray):

    matrix = validate_matrix(matrix)

    # Reduced SVD:
    # A = U @ Sigma @ V_transpose

    U, singular_values, Vt = np.linalg.svd(
        matrix,
        full_matrices=False
    )

    return U, singular_values, Vt


# ============================================================
# 3. RECONSTRUCT ORIGINAL MATRIX
# ============================================================

def reconstruct_matrix(
    U: np.ndarray,
    singular_values: np.ndarray,
    Vt: np.ndarray
) -> np.ndarray:

    Sigma = np.diag(singular_values)

    reconstructed = U @ Sigma @ Vt

    return reconstructed


# ============================================================
# 4. CALCULATE MATRIX RANK FROM SINGULAR VALUES
# ============================================================

def calculate_rank(
    singular_values: np.ndarray,
    matrix_shape: tuple[int, int]
) -> int:

    if singular_values.size == 0:
        return 0

    tolerance = (
        max(matrix_shape)
        * np.finfo(float).eps
        * singular_values[0]
    )

    rank = np.sum(singular_values > tolerance)

    return int(rank)


# ============================================================
# 5. LOW-RANK APPROXIMATION
# ============================================================

def low_rank_approximation(
    U: np.ndarray,
    singular_values: np.ndarray,
    Vt: np.ndarray,
    k: int
) -> np.ndarray:

    if not isinstance(k, int):
        raise TypeError("k must be an integer.")

    if k < 1 or k > len(singular_values):
        raise ValueError(
            "k must be between 1 and the number of singular values."
        )

    # Retain only the first k components.

    U_k = U[:, :k]

    Sigma_k = np.diag(
        singular_values[:k]
    )

    Vt_k = Vt[:k, :]

    approximation = U_k @ Sigma_k @ Vt_k

    return approximation


# ============================================================
# 6. MOORE-PENROSE PSEUDOINVERSE
# ============================================================

def calculate_pseudoinverse(
    U: np.ndarray,
    singular_values: np.ndarray,
    Vt: np.ndarray,
    matrix_shape: tuple[int, int]
) -> np.ndarray:

    # Use the same numerical tolerance as matrix rank.
    tolerance = (
        max(matrix_shape)
        * np.finfo(float).eps
        * singular_values[0]
    )

    inverse_values = np.zeros_like(singular_values)

    nonzero_mask = singular_values > tolerance

    inverse_values[nonzero_mask] = (
        1.0 / singular_values[nonzero_mask]
    )

    Sigma_pinv = np.diag(inverse_values)

    # A+ = V @ Sigma+ @ U.T

    pseudoinverse = (
        Vt.T
        @ Sigma_pinv
        @ U.T
    )

    return pseudoinverse


# ============================================================
# 7. DEMONSTRATE SVD
# ============================================================

def demonstrate_svd() -> None:

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    print("\nORIGINAL MATRIX A:")
    print(A)

    print("\nOriginal shape:", A.shape)

    U, singular_values, Vt = calculate_svd(A)

    Sigma = np.diag(singular_values)

    print("\nLEFT SINGULAR VECTOR MATRIX U:")
    print(U)

    print("\nSINGULAR VALUES:")
    print(singular_values)

    print("\nDIAGONAL MATRIX SIGMA:")
    print(Sigma)

    print("\nRIGHT SINGULAR VECTOR TRANSPOSE V.T:")
    print(Vt)

    print("\nMatrix shapes:")
    print("U:", U.shape)
    print("Sigma:", Sigma.shape)
    print("V.T:", Vt.shape)

    reconstructed = reconstruct_matrix(
        U,
        singular_values,
        Vt
    )

    print("\nRECONSTRUCTED MATRIX:")
    print(reconstructed)

    assert np.allclose(
        reconstructed,
        A,
        atol=1e-10
    )

    print("\nSVD reconstruction successful!")


# ============================================================
# 8. VERIFY ORTHOGONALITY
# ============================================================

def demonstrate_orthogonality() -> None:

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    U, _singular_values, Vt = calculate_svd(A)

    print("\nORTHOGONALITY CHECK")

    # U has orthonormal columns.
    U_check = U.T @ U

    # V has orthonormal columns, so V.T @ V = I.
    V_check = Vt @ Vt.T

    print("\nU.T @ U:")
    print(U_check)

    print("\nV.T @ V:")
    print(V_check)

    assert np.allclose(
        U_check,
        np.eye(U.shape[1])
    )

    assert np.allclose(
        V_check,
        np.eye(Vt.shape[0])
    )


# ============================================================
# 9. MATRIX RANK
# ============================================================

def demonstrate_rank() -> None:

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    _U, singular_values, _Vt = calculate_svd(A)

    rank = calculate_rank(
        singular_values,
        A.shape
    )

    print("\nMATRIX RANK")

    print("Singular values:", singular_values)
    print("Rank from SVD:", rank)
    print("Rank from NumPy:", np.linalg.matrix_rank(A))

    assert rank == np.linalg.matrix_rank(A)


# ============================================================
# 10. LOW-RANK APPROXIMATION
# ============================================================

def demonstrate_low_rank_approximation() -> None:

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    U, singular_values, Vt = calculate_svd(A)

    k = 1

    A_approx = low_rank_approximation(
        U,
        singular_values,
        Vt,
        k
    )

    error = np.linalg.norm(
        A - A_approx,
        ord="fro"
    )

    print("\nLOW-RANK APPROXIMATION")

    print("Original matrix:")
    print(A)

    print(f"\nRank-{k} approximation:")
    print(A_approx)

    print("\nReconstruction error:", error)

    assert A_approx.shape == A.shape
    assert error > 0

    # A rank-1 approximation is generated
    # using only the largest singular component.
    assert np.linalg.matrix_rank(A_approx) <= k


# ============================================================
# 11. PSEUDOINVERSE
# ============================================================

def demonstrate_pseudoinverse() -> None:

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    U, singular_values, Vt = calculate_svd(A)

    A_pinv = calculate_pseudoinverse(
        U,
        singular_values,
        Vt,
        A.shape
    )

    numpy_pinv = np.linalg.pinv(A)

    print("\nMOORE-PENROSE PSEUDOINVERSE")

    print("A shape:", A.shape)

    print("\nPseudoinverse:")
    print(A_pinv)

    print("\nNumPy pseudoinverse:")
    print(numpy_pinv)

    # Moore-Penrose verification:
    # A @ A+ @ A = A

    reconstructed = A @ A_pinv @ A

    print("\nA @ A+ @ A:")
    print(reconstructed)

    assert np.allclose(
        A_pinv,
        numpy_pinv,
        atol=1e-10
    )

    assert np.allclose(
        reconstructed,
        A,
        atol=1e-10
    )


# ============================================================
# 12. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 09: SINGULAR VALUE DECOMPOSITION")
    print("=" * 65)

    demonstrate_svd()

    demonstrate_orthogonality()

    demonstrate_rank()

    demonstrate_low_rank_approximation()

    demonstrate_pseudoinverse()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ], dtype=float)

    U, singular_values, Vt = calculate_svd(A)

    reconstructed = reconstruct_matrix(
        U,
        singular_values,
        Vt
    )

    assert np.allclose(A, reconstructed)

    assert np.all(
        singular_values >= 0
    )

    assert np.all(
        singular_values[:-1] >= singular_values[1:]
    )

    assert np.allclose(
        U.T @ U,
        np.eye(U.shape[1])
    )

    assert np.allclose(
        Vt @ Vt.T,
        np.eye(Vt.shape[0])
    )

    assert calculate_rank(
        singular_values,
        A.shape
    ) == 2

    print("\n" + "=" * 65)
    print("ALL SVD CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
