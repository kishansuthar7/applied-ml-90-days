
"""
MATHEMATICS FOR MACHINE LEARNING
LESSON 08: DIAGONALIZATION OF MATRICES

Topics:
1. Matrix diagonalization
2. P, D and inverse of P
3. Matrix reconstruction
4. Diagonalizability condition
5. Matrix powers
6. Symmetric matrix diagonalization
7. Detecting non-diagonalizable matrices
"""

import numpy as np

# ============================================================
# 1. VALIDATE SQUARE MATRIX
# ============================================================

def validate_square_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate a square matrix."""

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Matrix must be two-dimensional.")

    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError("Matrix must be square.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain finite values.")

    return matrix


# ============================================================
# 2. DIAGONALIZE MATRIX
# ============================================================

def diagonalize_matrix(matrix: np.ndarray):
    """
    Perform matrix diagonalization.

    A = P @ D @ P_inverse

    P contains independent eigenvectors as columns.
    D contains corresponding eigenvalues on the diagonal.
    """

    matrix = validate_square_matrix(matrix)

    eigenvalues, P = np.linalg.eig(matrix)

    # A matrix is diagonalizable if its eigenvector
    # matrix has full rank.
    eigenvector_rank = np.linalg.matrix_rank(P)

    if eigenvector_rank != matrix.shape[0]:
        raise ValueError(
            "Matrix is not diagonalizable: "
            "it does not have enough linearly independent eigenvectors."
        )

    # Construct diagonal matrix from eigenvalues.
    D = np.diag(eigenvalues)

    # Calculate inverse of eigenvector matrix.
    P_inverse = np.linalg.inv(P)

    # Reconstruct original matrix.
    reconstructed = P @ D @ P_inverse

    if not np.allclose(reconstructed, matrix, atol=1e-10):
        raise ArithmeticError(
            "Matrix reconstruction verification failed."
        )

    return eigenvalues, P, D, P_inverse, reconstructed


# ============================================================
# 3. DEMONSTRATE MATRIX DIAGONALIZATION
# ============================================================

def demonstrate_diagonalization() -> None:

    A = np.array([
        [4, 1],
        [2, 3]
    ], dtype=float)

    print("\nORIGINAL MATRIX A:")
    print(A)

    eigenvalues, P, D, P_inverse, reconstructed = (
        diagonalize_matrix(A)
    )

    print("\nEIGENVALUES:")
    print(eigenvalues)

    print("\nEIGENVECTOR MATRIX P:")
    print(P)

    print("\nDIAGONAL MATRIX D:")
    print(D)

    print("\nINVERSE OF P:")
    print(P_inverse)

    print("\nRECONSTRUCTED MATRIX:")
    print(reconstructed)

    print("\nP @ D @ P_inverse:")
    print(P @ D @ P_inverse)

    assert np.allclose(reconstructed, A)

    print("\nDiagonalization successful!")


# ============================================================
# 4. VERIFY MATRIX POWERS
# ============================================================

def demonstrate_matrix_powers() -> None:

    A = np.array([
        [4, 1],
        [2, 3]
    ], dtype=float)

    _, P, D, P_inverse, _ = diagonalize_matrix(A)

    power = 3

    # Direct matrix power.
    direct_power = np.linalg.matrix_power(A, power)

    # Matrix power using diagonalization.
    diagonal_power = np.linalg.matrix_power(D, power)

    reconstructed_power = (
        P @ diagonal_power @ P_inverse
    )

    print("\nMATRIX POWER")

    print("Power:", power)

    print("\nDirect A^3:")
    print(direct_power)

    print("\nD^3:")
    print(diagonal_power)

    print("\nP @ D^3 @ P_inverse:")
    print(reconstructed_power)

    assert np.allclose(
        direct_power,
        reconstructed_power,
        atol=1e-10
    )

    print("\nMatrix power verification successful!")


# ============================================================
# 5. SYMMETRIC MATRIX ORTHOGONAL DIAGONALIZATION
# ============================================================

def demonstrate_symmetric_diagonalization() -> None:

    A = np.array([
        [2, 1],
        [1, 2]
    ], dtype=float)

    print("\nSYMMETRIC MATRIX:")

    print(A)

    if not np.allclose(A, A.T):
        raise ValueError("Matrix is not symmetric.")

    # eigh is designed for symmetric matrices.
    eigenvalues, Q = np.linalg.eigh(A)

    D = np.diag(eigenvalues)

    Q_transpose = Q.T

    reconstructed = Q @ D @ Q_transpose

    print("\nEigenvalues:")
    print(eigenvalues)

    print("\nOrthogonal Eigenvector Matrix Q:")
    print(Q)

    print("\nDiagonal Matrix D:")
    print(D)

    print("\nQ.T @ Q:")
    print(Q.T @ Q)

    print("\nReconstructed Matrix:")
    print(reconstructed)

    # Q must be an orthogonal matrix.
    assert np.allclose(
        Q.T @ Q,
        np.eye(A.shape[0])
    )

    # Verify A = Q @ D @ Q.T.
    assert np.allclose(
        reconstructed,
        A,
        atol=1e-10
    )

    print("\nOrthogonal diagonalization successful!")


# ============================================================
# 6. DETECT NON-DIAGONALIZABLE MATRIX
# ============================================================

def demonstrate_non_diagonalizable_matrix() -> None:

    A = np.array([
        [1, 1],
        [0, 1]
    ], dtype=float)

    print("\nNON-DIAGONALIZABLE MATRIX:")
    print(A)

    eigenvalues, eigenvectors = np.linalg.eig(A)

    rank = np.linalg.matrix_rank(eigenvectors)

    print("\nEigenvalues:")
    print(eigenvalues)

    print("\nEigenvector Matrix:")
    print(eigenvectors)

    print("\nEigenvector Matrix Rank:", rank)

    print("Required Rank:", A.shape[0])

    try:
        diagonalize_matrix(A)

    except ValueError as error:
        print("\nDiagonalization failed as expected:")
        print(error)

    else:
        raise AssertionError(
            "Expected this matrix to be non-diagonalizable."
        )


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 08: DIAGONALIZATION OF MATRICES")
    print("=" * 65)

    demonstrate_diagonalization()

    demonstrate_matrix_powers()

    demonstrate_symmetric_diagonalization()

    demonstrate_non_diagonalizable_matrix()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    A = np.array([
        [4, 1],
        [2, 3]
    ], dtype=float)

    eigenvalues, P, D, P_inverse, _reconstructed = (
        diagonalize_matrix(A)
    )

    # Known eigenvalues are 2 and 5.
    assert np.allclose(
        np.sort(eigenvalues),
        [2, 5]
    )

    # Eigenvector matrix must be invertible.
    assert np.linalg.matrix_rank(P) == 2

    # Matrix reconstruction.
    assert np.allclose(
        A,
        P @ D @ P_inverse
    )

    # Matrix power verification.
    direct = np.linalg.matrix_power(A, 3)

    diagonalized = (
        P
        @ np.linalg.matrix_power(D, 3)
        @ P_inverse
    )

    assert np.allclose(
        direct,
        diagonalized
    )

    print("\n" + "=" * 65)
    print("ALL MATRIX DIAGONALIZATION CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
