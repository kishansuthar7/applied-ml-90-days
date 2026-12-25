
"""
MATHEMATICS FOR MACHINE LEARNING
LESSON 07: EIGENVALUES AND EIGENVECTORS

Topics:
1. Eigenvalues and eigenvectors
2. Eigenvalue equation
3. Numerical verification
4. Trace and determinant properties
5. Symmetric matrices and orthogonality
6. Singular matrices and zero eigenvalues
"""

import numpy as np

# ============================================================
# 1. VALIDATE SQUARE MATRIX
# ============================================================

def validate_square_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate a square matrix and return a float array."""

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")

    rows, columns = matrix.shape

    if rows != columns:
        raise ValueError("Eigenvalue calculation requires a square matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain finite values.")

    return matrix


# ============================================================
# 2. CALCULATE EIGENVALUES AND EIGENVECTORS
# ============================================================

def calculate_eigenvalues_and_vectors(
    matrix: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    matrix = validate_square_matrix(matrix)

    eigenvalues, eigenvectors = np.linalg.eig(matrix)

    return eigenvalues, eigenvectors


# ============================================================
# 3. VERIFY EIGENVALUE EQUATION
# ============================================================

def verify_eigenpairs(
    matrix: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray
) -> None:

    print("\nEIGENPAIR VERIFICATION")

    for index in range(len(eigenvalues)):

        eigenvalue = eigenvalues[index]

        # Each column represents one eigenvector.
        eigenvector = eigenvectors[:, index]

        # Left-hand side: A @ v
        left_side = matrix @ eigenvector

        # Right-hand side: lambda * v
        right_side = eigenvalue * eigenvector

        residual = np.linalg.norm(
            left_side - right_side
        )

        print(f"\nEigenvalue {index + 1}: {eigenvalue}")
        print("Eigenvector:", eigenvector)
        print("A @ v:", left_side)
        print("lambda * v:", right_side)
        print("Residual:", residual)

        assert np.allclose(
            left_side,
            right_side,
            atol=1e-10
        )


# ============================================================
# 4. TRACE AND DETERMINANT PROPERTIES
# ============================================================

def demonstrate_trace_and_determinant(
    matrix: np.ndarray,
    eigenvalues: np.ndarray
) -> None:

    print("\nTRACE AND DETERMINANT")

    matrix_trace = np.trace(matrix)
    eigenvalue_sum = np.sum(eigenvalues)

    matrix_determinant = np.linalg.det(matrix)
    eigenvalue_product = np.prod(eigenvalues)

    print("Matrix trace:", matrix_trace)
    print("Sum of eigenvalues:", eigenvalue_sum)

    print("\nMatrix determinant:", matrix_determinant)
    print("Product of eigenvalues:", eigenvalue_product)

    assert np.allclose(
        matrix_trace,
        eigenvalue_sum
    )

    assert np.allclose(
        matrix_determinant,
        eigenvalue_product
    )


# ============================================================
# 5. SYMMETRIC MATRIX AND ORTHOGONAL EIGENVECTORS
# ============================================================

def demonstrate_symmetric_matrix() -> None:

    symmetric_matrix = np.array([
        [2, 1],
        [1, 2]
    ], dtype=float)

    print("\nSYMMETRIC MATRIX")

    print("Matrix:\n", symmetric_matrix)

    # eigvalsh/eigh are designed for symmetric matrices.
    eigenvalues, eigenvectors = np.linalg.eigh(
        symmetric_matrix
    )

    print("\nEigenvalues:", eigenvalues)
    print("Eigenvectors:\n", eigenvectors)

    # Orthonormal eigenvectors have V.T @ V = Identity.
    orthogonality_check = (
        eigenvectors.T @ eigenvectors
    )

    print("\nV.T @ V:\n", orthogonality_check)

    assert np.allclose(
        orthogonality_check,
        np.eye(2)
    )

    # Reconstruct the original matrix:
    # A = Q @ D @ Q.T

    diagonal_matrix = np.diag(eigenvalues)

    reconstructed_matrix = (
        eigenvectors
        @ diagonal_matrix
        @ eigenvectors.T
    )

    print("\nReconstructed matrix:\n", reconstructed_matrix)

    assert np.allclose(
        symmetric_matrix,
        reconstructed_matrix
    )


# ============================================================
# 6. SINGULAR MATRIX AND ZERO EIGENVALUE
# ============================================================

def demonstrate_singular_matrix() -> None:

    singular_matrix = np.array([
        [1, 2],
        [2, 4]
    ], dtype=float)

    eigenvalues = np.linalg.eigvals(singular_matrix)

    determinant = np.linalg.det(singular_matrix)

    print("\nSINGULAR MATRIX")

    print("Matrix:\n", singular_matrix)
    print("Eigenvalues:", eigenvalues)
    print("Determinant:", determinant)

    has_zero_eigenvalue = np.any(
        np.isclose(eigenvalues, 0)
    )

    print("Has zero eigenvalue:", has_zero_eigenvalue)

    assert has_zero_eigenvalue
    assert np.isclose(determinant, 0)


# ============================================================
# 7. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 07: EIGENVALUES AND EIGENVECTORS")
    print("=" * 65)

    matrix = np.array([
        [4, 1],
        [2, 3]
    ], dtype=float)

    print("\nORIGINAL MATRIX:\n", matrix)

    eigenvalues, eigenvectors = (
        calculate_eigenvalues_and_vectors(matrix)
    )

    print("\nEIGENVALUES:", eigenvalues)
    print("EIGENVECTORS:\n", eigenvectors)

    verify_eigenpairs(
        matrix,
        eigenvalues,
        eigenvectors
    )

    demonstrate_trace_and_determinant(
        matrix,
        eigenvalues
    )

    demonstrate_symmetric_matrix()

    demonstrate_singular_matrix()

    # ========================================================
    # SELF-CHECKS
    # ========================================================

    # The known eigenvalues are 5 and 2.
    assert np.allclose(
        np.sort(eigenvalues),
        [2, 5]
    )

    # The trace must equal the sum of eigenvalues.
    assert np.isclose(
        np.trace(matrix),
        np.sum(eigenvalues)
    )

    # The determinant must equal the product of eigenvalues.
    assert np.isclose(
        np.linalg.det(matrix),
        np.prod(eigenvalues)
    )

    print("\n" + "=" * 65)
    print("ALL EIGENVALUE AND EIGENVECTOR CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
