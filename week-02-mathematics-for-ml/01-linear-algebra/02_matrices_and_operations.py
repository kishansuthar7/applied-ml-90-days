
"""
Lesson 02: Matrices and Matrix Operations

Mathematics for Machine Learning

Topics:
1. Matrix creation
2. Dimensions and shape
3. Indexing and slicing
4. Addition and subtraction
5. Scalar multiplication
6. Transpose
7. Matrix multiplication
8. Matrix-vector multiplication
9. Special matrices
10. Linear regression batch predictions
"""

import numpy as np


def validate_matrix(matrix, name="matrix"):
    """Convert input to a valid finite 2D numerical matrix."""

    try:
        matrix = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain valid numerical values."
        ) from exc

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")

    if matrix.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values.")

    return matrix


def matrix_add(A, B):
    """Add two matrices with equal shapes."""

    A = validate_matrix(A, "A")
    B = validate_matrix(B, "B")

    if A.shape != B.shape:
        raise ValueError("Matrix shapes must be equal for addition.")

    return A + B


def matrix_subtract(A, B):
    """Subtract two matrices with equal shapes."""

    A = validate_matrix(A, "A")
    B = validate_matrix(B, "B")

    if A.shape != B.shape:
        raise ValueError("Matrix shapes must be equal for subtraction.")

    return A - B


def scalar_multiply_matrix(scalar, A):
    """Multiply a matrix by a scalar."""

    if isinstance(scalar, bool) or not np.isscalar(scalar):
        raise ValueError("Scalar must be a single numerical value.")

    scalar = float(scalar)

    if not np.isfinite(scalar):
        raise ValueError("Scalar must be finite.")

    A = validate_matrix(A)

    return scalar * A


def transpose_matrix(A):
    """Return the transpose of a matrix."""

    A = validate_matrix(A)

    return A.T


def matrix_multiply(A, B):
    """Multiply two compatible matrices."""

    A = validate_matrix(A, "A")
    B = validate_matrix(B, "B")

    if A.shape[1] != B.shape[0]:
        raise ValueError(
            "Matrix multiplication dimensions are incompatible."
        )

    return A @ B


def matrix_vector_multiply(A, vector):
    """Multiply a matrix by a compatible one-dimensional vector."""

    A = validate_matrix(A, "A")
    vector = np.asarray(vector, dtype=np.float64)

    if vector.ndim != 1:
        raise ValueError("Input vector must be one-dimensional.")

    if vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError("Vector must contain finite numerical values.")

    if A.shape[1] != vector.shape[0]:
        raise ValueError("Matrix columns must match vector length.")

    return A @ vector


def linear_regression_batch_predict(X, weights, bias):
    """Calculate predictions for multiple observations."""

    X = validate_matrix(X, "X")
    weights = np.asarray(weights, dtype=np.float64)

    if weights.ndim != 1 or weights.size != X.shape[1]:
        raise ValueError("Weight dimensions must match feature columns.")

    if not np.all(np.isfinite(weights)):
        raise ValueError("Weights must contain finite values.")

    bias = float(bias)

    if not np.isfinite(bias):
        raise ValueError("Bias must be finite.")

    return X @ weights + bias


def run_demonstration():
    """Demonstrate matrix operations and ML applications."""

    print("=" * 60)
    print("       MATHEMATICS FOR MACHINE LEARNING")
    print("          LESSON 02: MATRICES")
    print("=" * 60)

    # 1. Matrix creation
    A = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    print("\n[1] MATRIX INFORMATION")
    print(A)
    print("Shape:", A.shape)
    print("Dimensions:", A.ndim)
    print("Total elements:", A.size)

    # 2. Matrix indexing and slicing
    print("\n[2] MATRIX INDEXING")
    print("Element at row 0, column 1:", A[0, 1])
    print("First row:", A[0, :])
    print("Second column:", A[:, 1])
    print("First two columns:")
    print(A[:, 0:2])

    # 3. Addition and subtraction
    B = np.array([
        [10, 20, 30],
        [40, 50, 60]
    ])

    print("\n[3] MATRIX ADDITION")
    print(matrix_add(A, B))

    print("\nMATRIX SUBTRACTION")
    print(matrix_subtract(B, A))

    # 4. Scalar multiplication
    print("\n[4] SCALAR MULTIPLICATION")
    print(scalar_multiply_matrix(3, A))

    # 5. Transpose
    print("\n[5] MATRIX TRANSPOSE")
    print(A.T)

    print("Original shape:", A.shape)
    print("Transpose shape:", A.T.shape)

    # 6. Matrix multiplication
    C = np.array([
        [7, 8],
        [9, 10],
        [11, 12]
    ])

    print("\n[6] MATRIX MULTIPLICATION")
    print(matrix_multiply(A, C))

    # 7. Element-wise vs matrix multiplication
    P = np.array([
        [1, 2],
        [3, 4]
    ])

    Q = np.array([
        [5, 6],
        [7, 8]
    ])

    print("\n[7] ELEMENT-WISE MULTIPLICATION")
    print(P * Q)

    print("\nMATRIX MULTIPLICATION")
    print(P @ Q)

    # 8. Matrix-vector multiplication
    print("\n[8] MATRIX-VECTOR MULTIPLICATION")

    matrix = np.array([
        [1, 2],
        [3, 4]
    ])

    vector = np.array([5, 6])

    print(matrix_vector_multiply(matrix, vector))

    # 9. Special matrices
    print("\n[9] SPECIAL MATRICES")

    print("Zero matrix:")
    print(np.zeros((2, 2)))

    print("\nIdentity matrix:")
    print(np.eye(3))

    print("\nDiagonal matrix:")
    print(np.diag([2, 5, 7]))

    # 10. Linear regression batch predictions
    print("\n[10] LINEAR REGRESSION BATCH PREDICTIONS")

    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    weights = np.array([0.5, 1.5])
    bias = 2

    predictions = linear_regression_batch_predict(
        X, weights, bias
    )

    print("Feature matrix:")
    print(X)

    print("Weights:", weights)
    print("Bias:", bias)

    print("Predictions:", predictions)

    # 11. Self-checks
    assert np.allclose(matrix_add(P, Q), [[6, 8], [10, 12]])

    assert np.allclose(
        matrix_subtract(Q, P),
        [[4, 4], [4, 4]]
    )

    assert np.allclose(
        transpose_matrix(A),
        [[1, 4], [2, 5], [3, 6]]
    )

    assert np.allclose(
        matrix_multiply(A, C),
        [[58, 64], [139, 154]]
    )

    assert np.allclose(
        matrix_vector_multiply(matrix, vector),
        [17, 39]
    )

    assert np.allclose(predictions, [5.5, 9.5, 13.5])

    assert np.allclose(
        matrix_multiply(np.eye(2), P),
        P
    )

    print("\n" + "=" * 60)
    print("ALL MATRIX SELF-CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_demonstration()
