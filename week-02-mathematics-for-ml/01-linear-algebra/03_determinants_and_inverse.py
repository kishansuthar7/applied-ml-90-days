
"""
Lesson 03: Determinants and Matrix Inverse

Mathematics for Machine Learning.

Concepts:
1. Matrix multiplication properties
2. Determinants
3. Singular and non-singular matrices
4. Matrix inverse
5. Linear equation solving
6. Linear regression using least squares
"""

import numpy as np


def validate_square_matrix(matrix, name="matrix"):
    """Validate and return a non-empty finite square matrix."""

    try:
        matrix = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain numerical values."
        ) from exc

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional.")

    if matrix.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty.")

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values.")

    return matrix


def calculate_determinant(matrix):
    """Calculate the determinant of a square matrix."""

    matrix = validate_square_matrix(matrix)

    return float(np.linalg.det(matrix))


def is_singular(matrix):
    """Determine numerical singularity using matrix rank."""

    matrix = validate_square_matrix(matrix)

    return np.linalg.matrix_rank(matrix) < matrix.shape[0]


def calculate_inverse(matrix):
    """Calculate the inverse of a non-singular square matrix."""

    matrix = validate_square_matrix(matrix)

    if is_singular(matrix):
        raise ValueError("Singular matrix has no inverse.")

    return np.linalg.inv(matrix)


def verify_inverse(matrix, inverse):
    """Verify whether matrix and inverse multiply to identity."""

    matrix = validate_square_matrix(matrix)
    inverse = validate_square_matrix(inverse, "inverse")

    if inverse.shape != matrix.shape:
        return False

    identity = np.eye(matrix.shape[0])

    return (
        np.allclose(matrix @ inverse, identity)
        and np.allclose(inverse @ matrix, identity)
    )


def solve_linear_system(matrix, constants):
    """Solve Ax=b without explicitly calculating A inverse."""

    matrix = validate_square_matrix(matrix)

    constants = np.asarray(constants, dtype=np.float64)

    if constants.ndim != 1:
        raise ValueError("Constants must be a one-dimensional vector.")

    if constants.shape[0] != matrix.shape[0]:
        raise ValueError("Constant vector size must match matrix rows.")

    if not np.all(np.isfinite(constants)):
        raise ValueError("Constants must contain finite values.")

    return np.linalg.solve(matrix, constants)


def verify_linear_solution(matrix, solution, constants):
    """Verify that Ax approximately equals b."""

    return np.allclose(matrix @ solution, constants)


def demonstrate_matrix_properties():
    """Demonstrate basic matrix multiplication properties."""

    A = np.array([[2, 3], [4, 5]], dtype=float)
    B = np.array([[1, 2], [3, 4]], dtype=float)
    C = np.array([[2, 0], [1, 2]], dtype=float)

    print("\n[1] MATRIX MULTIPLICATION PROPERTIES")

    print("AB:")
    print(A @ B)

    print("BA:")
    print(B @ A)

    print("AB equals BA:", np.allclose(A @ B, B @ A))

    left = (A @ B) @ C
    right = A @ (B @ C)

    print("Associative property:", np.allclose(left, right))

    print(
        "Transpose property:",
        np.allclose((A @ B).T, B.T @ A.T)
    )


def demonstrate_determinants():
    """Demonstrate 2x2 and 3x3 determinants."""

    A = np.array([
        [2, 3],
        [4, 5]
    ], dtype=float)

    B = np.array([
        [1, 2, 3],
        [0, 1, 4],
        [5, 6, 0]
    ], dtype=float)

    print("\n[2] DETERMINANTS")

    print("2x2 determinant:", calculate_determinant(A))
    print("3x3 determinant:", calculate_determinant(B))


def demonstrate_singular_matrices():
    """Compare singular and non-singular matrices."""

    singular = np.array([
        [1, 2],
        [2, 4]
    ], dtype=float)

    non_singular = np.array([
        [2, 3],
        [4, 5]
    ], dtype=float)

    print("\n[3] MATRIX CLASSIFICATION")

    print("Singular determinant:", calculate_determinant(singular))
    print("Is singular:", is_singular(singular))

    print(
        "Non-singular determinant:",
        calculate_determinant(non_singular)
    )
    print("Is singular:", is_singular(non_singular))


def demonstrate_inverse():
    """Calculate and verify a matrix inverse."""

    A = np.array([
        [2, 3],
        [4, 5]
    ], dtype=float)

    inverse = calculate_inverse(A)

    print("\n[4] MATRIX INVERSE")
    print("Original matrix:")
    print(A)

    print("Inverse matrix:")
    print(inverse)

    print("A multiplied by inverse:")
    print(A @ inverse)

    print("Inverse verification:", verify_inverse(A, inverse))


def demonstrate_linear_system():
    """Solve a system of linear equations."""

    A = np.array([
        [2, 1],
        [1, 3]
    ], dtype=float)

    b = np.array([5, 7], dtype=float)

    solution = solve_linear_system(A, b)

    print("\n[5] LINEAR EQUATION SOLVING")
    print("Solution [x, y]:", solution)

    print(
        "Solution verification:",
        verify_linear_solution(A, solution, b)
    )


def demonstrate_linear_regression():
    """Demonstrate least-squares parameter estimation."""

    X = np.array([
        [1, 1],
        [1, 2],
        [1, 3]
    ], dtype=float)

    y = np.array([2, 4, 6], dtype=float)

    weights = np.linalg.lstsq(X, y, rcond=None)[0]

    predictions = X @ weights

    print("\n[6] LINEAR REGRESSION")
    print("Model parameters [bias, slope]:", weights)
    print("Predictions:", predictions)


def run_self_checks():
    """Run numerical checks for the implemented concepts."""

    A = np.array([
        [2, 3],
        [4, 5]
    ], dtype=float)

    B = np.array([
        [1, 2],
        [3, 4]
    ], dtype=float)

    inverse = calculate_inverse(A)

    singular = np.array([
        [1, 2],
        [2, 4]
    ], dtype=float)

    solution = solve_linear_system(
        np.array([[2, 1], [1, 3]], dtype=float),
        np.array([5, 7], dtype=float)
    )

    assert np.isclose(calculate_determinant(A), -2)
    assert np.allclose(A @ B, [[11, 16], [19, 28]])
    assert verify_inverse(A, inverse)
    assert is_singular(singular)
    assert np.allclose(solution, [1.6, 1.8])

    try:
        calculate_inverse(singular)
    except ValueError:
        pass
    else:
        raise AssertionError("Singular matrix inverse was not rejected.")

    print("\nALL DETERMINANT AND INVERSE CHECKS PASSED!")


def main():
    print("=" * 65)
    print("       MATHEMATICS FOR MACHINE LEARNING")
    print("       LESSON 03: DETERMINANTS AND INVERSE")
    print("=" * 65)

    demonstrate_matrix_properties()
    demonstrate_determinants()
    demonstrate_singular_matrices()
    demonstrate_inverse()
    demonstrate_linear_system()
    demonstrate_linear_regression()
    run_self_checks()


if __name__ == "__main__":
    main()
