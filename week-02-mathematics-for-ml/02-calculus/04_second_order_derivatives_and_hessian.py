
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 04

Topics:
1. Second-order derivatives
2. Multivariable Hessian matrix
3. Analytical Hessian
4. Numerical Hessian
5. Hessian symmetry
6. Eigenvalue-based classification
7. Local minimum, maximum and saddle points
8. Newton's method

Implementation: NumPy
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_point(point: np.ndarray) -> np.ndarray:
    """Validate a finite one-dimensional point."""

    point = np.asarray(point, dtype=float)

    if point.ndim != 1:
        raise ValueError("Point must be one-dimensional.")

    if point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError("Point must be non-empty and finite.")

    return point


# ============================================================
# 2. FUNCTIONS FOR OPTIMIZATION EXAMPLES
# ============================================================

def mixed_quadratic(point: np.ndarray) -> float:
    """
    f(x, y) = x^2 + 3xy + 2y^2

    Hessian:
    [[2, 3],
     [3, 4]]
    """

    x, y = validate_point(point)

    return float(x**2 + 3*x*y + 2*y**2)


def minimum_function(point: np.ndarray) -> float:
    """f(x, y) = x^2 + 2y^2"""

    x, y = validate_point(point)

    return float(x**2 + 2*y**2)


def maximum_function(point: np.ndarray) -> float:
    """f(x, y) = -x^2 - 2y^2"""

    x, y = validate_point(point)

    return float(-x**2 - 2*y**2)


def saddle_function(point: np.ndarray) -> float:
    """f(x, y) = x^2 - y^2"""

    x, y = validate_point(point)

    return float(x**2 - y**2)


# ============================================================
# 3. ANALYTICAL GRADIENTS
# ============================================================

def mixed_quadratic_gradient(point: np.ndarray) -> np.ndarray:

    x, y = validate_point(point)

    return np.array([
        2*x + 3*y,
        3*x + 4*y
    ])


def minimum_gradient(point: np.ndarray) -> np.ndarray:

    x, y = validate_point(point)

    return np.array([
        2*x,
        4*y
    ])


def maximum_gradient(point: np.ndarray) -> np.ndarray:

    x, y = validate_point(point)

    return np.array([
        -2*x,
        -4*y
    ])


def saddle_gradient(point: np.ndarray) -> np.ndarray:

    x, y = validate_point(point)

    return np.array([
        2*x,
        -2*y
    ])


# ============================================================
# 4. ANALYTICAL HESSIAN MATRICES
# ============================================================

def mixed_quadratic_hessian() -> np.ndarray:

    return np.array([
        [2, 3],
        [3, 4]
    ], dtype=float)


def minimum_hessian() -> np.ndarray:

    return np.array([
        [2, 0],
        [0, 4]
    ], dtype=float)


def maximum_hessian() -> np.ndarray:

    return np.array([
        [-2, 0],
        [0, -4]
    ], dtype=float)


def saddle_hessian() -> np.ndarray:

    return np.array([
        [2, 0],
        [0, -2]
    ], dtype=float)


# ============================================================
# 5. NUMERICAL GRADIENT
# ============================================================

def numerical_gradient(
    function,
    point: np.ndarray,
    h: float = 1e-5
) -> np.ndarray:
    """Calculate numerical gradient using central differences."""

    point = validate_point(point)

    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite.")

    gradient = np.zeros_like(point)

    for index in range(point.size):

        point_plus = point.copy()
        point_minus = point.copy()

        point_plus[index] += h
        point_minus[index] -= h

        gradient[index] = (
            function(point_plus) - function(point_minus)
        ) / (2*h)

    return gradient


# ============================================================
# 6. NUMERICAL HESSIAN
# ============================================================

def numerical_hessian(
    function,
    point: np.ndarray,
    h: float = 1e-4
) -> np.ndarray:
    """
    Calculate the Hessian numerically.

    Approach:
    Calculate numerical gradients at x + h*e_j
    and x - h*e_j.

    Each column represents differentiation of
    the gradient with respect to one variable.
    """

    point = validate_point(point)

    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite.")

    dimension = point.size

    hessian = np.zeros(
        (dimension, dimension),
        dtype=float
    )

    for column in range(dimension):

        point_plus = point.copy()
        point_minus = point.copy()

        point_plus[column] += h
        point_minus[column] -= h

        gradient_plus = numerical_gradient(
            function,
            point_plus,
            h=h
        )

        gradient_minus = numerical_gradient(
            function,
            point_minus,
            h=h
        )

        hessian[:, column] = (
            gradient_plus - gradient_minus
        ) / (2*h)

    return hessian


# ============================================================
# 7. HESSIAN EIGENVALUE CLASSIFICATION
# ============================================================

def classify_stationary_point(
    function_gradient,
    hessian: np.ndarray,
    point: np.ndarray,
    tolerance: float = 1e-8
) -> tuple[str, np.ndarray]:
    """
    Classify a stationary point using Hessian eigenvalues.

    Positive definite -> Local minimum
    Negative definite -> Local maximum
    Indefinite -> Saddle point
    Semidefinite -> Inconclusive

    Classification is performed only after checking
    that the point is stationary.
    """

    point = validate_point(point)

    hessian = np.asarray(hessian, dtype=float)

    if hessian.shape != (point.size, point.size):
        raise ValueError("Hessian dimensions do not match point.")

    if not np.all(np.isfinite(hessian)):
        raise ValueError("Hessian must contain finite values.")

    if not np.allclose(hessian, hessian.T, atol=tolerance):
        raise ValueError("Hessian must be symmetric for this test.")

    if tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    gradient = function_gradient(point)

    if np.linalg.norm(gradient) > tolerance:
        return "Not a stationary point", np.array([])

    eigenvalues = np.linalg.eigvalsh(hessian)

    positive = np.any(eigenvalues > tolerance)
    negative = np.any(eigenvalues < -tolerance)

    if positive and not negative:
        result = "Local minimum"

    elif negative and not positive:
        result = "Local maximum"

    elif positive and negative:
        result = "Saddle point"

    else:
        result = "Inconclusive: Hessian is semidefinite or zero"

    return result, eigenvalues


# ============================================================
# 8. NEWTON'S METHOD
# ============================================================

def newton_step(
    point: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray
) -> np.ndarray:
    """
    Calculate one Newton update:

    H * delta = gradient

    new_point = point - delta

    This implementation assumes the Hessian is invertible.
    """

    point = validate_point(point)

    gradient = np.asarray(gradient, dtype=float)
    hessian = np.asarray(hessian, dtype=float)

    if gradient.shape != point.shape:
        raise ValueError("Gradient shape must match point shape.")

    if hessian.shape != (point.size, point.size):
        raise ValueError("Hessian dimensions do not match point.")

    if not (
        np.all(np.isfinite(gradient))
        and np.all(np.isfinite(hessian))
    ):
        raise ValueError("Inputs must contain finite values.")

    delta = np.linalg.solve(hessian, gradient)

    return point - delta


# ============================================================
# 9. DEMONSTRATE SECOND-ORDER DERIVATIVES
# ============================================================

def demonstrate_second_order_derivatives() -> None:

    print("\n[1] SECOND-ORDER DERIVATIVES")

    print("Function: f(x, y) = x^2 + 3xy + 2y^2")

    print("First derivative w.r.t. x: 2x + 3y")
    print("First derivative w.r.t. y: 3x + 4y")

    print("Second derivative f_xx:", 2)
    print("Second derivative f_yy:", 4)

    print("Mixed derivative f_xy:", 3)
    print("Mixed derivative f_yx:", 3)


# ============================================================
# 10. DEMONSTRATE ANALYTICAL AND NUMERICAL HESSIAN
# ============================================================

def demonstrate_hessian() -> None:

    print("\n[2] HESSIAN MATRIX")

    point = np.array([1.0, 2.0])

    analytical = mixed_quadratic_hessian()

    numerical = numerical_hessian(
        mixed_quadratic,
        point
    )

    print("Evaluation point:", point)

    print("\nAnalytical Hessian:")
    print(analytical)

    print("\nNumerical Hessian:")
    print(numerical)

    print("\nHessian symmetry:")
    print(np.allclose(numerical, numerical.T, atol=1e-7))

    print("\nAnalytical vs numerical:")
    print(np.allclose(analytical, numerical, atol=1e-6))


# ============================================================
# 11. DEMONSTRATE HESSIAN EIGENVALUES
# ============================================================

def demonstrate_classification() -> None:

    print("\n[3] STATIONARY POINT CLASSIFICATION")

    examples = [
        (
            "Minimum",
            minimum_gradient,
            minimum_hessian()
        ),
        (
            "Maximum",
            maximum_gradient,
            maximum_hessian()
        ),
        (
            "Saddle",
            saddle_gradient,
            saddle_hessian()
        ),
        (
            "Mixed quadratic",
            mixed_quadratic_gradient,
            mixed_quadratic_hessian()
        )
    ]

    origin = np.array([0.0, 0.0])

    for name, gradient_function, hessian in examples:

        classification, eigenvalues = (
            classify_stationary_point(
                gradient_function,
                hessian,
                origin
            )
        )

        print(f"\n{name} example:")

        print("Hessian:")
        print(hessian)

        print("Eigenvalues:", eigenvalues)

        print("Classification:", classification)


# ============================================================
# 12. DEMONSTRATE NEWTON'S METHOD
# ============================================================

def demonstrate_newton_method() -> None:

    print("\n[4] NEWTON'S METHOD")

    # Function: f(x, y) = x^2 + 2y^2

    point = np.array([3.0, -2.0])

    gradient = minimum_gradient(point)

    hessian = minimum_hessian()

    old_loss = minimum_function(point)

    new_point = newton_step(
        point,
        gradient,
        hessian
    )

    new_loss = minimum_function(new_point)

    print("Initial point:", point)
    print("Initial gradient:", gradient)
    print("Hessian:")
    print(hessian)

    print("\nUpdated point:", new_point)
    print("Initial function value:", old_loss)
    print("Updated function value:", new_loss)


# ============================================================
# 13. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 04")
    print("SECOND-ORDER DERIVATIVES AND HESSIAN MATRIX")
    print("=" * 70)

    demonstrate_second_order_derivatives()

    demonstrate_hessian()

    demonstrate_classification()

    demonstrate_newton_method()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    point = np.array([1.0, 2.0])

    expected_hessian = np.array([
        [2, 3],
        [3, 4]
    ], dtype=float)

    # Analytical Hessian.
    assert np.allclose(
        mixed_quadratic_hessian(),
        expected_hessian
    )

    # Numerical Hessian.
    assert np.allclose(
        numerical_hessian(mixed_quadratic, point),
        expected_hessian,
        atol=1e-6
    )

    # Hessian symmetry.
    assert np.allclose(
        expected_hessian,
        expected_hessian.T
    )

    # Verify classifications.
    minimum_result, _minimum_eigenvalues = (
        classify_stationary_point(
            minimum_gradient,
            minimum_hessian(),
            np.array([0.0, 0.0])
        )
    )

    maximum_result, _maximum_eigenvalues = (
        classify_stationary_point(
            maximum_gradient,
            maximum_hessian(),
            np.array([0.0, 0.0])
        )
    )

    saddle_result, _saddle_eigenvalues = (
        classify_stationary_point(
            saddle_gradient,
            saddle_hessian(),
            np.array([0.0, 0.0])
        )
    )

    assert minimum_result == "Local minimum"
    assert maximum_result == "Local maximum"
    assert saddle_result == "Saddle point"

    # A non-stationary point cannot be classified.
    non_stationary_result, _ = classify_stationary_point(
        minimum_gradient,
        minimum_hessian(),
        np.array([1.0, 1.0])
    )

    assert non_stationary_result == "Not a stationary point"

    # Newton's method on a convex quadratic.
    initial = np.array([3.0, -2.0])

    updated = newton_step(
        initial,
        minimum_gradient(initial),
        minimum_hessian()
    )

    assert np.allclose(updated, [0.0, 0.0])

    assert np.isclose(
        minimum_function(updated),
        0.0
    )

    # Invalid Hessian dimensions.
    try:
        numerical_hessian(
            mixed_quadratic,
            np.array([1.0, 2.0]),
            h=0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Zero step size should raise ValueError."
        )

    print("\n" + "=" * 70)
    print("ALL HESSIAN AND SECOND-ORDER DERIVATIVE CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
