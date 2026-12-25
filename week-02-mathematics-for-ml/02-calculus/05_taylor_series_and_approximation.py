
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 05

Topics:
1. Taylor Series
2. Maclaurin Series
3. Taylor Polynomial Approximation
4. Approximation Errors
5. First-order Approximation
6. Second-order Approximation
7. Multivariable Taylor Expansion
8. Gradient and Hessian Applications

Implementation: Python + NumPy
"""

import math

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_scalar(value: float, name: str) -> float:
    """Validate a finite numeric scalar."""

    if isinstance(value, bool) or not np.isscalar(value):
        raise TypeError(f"{name} must be a numeric scalar.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


def validate_point(point: np.ndarray) -> np.ndarray:
    """Validate a finite one-dimensional vector."""

    point = np.asarray(point, dtype=float)

    if point.ndim != 1:
        raise ValueError("Point must be one-dimensional.")

    if point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError("Point must be non-empty and finite.")

    return point


# ============================================================
# 2. MACLAURIN APPROXIMATION OF EXPONENTIAL FUNCTION
# ============================================================

def maclaurin_exp_approximation(
    x: float,
    order: int
) -> float:
    """
    Approximate e^x using Maclaurin polynomial.

    e^x = 1 + x + x^2/2! + ... + x^n/n!
    """

    x = validate_scalar(x, "x")

    if (
        isinstance(order, bool)
        or not isinstance(order, int)
    ):
        raise TypeError("order must be an integer.")

    if order < 0:
        raise ValueError("order must be non-negative.")

    approximation = 0.0

    for power in range(order + 1):

        term = (
            x**power
            / math.factorial(power)
        )

        approximation += term

    return float(approximation)


# ============================================================
# 3. GENERAL TAYLOR APPROXIMATION OF EXPONENTIAL FUNCTION
# ============================================================

def taylor_exp_approximation(
    x: float,
    center: float,
    order: int
) -> float:
    """
    Approximate e^x around a chosen center.

    Since all derivatives of e^x are e^x:

    P_n(x) = e^a * sum((x-a)^k / k!)
    """

    x = validate_scalar(x, "x")
    center = validate_scalar(center, "center")

    if (
        isinstance(order, bool)
        or not isinstance(order, int)
    ):
        raise TypeError("order must be an integer.")

    if order < 0:
        raise ValueError("order must be non-negative.")

    displacement = x - center

    approximation = 0.0

    for power in range(order + 1):

        term = (
            displacement**power
            / math.factorial(power)
        )

        approximation += term

    return float(np.exp(center) * approximation)


# ============================================================
# 4. APPROXIMATION ERROR
# ============================================================

def absolute_error(
    actual: float,
    approximation: float
) -> float:

    actual = validate_scalar(actual, "actual")
    approximation = validate_scalar(
        approximation,
        "approximation"
    )

    return abs(actual - approximation)


# ============================================================
# 5. MULTIVARIABLE QUADRATIC FUNCTION
# ============================================================

def quadratic_function(point: np.ndarray) -> float:
    """
    f(x, y) = x^2 + 3xy + 2y^2
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected two variables.")

    x, y = point

    return float(
        x**2 + 3*x*y + 2*y**2
    )


# ============================================================
# 6. ANALYTICAL GRADIENT
# ============================================================

def quadratic_gradient(
    point: np.ndarray
) -> np.ndarray:

    x, y = validate_point(point)

    return np.array([
        2*x + 3*y,
        3*x + 4*y
    ])


# ============================================================
# 7. ANALYTICAL HESSIAN
# ============================================================

def quadratic_hessian() -> np.ndarray:

    return np.array([
        [2, 3],
        [3, 4]
    ], dtype=float)


# ============================================================
# 8. FIRST-ORDER APPROXIMATION
# ============================================================

def first_order_approximation(
    function,
    gradient_function,
    center: np.ndarray,
    displacement: np.ndarray
) -> float:
    """
    P1 = f(a) + gradient(a).T @ displacement
    """

    center = validate_point(center)
    displacement = validate_point(displacement)

    if center.shape != displacement.shape:
        raise ValueError(
            "Center and displacement shapes must match."
        )

    function_value = function(center)

    gradient = gradient_function(center)

    if gradient.shape != center.shape:
        raise ValueError("Gradient shape does not match point.")

    return float(
        function_value + gradient @ displacement
    )


# ============================================================
# 9. SECOND-ORDER APPROXIMATION
# ============================================================

def second_order_approximation(
    function,
    gradient_function,
    hessian_function,
    center: np.ndarray,
    displacement: np.ndarray
) -> float:
    """
    P2 = f(a)
         + gradient(a).T @ displacement
         + 0.5 * displacement.T @ H @ displacement
    """

    center = validate_point(center)
    displacement = validate_point(displacement)

    if center.shape != displacement.shape:
        raise ValueError(
            "Center and displacement shapes must match."
        )

    function_value = function(center)

    gradient = gradient_function(center)

    hessian = np.asarray(
        hessian_function(),
        dtype=float
    )

    dimension = center.size

    if gradient.shape != center.shape:
        raise ValueError("Invalid gradient dimensions.")

    if hessian.shape != (dimension, dimension):
        raise ValueError("Invalid Hessian dimensions.")

    if not np.allclose(
        hessian,
        hessian.T,
        atol=1e-10
    ):
        raise ValueError("Hessian must be symmetric.")

    first_order_term = gradient @ displacement

    second_order_term = (
        0.5
        * displacement
        @ hessian
        @ displacement
    )

    return float(
        function_value
        + first_order_term
        + second_order_term
    )


# ============================================================
# 10. DEMONSTRATE MACLAURIN SERIES
# ============================================================

def demonstrate_maclaurin() -> None:

    print("\n[1] MACLAURIN SERIES")

    x = 0.2

    actual = np.exp(x)

    print("Function: e^x")
    print("Evaluation point:", x)
    print("Actual value:", actual)

    print("\nOrder | Approximation | Absolute Error")

    for order in range(5):

        approximation = maclaurin_exp_approximation(
            x,
            order
        )

        error = absolute_error(
            actual,
            approximation
        )

        print(
            f"{order:5d} | "
            f"{approximation:.10f} | "
            f"{error:.10f}"
        )


# ============================================================
# 11. DEMONSTRATE GENERAL TAYLOR EXPANSION
# ============================================================

def demonstrate_taylor_around_center() -> None:

    print("\n[2] TAYLOR EXPANSION AROUND A POINT")

    center = 1.0
    x = 1.2

    actual = np.exp(x)

    print("Function: e^x")
    print("Expansion center:", center)
    print("Evaluation point:", x)
    print("Actual value:", actual)

    print("\nOrder | Approximation | Absolute Error")

    for order in range(5):

        approximation = taylor_exp_approximation(
            x,
            center,
            order
        )

        error = absolute_error(
            actual,
            approximation
        )

        print(
            f"{order:5d} | "
            f"{approximation:.10f} | "
            f"{error:.10f}"
        )


# ============================================================
# 12. DEMONSTRATE MULTIVARIABLE APPROXIMATION
# ============================================================

def demonstrate_multivariable_taylor() -> None:

    print("\n[3] MULTIVARIABLE TAYLOR APPROXIMATION")

    center = np.array([1.0, 2.0])

    displacement = np.array([0.1, -0.2])

    actual_point = center + displacement

    actual_value = quadratic_function(actual_point)

    center_value = quadratic_function(center)

    gradient = quadratic_gradient(center)

    hessian = quadratic_hessian()

    first_order = first_order_approximation(
        quadratic_function,
        quadratic_gradient,
        center,
        displacement
    )

    second_order = second_order_approximation(
        quadratic_function,
        quadratic_gradient,
        quadratic_hessian,
        center,
        displacement
    )

    print("Function: x^2 + 3xy + 2y^2")

    print("\nExpansion center:", center)
    print("Displacement:", displacement)
    print("Actual evaluation point:", actual_point)

    print("\nFunction value at center:", center_value)

    print("\nGradient:")
    print(gradient)

    print("\nHessian:")
    print(hessian)

    print("\nActual function value:", actual_value)

    print("\nFirst-order approximation:", first_order)

    print("Second-order approximation:", second_order)

    print("\nFirst-order absolute error:")
    print(abs(actual_value - first_order))

    print("\nSecond-order absolute error:")
    print(abs(actual_value - second_order))


# ============================================================
# 13. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 05")
    print("TAYLOR SERIES AND SECOND-ORDER APPROXIMATION")
    print("=" * 70)

    demonstrate_maclaurin()

    demonstrate_taylor_around_center()

    demonstrate_multivariable_taylor()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Maclaurin expansion at x = 0.
    assert np.isclose(
        maclaurin_exp_approximation(0, 4),
        1.0
    )

    # Zeroth-order approximation.
    assert np.isclose(
        maclaurin_exp_approximation(0.2, 0),
        1.0
    )

    # Higher order should improve this positive x example.
    actual = np.exp(0.2)

    errors = [
        absolute_error(
            actual,
            maclaurin_exp_approximation(0.2, order)
        )
        for order in range(5)
    ]

    assert all(
        errors[index + 1] < errors[index]
        for index in range(len(errors) - 1)
    )

    # General Taylor expansion at its center is exact.
    assert np.isclose(
        taylor_exp_approximation(1, 1, 4),
        np.exp(1)
    )

    # Multivariable quadratic approximation.
    center = np.array([1.0, 2.0])

    displacement = np.array([0.1, -0.2])

    actual_point = center + displacement

    actual_value = quadratic_function(actual_point)

    first_order = first_order_approximation(
        quadratic_function,
        quadratic_gradient,
        center,
        displacement
    )

    second_order = second_order_approximation(
        quadratic_function,
        quadratic_gradient,
        quadratic_hessian,
        center,
        displacement
    )

    assert np.isclose(first_order, 13.6)

    assert np.isclose(second_order, 13.63)

    # A quadratic function has an exact second-order
    # Taylor representation.
    assert np.isclose(
        second_order,
        actual_value
    )

    assert abs(
        actual_value - second_order
    ) < abs(
        actual_value - first_order
    )

    # Input validation.
    try:
        maclaurin_exp_approximation(0.2, -1)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Negative order should raise ValueError."
        )

    print("\n" + "=" * 70)
    print("ALL TAYLOR SERIES AND APPROXIMATION CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
