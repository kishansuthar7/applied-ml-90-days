
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 02

Topics:
1. Multivariable functions
2. Partial derivatives
3. Numerical partial derivatives
4. Gradient vectors
5. Gradient magnitude
6. Analytical vs numerical verification
7. Gradient descent direction demonstration
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_point(point: np.ndarray) -> np.ndarray:
    """Validate a finite one-dimensional input point."""

    point = np.asarray(point, dtype=float)

    if point.ndim != 1:
        raise ValueError("Point must be a one-dimensional array.")

    if point.size == 0:
        raise ValueError("Point must contain at least one variable.")

    if not np.all(np.isfinite(point)):
        raise ValueError("Point must contain finite values.")

    return point


def validate_step_size(h: float) -> float:
    """Validate a positive finite numerical step size."""

    if isinstance(h, bool) or not np.isscalar(h):
        raise TypeError("h must be a numeric scalar.")

    h = float(h)

    if not np.isfinite(h) or h <= 0:
        raise ValueError("h must be positive and finite.")

    return h


# ============================================================
# 2. MULTIVARIABLE FUNCTIONS
# ============================================================

def quadratic_function(point: np.ndarray) -> float:
    """
    f(x, y) = x^2 + 3xy + 2y^2
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("This function requires exactly 2 variables.")

    x, y = point

    return float(x**2 + 3*x*y + 2*y**2)


def loss_function(weights: np.ndarray) -> float:
    """
    L(w1, w2) = (w1 - 3)^2 + 2(w2 + 1)^2
    """

    weights = validate_point(weights)

    if weights.size != 2:
        raise ValueError("Loss function requires 2 parameters.")

    w1, w2 = weights

    return float((w1 - 3)**2 + 2*(w2 + 1)**2)


# ============================================================
# 3. ANALYTICAL PARTIAL DERIVATIVES
# ============================================================

def partial_x(point: np.ndarray) -> float:
    """
    For f(x, y) = x^2 + 3xy + 2y^2:

    df/dx = 2x + 3y
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected exactly two variables.")

    x, y = point

    return float(2*x + 3*y)


def partial_y(point: np.ndarray) -> float:
    """
    For f(x, y) = x^2 + 3xy + 2y^2:

    df/dy = 3x + 4y
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected exactly two variables.")

    x, y = point

    return float(3*x + 4*y)


# ============================================================
# 4. NUMERICAL PARTIAL DERIVATIVE
# ============================================================

def numerical_partial_derivative(
    function,
    point: np.ndarray,
    variable_index: int,
    h: float = 1e-5
) -> float:
    """
    Calculate a partial derivative using central difference.

    Only the selected variable changes.
    All other variables remain constant.
    """

    point = validate_point(point)
    h = validate_step_size(h)

    if (
        isinstance(variable_index, bool)
        or not isinstance(variable_index, (int, np.integer))
    ):
        raise TypeError("variable_index must be an integer.")

    if not 0 <= variable_index < point.size:
        raise IndexError("variable_index is out of range.")

    point_plus = point.copy()
    point_minus = point.copy()

    point_plus[variable_index] += h
    point_minus[variable_index] -= h

    result = (
        function(point_plus) - function(point_minus)
    ) / (2*h)

    return float(result)


# ============================================================
# 5. NUMERICAL GRADIENT
# ============================================================

def numerical_gradient(
    function,
    point: np.ndarray,
    h: float = 1e-5
) -> np.ndarray:
    """Calculate the gradient numerically."""

    point = validate_point(point)

    gradient = np.zeros_like(point)

    for index in range(point.size):

        gradient[index] = numerical_partial_derivative(
            function,
            point,
            variable_index=index,
            h=h
        )

    return gradient


# ============================================================
# 6. ANALYTICAL GRADIENT
# ============================================================

def analytical_gradient(point: np.ndarray) -> np.ndarray:
    """Return the analytical gradient of quadratic_function."""

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected exactly two variables.")

    return np.array([
        partial_x(point),
        partial_y(point)
    ])


# ============================================================
# 7. GRADIENT MAGNITUDE
# ============================================================

def gradient_magnitude(gradient: np.ndarray) -> float:
    """Calculate the L2 norm of a gradient vector."""

    gradient = validate_point(gradient)

    return float(np.linalg.norm(gradient))


# ============================================================
# 8. DEMONSTRATE PARTIAL DERIVATIVES
# ============================================================

def demonstrate_partial_derivatives() -> None:

    print("\n[1] PARTIAL DERIVATIVES")

    point = np.array([1.0, 2.0])

    _x, _y = point

    print("Function: f(x, y) = x^2 + 3xy + 2y^2")
    print("Evaluation point:", point)

    print("\nAnalytical derivatives:")

    print("df/dx = 2x + 3y =", partial_x(point))
    print("df/dy = 3x + 4y =", partial_y(point))

    print("\nFunction value:", quadratic_function(point))


# ============================================================
# 9. DEMONSTRATE NUMERICAL PARTIAL DERIVATIVES
# ============================================================

def demonstrate_numerical_derivatives() -> None:

    print("\n[2] NUMERICAL PARTIAL DERIVATIVES")

    point = np.array([1.0, 2.0])

    analytical_x = partial_x(point)
    analytical_y = partial_y(point)

    numerical_x = numerical_partial_derivative(
        quadratic_function,
        point,
        variable_index=0
    )

    numerical_y = numerical_partial_derivative(
        quadratic_function,
        point,
        variable_index=1
    )

    print("Analytical df/dx:", analytical_x)
    print("Numerical df/dx:", numerical_x)

    print("\nAnalytical df/dy:", analytical_y)
    print("Numerical df/dy:", numerical_y)

    print("\nAbsolute errors:")

    print(
        "X derivative error:",
        abs(analytical_x - numerical_x)
    )

    print(
        "Y derivative error:",
        abs(analytical_y - numerical_y)
    )


# ============================================================
# 10. DEMONSTRATE GRADIENT
# ============================================================

def demonstrate_gradient() -> None:

    print("\n[3] GRADIENT VECTOR")

    point = np.array([1.0, 2.0])

    gradient = analytical_gradient(point)

    magnitude = gradient_magnitude(gradient)

    print("Evaluation point:", point)

    print("Gradient vector:", gradient)

    print("Gradient magnitude:", magnitude)


# ============================================================
# 11. ANALYTICAL VS NUMERICAL GRADIENT
# ============================================================

def demonstrate_gradient_verification() -> None:

    print("\n[4] GRADIENT VERIFICATION")

    point = np.array([1.0, 2.0])

    analytical = analytical_gradient(point)

    numerical = numerical_gradient(
        quadratic_function,
        point
    )

    print("Analytical gradient:", analytical)
    print("Numerical gradient:", numerical)

    print(
        "All components match:",
        np.allclose(
            analytical,
            numerical,
            atol=1e-8
        )
    )


# ============================================================
# 12. GRADIENT DESCENT DIRECTION
# ============================================================

def demonstrate_gradient_descent_direction() -> None:

    print("\n[5] GRADIENT DESCENT DIRECTION")

    weights = np.array([1.0, 2.0])

    learning_rate = 0.1

    # Analytical gradient of:
    # L(w1, w2) = (w1 - 3)^2 + 2(w2 + 1)^2

    gradient = np.array([
        2 * (weights[0] - 3),
        4 * (weights[1] + 1)
    ])

    old_loss = loss_function(weights)

    # Move in the negative gradient direction.
    new_weights = (
        weights - learning_rate * gradient
    )

    new_loss = loss_function(new_weights)

    print("Initial weights:", weights)
    print("Initial loss:", old_loss)

    print("Gradient:", gradient)

    print("Updated weights:", new_weights)
    print("Updated loss:", new_loss)

    print("\nLoss decreased:", new_loss < old_loss)


# ============================================================
# 13. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 02")
    print("PARTIAL DERIVATIVES AND GRADIENTS")
    print("=" * 70)

    demonstrate_partial_derivatives()

    demonstrate_numerical_derivatives()

    demonstrate_gradient()

    demonstrate_gradient_verification()

    demonstrate_gradient_descent_direction()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    point = np.array([1.0, 2.0])

    # Analytical partial derivatives.
    assert np.isclose(partial_x(point), 8.0)
    assert np.isclose(partial_y(point), 11.0)

    # Numerical partial derivatives.
    assert np.isclose(
        numerical_partial_derivative(
            quadratic_function,
            point,
            0
        ),
        8.0,
        atol=1e-8
    )

    assert np.isclose(
        numerical_partial_derivative(
            quadratic_function,
            point,
            1
        ),
        11.0,
        atol=1e-8
    )

    # Analytical and numerical gradients.
    assert np.allclose(
        analytical_gradient(point),
        numerical_gradient(
            quadratic_function,
            point
        ),
        atol=1e-8
    )

    # Gradient magnitude.
    expected_magnitude = np.sqrt(185)

    assert np.isclose(
        gradient_magnitude(
            analytical_gradient(point)
        ),
        expected_magnitude
    )

    # Gradient descent reduces this particular loss.
    weights = np.array([1.0, 2.0])

    gradient = np.array([
        2 * (weights[0] - 3),
        4 * (weights[1] + 1)
    ])

    updated_weights = weights - 0.1 * gradient

    assert (
        loss_function(updated_weights)
        < loss_function(weights)
    )

    # Invalid variable index.
    try:
        numerical_partial_derivative(
            quadratic_function,
            point,
            variable_index=5
        )
    except IndexError:
        pass
    else:
        raise AssertionError(
            "Out-of-range variable index should raise IndexError."
        )

    print("\n" + "=" * 70)
    print("ALL PARTIAL DERIVATIVE AND GRADIENT CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
