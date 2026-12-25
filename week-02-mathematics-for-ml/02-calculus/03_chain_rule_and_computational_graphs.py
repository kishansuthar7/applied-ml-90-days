
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 03

Topics:
1. Chain Rule
2. Nested Chain Rule
3. Multivariable Chain Rule
4. Computational Graphs
5. Forward Pass
6. Backward Pass
7. Backpropagation fundamentals
8. Numerical Gradient Verification

Implementation: NumPy
"""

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
    """Validate a finite one-dimensional point."""

    point = np.asarray(point, dtype=float)

    if point.ndim != 1:
        raise ValueError("Point must be one-dimensional.")

    if point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError("Point must be non-empty and finite.")

    return point


# ============================================================
# 2. SIMPLE CHAIN RULE
# ============================================================

def simple_chain_function(x: float) -> float:
    """
    y = (3x + 2)^2

    Inner function: u = 3x + 2
    Outer function: y = u^2
    """

    x = validate_scalar(x, "x")

    u = 3 * x + 2

    return u ** 2


def simple_chain_derivative(x: float) -> float:
    """
    dy/dx = dy/du * du/dx

    dy/du = 2u
    du/dx = 3

    dy/dx = 6(3x + 2)
    """

    x = validate_scalar(x, "x")

    u = 3 * x + 2

    derivative_outer = 2 * u
    derivative_inner = 3

    return derivative_outer * derivative_inner


# ============================================================
# 3. NESTED CHAIN RULE
# ============================================================

def nested_function(x: float) -> float:
    """
    y = (2x^2 + 1)^3
    """

    x = validate_scalar(x, "x")

    u = 2 * x**2 + 1

    return u**3


def nested_derivative(x: float) -> float:
    """
    dy/du = 3u^2
    du/dx = 4x

    dy/dx = 12x(2x^2 + 1)^2
    """

    x = validate_scalar(x, "x")

    u = 2 * x**2 + 1

    derivative_outer = 3 * u**2
    derivative_inner = 4 * x

    return derivative_outer * derivative_inner


# ============================================================
# 4. NUMERICAL DERIVATIVE
# ============================================================

def numerical_derivative(
    function,
    x: float,
    h: float = 1e-5
) -> float:
    """Calculate a numerical derivative using central difference."""

    x = validate_scalar(x, "x")
    h = validate_scalar(h, "h")

    if h <= 0:
        raise ValueError("h must be positive.")

    return (
        function(x + h) - function(x - h)
    ) / (2 * h)


# ============================================================
# 5. MULTIVARIABLE COMPUTATIONAL GRAPH
# ============================================================

def multivariable_function(point: np.ndarray) -> float:
    """
    Computational graph:

    u = x * y
    v = x + y
    z = u^2 + 3v
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected exactly two variables.")

    x, y = point

    u = x * y
    v = x + y

    z = u**2 + 3 * v

    return float(z)


def multivariable_chain_gradient(
    point: np.ndarray
) -> np.ndarray:
    """
    Analytical gradient using the multivariable chain rule.

    z = u^2 + 3v
    u = xy
    v = x + y

    dz/dx = 2u*y + 3
    dz/dy = 2u*x + 3
    """

    point = validate_point(point)

    if point.size != 2:
        raise ValueError("Expected exactly two variables.")

    x, y = point

    # Forward pass.
    u = x * y
    v = x + y

    u**2 + 3 * v

    # Local derivatives.
    dz_du = 2 * u
    dz_dv = 3

    du_dx = y
    du_dy = x

    dv_dx = 1
    dv_dy = 1

    # Backward pass.
    dz_dx = (
        dz_du * du_dx
        + dz_dv * dv_dx
    )

    dz_dy = (
        dz_du * du_dy
        + dz_dv * dv_dy
    )

    return np.array([dz_dx, dz_dy])


# ============================================================
# 6. NUMERICAL MULTIVARIABLE GRADIENT
# ============================================================

def numerical_gradient(
    function,
    point: np.ndarray,
    h: float = 1e-5
) -> np.ndarray:
    """Calculate a numerical gradient using central differences."""

    point = validate_point(point)
    h = validate_scalar(h, "h")

    if h <= 0:
        raise ValueError("h must be positive.")

    gradient = np.zeros_like(point)

    for index in range(point.size):

        point_plus = point.copy()
        point_minus = point.copy()

        point_plus[index] += h
        point_minus[index] -= h

        gradient[index] = (
            function(point_plus) - function(point_minus)
        ) / (2 * h)

    return gradient


# ============================================================
# 7. SCALAR COMPUTATIONAL GRAPH
# ============================================================

def scalar_computational_graph(
    x: float
) -> dict[str, float]:
    """
    Forward and backward pass for:

    u = 3x + 2
    y = u^2

    Returns intermediate values and gradients.
    """

    x = validate_scalar(x, "x")

    # ---------------- FORWARD PASS ----------------

    u = 3 * x + 2
    y = u**2

    # ---------------- BACKWARD PASS ----------------

    # Initial output gradient.
    dy_dy = 1.0

    # Local derivative of y = u^2.
    dy_du = 2 * u

    # Local derivative of u = 3x + 2.
    du_dx = 3.0

    # Chain rule.
    dy_dx = dy_dy * dy_du * du_dx

    return {
        "x": x,
        "u": u,
        "y": y,
        "dy_dy": dy_dy,
        "dy_du": dy_du,
        "du_dx": du_dx,
        "dy_dx": dy_dx
    }


# ============================================================
# 8. DEMONSTRATE SIMPLE CHAIN RULE
# ============================================================

def demonstrate_simple_chain_rule() -> None:

    print("\n[1] SIMPLE CHAIN RULE")

    x = 2.0

    result = simple_chain_function(x)

    derivative = simple_chain_derivative(x)

    print("Function: y = (3x + 2)^2")
    print("Input:", x)
    print("Function value:", result)
    print("Analytical derivative:", derivative)

    numerical = numerical_derivative(
        simple_chain_function,
        x
    )

    print("Numerical derivative:", numerical)


# ============================================================
# 9. DEMONSTRATE NESTED CHAIN RULE
# ============================================================

def demonstrate_nested_chain_rule() -> None:

    print("\n[2] NESTED CHAIN RULE")

    x = 1.0

    result = nested_function(x)

    derivative = nested_derivative(x)

    print("Function: y = (2x^2 + 1)^3")
    print("Input:", x)
    print("Function value:", result)
    print("Analytical derivative:", derivative)

    numerical = numerical_derivative(
        nested_function,
        x
    )

    print("Numerical derivative:", numerical)


# ============================================================
# 10. DEMONSTRATE MULTIVARIABLE CHAIN RULE
# ============================================================

def demonstrate_multivariable_chain_rule() -> None:

    print("\n[3] MULTIVARIABLE CHAIN RULE")

    point = np.array([2.0, 1.0])

    function_value = multivariable_function(point)

    analytical = multivariable_chain_gradient(point)

    numerical = numerical_gradient(
        multivariable_function,
        point
    )

    print("u = xy")
    print("v = x + y")
    print("z = u^2 + 3v")

    print("\nInput point:", point)

    print("Function value:", function_value)

    print("Analytical gradient:", analytical)

    print("Numerical gradient:", numerical)

    print(
        "Gradients match:",
        np.allclose(analytical, numerical, atol=1e-8)
    )


# ============================================================
# 11. DEMONSTRATE COMPUTATIONAL GRAPH
# ============================================================

def demonstrate_computational_graph() -> None:

    print("\n[4] COMPUTATIONAL GRAPH")

    result = scalar_computational_graph(2.0)

    print("\nFORWARD PASS")

    print("Input x:", result["x"])
    print("Inner value u:", result["u"])
    print("Output y:", result["y"])

    print("\nBACKWARD PASS")

    print("dy/dy:", result["dy_dy"])
    print("dy/du:", result["dy_du"])
    print("du/dx:", result["du_dx"])

    print("Final dy/dx:", result["dy_dx"])


# ============================================================
# 12. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 03")
    print("CHAIN RULE AND COMPUTATIONAL GRAPHS")
    print("=" * 70)

    demonstrate_simple_chain_rule()

    demonstrate_nested_chain_rule()

    demonstrate_multivariable_chain_rule()

    demonstrate_computational_graph()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Simple Chain Rule.
    assert np.isclose(
        simple_chain_function(2),
        64
    )

    assert np.isclose(
        simple_chain_derivative(2),
        48
    )

    assert np.isclose(
        numerical_derivative(
            simple_chain_function,
            2
        ),
        48,
        atol=1e-7
    )

    # Nested Chain Rule.
    assert np.isclose(
        nested_function(1),
        27
    )

    assert np.isclose(
        nested_derivative(1),
        108
    )

    assert np.isclose(
        numerical_derivative(
            nested_function,
            1
        ),
        108,
        atol=1e-6
    )

    # Multivariable Chain Rule.
    point = np.array([2.0, 1.0])

    assert np.isclose(
        multivariable_function(point),
        13
    )

    assert np.allclose(
        multivariable_chain_gradient(point),
        [7, 11]
    )

    assert np.allclose(
        multivariable_chain_gradient(point),
        numerical_gradient(multivariable_function, point),
        atol=1e-8
    )

    # Computational Graph.
    graph = scalar_computational_graph(2)

    assert np.isclose(graph["u"], 8)
    assert np.isclose(graph["y"], 64)
    assert np.isclose(graph["dy_du"], 16)
    assert np.isclose(graph["dy_dx"], 48)

    # Invalid input validation.
    try:
        numerical_derivative(
            simple_chain_function,
            2,
            h=0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Zero step size should raise ValueError."
        )

    print("\n" + "=" * 70)
    print("ALL CHAIN RULE AND COMPUTATIONAL GRAPH CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
