"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 01

Topics:
1. Mathematical functions
2. Limits and difference quotients
3. Average rate of change
4. Derivative from first principles
5. Forward, backward and central differences
6. Tangent line
7. Analytical vs numerical derivatives
"""

import numpy as np

# ============================================================
# 1. MATHEMATICAL FUNCTIONS
# ============================================================

def square_function(x: float) -> float:
    """Return f(x) = x^2."""
    return x ** 2


def cubic_function(x: float) -> float:
    """Return f(x) = x^3."""
    return x ** 3


def polynomial_function(x: float) -> float:
    """Return f(x) = x^3 - 2x^2 + 3x - 1."""
    return x ** 3 - 2 * x ** 2 + 3 * x - 1


def polynomial_derivative(x: float) -> float:
    """
    Analytical derivative of:
    f(x) = x^3 - 2x^2 + 3x - 1

    f'(x) = 3x^2 - 4x + 3
    """
    return 3 * x ** 2 - 4 * x + 3


# ============================================================
# 2. INPUT VALIDATION
# ============================================================

def validate_scalar(value: float, name: str) -> float:
    """Validate that an input is a finite scalar."""

    if isinstance(value, bool) or not np.isscalar(value):
        raise TypeError(f"{name} must be a numeric scalar.")

    value = float(value)

    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value

def validate_step_size(h: float) -> float:
    """Validate numerical differentiation step size."""

    h = validate_scalar(h, "h")

    if h <= 0:
        raise ValueError("Step size h must be positive.")

    return h


# ============================================================
# 3. AVERAGE RATE OF CHANGE
# ============================================================

def average_rate_of_change(
    function,
    a: float,
    b: float
) -> float:

    a = validate_scalar(a, "a")
    b = validate_scalar(b, "b")

    if a == b:
        raise ValueError("a and b must be different.")

    return (function(b) - function(a)) / (b - a)


# ============================================================
# 4. DIFFERENCE QUOTIENT
# ============================================================

def difference_quotient(
    function,
    x: float,
    h: float
) -> float:

    x = validate_scalar(x, "x")
    h = validate_step_size(h)

    return (function(x + h) - function(x)) / h


# ============================================================
# 5. NUMERICAL DIFFERENTIATION
# ============================================================

def forward_difference(
    function,
    x: float,
    h: float = 1e-5
) -> float:

    x = validate_scalar(x, "x")
    h = validate_step_size(h)

    return (function(x + h) - function(x)) / h


def backward_difference(
    function,
    x: float,
    h: float = 1e-5
) -> float:

    x = validate_scalar(x, "x")
    h = validate_step_size(h)

    return (function(x) - function(x - h)) / h


def central_difference(
    function,
    x: float,
    h: float = 1e-5
) -> float:

    x = validate_scalar(x, "x")
    h = validate_step_size(h)

    return (
        function(x + h) - function(x - h)
    ) / (2 * h)


# ============================================================
# 6. TANGENT LINE
# ============================================================

def tangent_line_value(
    function,
    derivative,
    x0: float,
    x: float
) -> float:
    """
    Calculate tangent line value at x.

    y = f(x0) + f'(x0)(x - x0)
    """

    x0 = validate_scalar(x0, "x0")
    x = validate_scalar(x, "x")

    slope = derivative(x0)

    return function(x0) + slope * (x - x0)


# ============================================================
# 7. DEMONSTRATE FUNCTIONS
# ============================================================

def demonstrate_functions() -> None:

    print("\n[1] MATHEMATICAL FUNCTIONS")

    inputs = [1, 2, 3, 4, 5]

    for x in inputs:

        print(
            f"x = {x}, "
            f"f(x) = x^2 = {square_function(x)}"
        )


# ============================================================
# 8. DEMONSTRATE LIMITS
# ============================================================

def demonstrate_limits() -> None:

    print("\n[2] LIMIT THROUGH DIFFERENCE QUOTIENT")

    x = 3.0
    exact_derivative = 2 * x

    step_sizes = [
        1.0,
        0.5,
        0.1,
        0.01,
        0.001,
        0.0001
    ]

    print("Function: f(x) = x^2")
    print("Evaluation point:", x)

    print("\nStep size h | Difference quotient")

    for h in step_sizes:

        approximation = difference_quotient(
            square_function,
            x,
            h
        )

        print(
            f"{h:12.6f} | {approximation:.10f}"
        )

    print("\nExpected limiting value:", exact_derivative)


# ============================================================
# 9. AVERAGE RATE OF CHANGE
# ============================================================

def demonstrate_average_rate() -> None:

    print("\n[3] AVERAGE RATE OF CHANGE")

    a = 2.0
    b = 4.0

    result = average_rate_of_change(
        square_function,
        a,
        b
    )

    print("Function: f(x) = x^2")
    print("Starting point:", a)
    print("Ending point:", b)
    print("Average rate of change:", result)


# ============================================================
# 10. NUMERICAL VS ANALYTICAL DERIVATIVE
# ============================================================

def demonstrate_derivatives() -> None:

    print("\n[4] NUMERICAL DIFFERENTIATION")

    x = 2.0
    h = 1e-5

    exact = polynomial_derivative(x)

    forward = forward_difference(
        polynomial_function,
        x,
        h
    )

    backward = backward_difference(
        polynomial_function,
        x,
        h
    )

    central = central_difference(
        polynomial_function,
        x,
        h
    )

    print("Function: x^3 - 2x^2 + 3x - 1")
    print("Analytical derivative: 3x^2 - 4x + 3")
    print("Evaluation point:", x)

    print("\nAnalytical derivative:", exact)
    print("Forward difference:", forward)
    print("Backward difference:", backward)
    print("Central difference:", central)

    print("\nAbsolute Errors:")

    print("Forward error:", abs(forward - exact))
    print("Backward error:", abs(backward - exact))
    print("Central error:", abs(central - exact))


# ============================================================
# 11. TANGENT LINE
# ============================================================

def demonstrate_tangent_line() -> None:

    print("\n[5] TANGENT LINE")

    x0 = 3.0
    x = 4.0

    result = tangent_line_value(
        square_function,
        lambda value: 2 * value,
        x0,
        x
    )

    print("Function: f(x) = x^2")
    print("Point of tangency:", x0)
    print("Slope at point:", 2 * x0)

    print("Tangent line: y = 6x - 9")
    print(f"Tangent line value at x={x}: {result}")


# ============================================================
# 12. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 01")
    print("FUNCTIONS, LIMITS AND DERIVATIVES")
    print("=" * 70)

    demonstrate_functions()

    demonstrate_limits()

    demonstrate_average_rate()

    demonstrate_derivatives()

    demonstrate_tangent_line()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Function checks.
    assert square_function(3) == 9
    assert cubic_function(2) == 8

    # Average rate of change.
    assert np.isclose(
        average_rate_of_change(
            square_function,
            2,
            4
        ),
        6
    )

    # Analytical derivative.
    assert np.isclose(
        polynomial_derivative(2),
        7
    )

    # Numerical differentiation.
    assert np.isclose(
        central_difference(
            polynomial_function,
            2,
            1e-4
        ),
        7,
        atol=1e-6
    )

    # Numerical derivative of x^2 at x=3.
    assert np.isclose(
        central_difference(
            square_function,
            3,
            1e-4
        ),
        6,
        atol=1e-7
    )

    # Tangent line.
    assert np.isclose(
        tangent_line_value(
            square_function,
            lambda value: 2 * value,
            3,
            4
        ),
        15
    )

    # Input validation.
    try:
        central_difference(
            square_function,
            3,
            0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Zero step size should raise ValueError."
        )

    print("\n" + "=" * 70)
    print("ALL FUNCTIONS AND DERIVATIVE CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()