
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 08

Topics:
1. Convex and non-convex functions
2. Local and global minima
3. Stationary points
4. Saddle points
5. Hessian eigenvalue classification
6. Convexity inequality
7. Gradient descent on different landscapes

Implementation: NumPy
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_point(point: np.ndarray) -> np.ndarray:
    """Validate a finite one-dimensional point."""

    point = np.asarray(point, dtype=float)

    if point.ndim != 1 or point.size == 0:
        raise ValueError("Point must be a non-empty 1D array.")

    if not np.all(np.isfinite(point)):
        raise ValueError("Point must contain finite values.")

    return point


# ============================================================
# 2. CONVEX OBJECTIVE FUNCTION
# ============================================================

def convex_function(point: np.ndarray) -> float:
    """
    f(x, y) = (x - 2)^2 + 3(y + 1)^2

    Unique global minimum at [2, -1].
    """

    x, y = validate_point(point)

    return float(
        (x - 2)**2
        + 3 * (y + 1)**2
    )


def convex_gradient(point: np.ndarray) -> np.ndarray:
    """
    Gradient:
    [2(x - 2), 6(y + 1)]
    """

    x, y = validate_point(point)

    return np.array([
        2 * (x - 2),
        6 * (y + 1)
    ])


def convex_hessian() -> np.ndarray:

    return np.array([
        [2, 0],
        [0, 6]
    ], dtype=float)


# ============================================================
# 3. NON-CONVEX OBJECTIVE FUNCTION
# ============================================================

def nonconvex_function(point: np.ndarray) -> float:
    """
    f(x, y) = (x^2 - 1)^2 + 0.2x + y^2

    This function has two local minima of different values.
    The left minimum is the global minimum.
    """

    x, y = validate_point(point)

    return float(
        (x**2 - 1)**2
        + 0.2 * x
        + y**2
    )


def nonconvex_gradient(point: np.ndarray) -> np.ndarray:
    """
    Gradient:
    df/dx = 4x(x^2 - 1) + 0.2
    df/dy = 2y
    """

    x, y = validate_point(point)

    return np.array([
        4*x*(x**2 - 1) + 0.2,
        2*y
    ])


def nonconvex_hessian(point: np.ndarray) -> np.ndarray:
    """
    Hessian:
    [[12x^2 - 4, 0],
     [0, 2]]
    """

    x, _y = validate_point(point)

    return np.array([
        [12*x**2 - 4, 0],
        [0, 2]
    ], dtype=float)


# ============================================================
# 4. HESSIAN EIGENVALUE CLASSIFICATION
# ============================================================

def classify_stationary_point(
    gradient: np.ndarray,
    hessian: np.ndarray,
    tolerance: float = 1e-8
) -> tuple[str, np.ndarray]:
    """
    Classify a stationary point from its Hessian.

    Assumption:
    The supplied point must be stationary.
    """

    gradient = np.asarray(gradient, dtype=float)
    hessian = np.asarray(hessian, dtype=float)

    if gradient.ndim != 1 or gradient.size == 0:
        raise ValueError("Gradient must be a non-empty 1D vector.")

    if hessian.shape != (gradient.size, gradient.size):
        raise ValueError("Invalid Hessian dimensions.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    if not np.all(np.isfinite(gradient)):
        raise ValueError("Gradient must be finite.")

    if not np.all(np.isfinite(hessian)):
        raise ValueError("Hessian must be finite.")

    if not np.allclose(hessian, hessian.T, atol=tolerance):
        raise ValueError("Hessian must be symmetric.")

    if np.linalg.norm(gradient) > tolerance:
        raise ValueError("Point is not stationary.")

    eigenvalues = np.linalg.eigvalsh(hessian)

    positive = np.any(eigenvalues > tolerance)
    negative = np.any(eigenvalues < -tolerance)

    if positive and not negative:
        classification = "Local minimum"

    elif negative and not positive:
        classification = "Local maximum"

    elif positive and negative:
        classification = "Saddle point"

    else:
        classification = "Inconclusive"

    return classification, eigenvalues


# ============================================================
# 5. SIMPLE GRADIENT DESCENT
# ============================================================

def gradient_descent(
    objective,
    gradient_function,
    initial_point: np.ndarray,
    learning_rate: float = 0.05,
    max_iterations: int = 10000,
    tolerance: float = 1e-8
) -> dict:

    point = validate_point(initial_point).copy()

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    initial_loss = float(objective(point))

    loss_history = [initial_loss]

    converged = False

    iterations = 0

    for iteration in range(max_iterations):

        gradient = np.asarray(
            gradient_function(point),
            dtype=float
        )

        if gradient.shape != point.shape:
            raise ValueError("Gradient shape mismatch.")

        gradient_norm = np.linalg.norm(gradient)

        if gradient_norm <= tolerance:
            converged = True
            break

        updated_point = (
            point - learning_rate * gradient
        )

        updated_loss = float(objective(updated_point))

        if not np.isfinite(updated_loss):
            raise FloatingPointError(
                "Optimization diverged."
            )

        point = updated_point

        loss_history.append(updated_loss)

        iterations = iteration + 1

    final_gradient_norm = float(
        np.linalg.norm(gradient_function(point))
    )

    if final_gradient_norm <= tolerance:
        converged = True

    return {
        "point": point.copy(),
        "loss": float(objective(point)),
        "iterations": iterations,
        "gradient_norm": final_gradient_norm,
        "converged": converged,
        "loss_history": np.asarray(loss_history)
    }


# ============================================================
# 6. CONVEXITY INEQUALITY CHECK
# ============================================================

def check_convexity_inequality(
    function,
    point_a: np.ndarray,
    point_b: np.ndarray,
    lam: float
) -> tuple[float, float]:

    point_a = validate_point(point_a)
    point_b = validate_point(point_b)

    if point_a.shape != point_b.shape:
        raise ValueError("Point dimensions must match.")

    if not 0 <= lam <= 1:
        raise ValueError("lam must be between 0 and 1.")

    interpolated_point = (
        lam * point_a
        + (1 - lam) * point_b
    )

    left_side = function(interpolated_point)

    right_side = (
        lam * function(point_a)
        + (1 - lam) * function(point_b)
    )

    return float(left_side), float(right_side)


# ============================================================
# 7. DEMONSTRATE CONVEX FUNCTION
# ============================================================

def demonstrate_convex_function() -> None:

    print("\n[1] CONVEX FUNCTION")

    initial_point = np.array([-3.0, 4.0])

    result = gradient_descent(
        convex_function,
        convex_gradient,
        initial_point,
        learning_rate=0.1
    )

    hessian = convex_hessian()

    eigenvalues = np.linalg.eigvalsh(hessian)

    print("Function: (x - 2)^2 + 3(y + 1)^2")

    print("Initial point:", initial_point)

    print("Optimized point:", result["point"])

    print("Final loss:", result["loss"])

    print("Hessian eigenvalues:", eigenvalues)

    print("Converged:", result["converged"])


# ============================================================
# 8. DEMONSTRATE CONVEXITY INEQUALITY
# ============================================================

def demonstrate_convexity_inequality() -> None:

    print("\n[2] CONVEXITY INEQUALITY")

    point_a = np.array([1.0, 2.0])

    point_b = np.array([-2.0, 1.0])

    lam = 0.3

    lhs, rhs = check_convexity_inequality(
        convex_function,
        point_a,
        point_b,
        lam
    )

    print("Point A:", point_a)

    print("Point B:", point_b)

    print("Lambda:", lam)

    print("f(lambda*A + (1-lambda)*B):", lhs)

    print(
        "lambda*f(A) + (1-lambda)*f(B):",
        rhs
    )

    print("Inequality satisfied:", lhs <= rhs + 1e-10)


# ============================================================
# 9. DEMONSTRATE NON-CONVEX LANDSCAPE
# ============================================================

def demonstrate_nonconvex_landscape() -> None:

    print("\n[3] NON-CONVEX OPTIMIZATION")

    initial_points = [
        np.array([-1.5, 0.5]),
        np.array([1.5, 0.5])
    ]

    results = []

    for index, initial_point in enumerate(
        initial_points,
        start=1
    ):

        result = gradient_descent(
            nonconvex_function,
            nonconvex_gradient,
            initial_point,
            learning_rate=0.05,
            max_iterations=10000,
            tolerance=1e-8
        )

        results.append(result)

        print(f"\nStarting point {index}:", initial_point)

        print("Final point:", result["point"])

        print("Final loss:", result["loss"])

        print("Gradient norm:", result["gradient_norm"])

        print("Converged:", result["converged"])

    left_result, right_result = results

    print("\nComparison:")

    print("Left minimum:", left_result["loss"])

    print("Right minimum:", right_result["loss"])

    print(
        "Left is the global minimum:",
        left_result["loss"] < right_result["loss"]
    )


# ============================================================
# 10. DEMONSTRATE STATIONARY POINTS
# ============================================================

def demonstrate_stationary_points() -> None:

    print("\n[4] STATIONARY POINT CLASSIFICATION")

    # Solve:
    # 4x(x^2 - 1) + 0.2 = 0
    #
    # Equivalent cubic:
    # 4x^3 - 4x + 0.2 = 0

    roots = np.roots([
        4.0,
        0.0,
        -4.0,
        0.2
    ])

    real_roots = sorted([
        float(root.real)
        for root in roots
        if abs(root.imag) < 1e-10
    ])

    for index, x in enumerate(real_roots, start=1):

        point = np.array([x, 0.0])

        gradient = nonconvex_gradient(point)

        hessian = nonconvex_hessian(point)

        classification, eigenvalues = (
            classify_stationary_point(
                gradient,
                hessian
            )
        )

        print(f"\nStationary point {index}:")

        print("Coordinates:", point)

        print("Function value:", nonconvex_function(point))

        print("Hessian eigenvalues:", eigenvalues)

        print("Classification:", classification)


# ============================================================
# 11. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 08")
    print("CONVEX OPTIMIZATION AND OPTIMIZATION LANDSCAPES")
    print("=" * 70)

    demonstrate_convex_function()

    demonstrate_convexity_inequality()

    demonstrate_nonconvex_landscape()

    demonstrate_stationary_points()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Convex function has a positive definite Hessian.
    assert np.all(
        np.linalg.eigvalsh(convex_hessian()) > 0
    )

    # Known convex minimum.
    convex_result = gradient_descent(
        convex_function,
        convex_gradient,
        np.array([-3.0, 4.0]),
        learning_rate=0.1
    )

    assert np.allclose(
        convex_result["point"],
        [2.0, -1.0],
        atol=1e-6
    )

    assert convex_result["loss"] < 1e-10

    # Convexity inequality.
    lhs, rhs = check_convexity_inequality(
        convex_function,
        np.array([1.0, 2.0]),
        np.array([-2.0, 1.0]),
        0.3
    )

    assert lhs <= rhs + 1e-10

    # Non-convex gradient descent reaches different minima.
    left_result = gradient_descent(
        nonconvex_function,
        nonconvex_gradient,
        np.array([-1.5, 0.5]),
        learning_rate=0.05
    )

    right_result = gradient_descent(
        nonconvex_function,
        nonconvex_gradient,
        np.array([1.5, 0.5]),
        learning_rate=0.05
    )

    assert left_result["converged"]

    assert right_result["converged"]

    assert left_result["point"][0] < -0.9

    assert right_result["point"][0] > 0.9

    # The left local minimum has a lower function value.
    assert left_result["loss"] < right_result["loss"]

    # Both minima have positive definite Hessians.
    for result in [left_result, right_result]:

        eigenvalues = np.linalg.eigvalsh(
            nonconvex_hessian(result["point"])
        )

        assert np.all(eigenvalues > 0)

    # The central stationary point is a saddle point.
    roots = np.roots([4.0, 0.0, -4.0, 0.2])

    middle_root = min(
        roots,
        key=lambda root: abs(root.real)
    )

    saddle_point = np.array([
        middle_root.real,
        0.0
    ])

    saddle_classification, saddle_eigenvalues = (
        classify_stationary_point(
            nonconvex_gradient(saddle_point),
            nonconvex_hessian(saddle_point)
        )
    )

    assert saddle_classification == "Saddle point"

    assert (
        saddle_eigenvalues[0] < 0
        and saddle_eigenvalues[1] > 0
    )

    print("\n" + "=" * 70)
    print("ALL CONVEX OPTIMIZATION CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
