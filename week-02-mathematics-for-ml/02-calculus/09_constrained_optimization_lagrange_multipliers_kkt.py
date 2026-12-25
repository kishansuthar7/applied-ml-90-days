
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 09

Topics:
1. Constrained optimization
2. Equality constraints
3. Lagrange multipliers
4. KKT conditions
5. Inequality constraints
6. Active and inactive constraints
7. KKT verification

Implementation: NumPy
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_matrix(
    matrix: np.ndarray,
    name: str
) -> np.ndarray:

    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain finite values.")

    return matrix


def validate_vector(
    vector: np.ndarray,
    name: str
) -> np.ndarray:

    vector = np.asarray(vector, dtype=float)

    if vector.ndim != 1:
        raise ValueError(f"{name} must be a 1D vector.")

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain finite values.")

    return vector


# ============================================================
# 2. EQUALITY-CONSTRAINED QUADRATIC OBJECTIVE
# ============================================================

def quadratic_objective(
    x: np.ndarray,
    H: np.ndarray,
    c: np.ndarray
) -> float:
    """
    Minimize:

        f(x) = 0.5 * x.T @ H @ x + c.T @ x

    Subject to:

        A @ x = b
    """

    x = validate_vector(x, "x")
    H = validate_matrix(H, "H")
    c = validate_vector(c, "c")

    return float(
        0.5 * x @ H @ x + c @ x
    )


# ============================================================
# 3. SOLVE EQUALITY-CONSTRAINED QUADRATIC PROBLEM
# ============================================================

def solve_equality_constrained_quadratic(
    H: np.ndarray,
    c: np.ndarray,
    A: np.ndarray,
    b: np.ndarray
) -> dict:
    """
    Solve the equality-constrained quadratic problem.

    Lagrangian:

        L(x, lambda)
        = 0.5*x.T@H@x + c.T@x + lambda.T@(A@x-b)

    KKT linear system:

        [H   A.T] [x     ] = [-c]
        [A    0 ] [lambda]   [ b]

    Assumes H is symmetric and KKT system is nonsingular.
    """

    H = validate_matrix(H, "H")
    c = validate_vector(c, "c")
    A = validate_matrix(A, "A")
    b = validate_vector(b, "b")

    n = H.shape[0]
    m = A.shape[0]

    if H.shape != (n, n):
        raise ValueError("H must be square.")

    if c.shape != (n,):
        raise ValueError("c dimensions do not match H.")

    if A.shape[1] != n:
        raise ValueError("A dimensions do not match H.")

    if b.shape != (m,):
        raise ValueError("b dimensions do not match A.")

    if not np.allclose(H, H.T, atol=1e-10):
        raise ValueError("H must be symmetric.")

    zero_block = np.zeros((m, m))

    # Construct KKT matrix.
    kkt_matrix = np.block([
        [H, A.T],
        [A, zero_block]
    ])

    # Construct right-hand side.
    rhs = np.concatenate([
        -c,
        b
    ])

    # Solve the KKT linear system.
    solution = np.linalg.solve(
        kkt_matrix,
        rhs
    )

    x_solution = solution[:n]

    lambda_solution = solution[n:]

    objective_value = quadratic_objective(
        x_solution,
        H,
        c
    )

    # Verify stationarity.
    stationarity = (
        H @ x_solution
        + c
        + A.T @ lambda_solution
    )

    # Verify equality constraint.
    feasibility = A @ x_solution - b

    return {
        "solution": x_solution,
        "multipliers": lambda_solution,
        "objective": objective_value,
        "stationarity_residual": stationarity,
        "feasibility_residual": feasibility
    }


# ============================================================
# 4. KKT VERIFICATION FOR INEQUALITY CONSTRAINTS
# ============================================================

def verify_inequality_kkt(
    objective_gradient: np.ndarray,
    constraint_gradients: np.ndarray,
    constraint_values: np.ndarray,
    multipliers: np.ndarray,
    tolerance: float = 1e-9
) -> dict:
    """
    Verify KKT conditions for:

        minimize f(x)
        subject to g_i(x) <= 0

    Lagrangian:

        L = f + sum(lambda_i * g_i)

    Conditions:

        1. Stationarity
        2. Primal feasibility
        3. Dual feasibility
        4. Complementary slackness

    This function verifies a supplied candidate;
    it does not solve an arbitrary inequality problem.
    """

    objective_gradient = validate_vector(
        objective_gradient,
        "objective_gradient"
    )

    constraint_gradients = validate_matrix(
        constraint_gradients,
        "constraint_gradients"
    )

    constraint_values = validate_vector(
        constraint_values,
        "constraint_values"
    )

    multipliers = validate_vector(
        multipliers,
        "multipliers"
    )

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive.")

    n = objective_gradient.size
    m = constraint_values.size

    if constraint_gradients.shape != (m, n):
        raise ValueError(
            "Constraint gradient dimensions are invalid."
        )

    if multipliers.shape != (m,):
        raise ValueError(
            "Multiplier dimensions are invalid."
        )

    # 1. Stationarity.
    stationarity_residual = (
        objective_gradient
        + constraint_gradients.T @ multipliers
    )

    # 2. Primal feasibility: g(x) <= 0.
    primal_feasibility = np.all(
        constraint_values <= tolerance
    )

    # 3. Dual feasibility: lambda >= 0.
    dual_feasibility = np.all(
        multipliers >= -tolerance
    )

    # 4. Complementary slackness.
    complementary_slackness = (
        multipliers * constraint_values
    )

    stationarity_passed = np.allclose(
        stationarity_residual,
        0,
        atol=tolerance
    )

    complementary_passed = np.allclose(
        complementary_slackness,
        0,
        atol=tolerance
    )

    return {
        "stationarity_residual": stationarity_residual,
        "primal_feasibility": primal_feasibility,
        "dual_feasibility": dual_feasibility,
        "complementary_slackness": complementary_slackness,
        "stationarity_passed": stationarity_passed,
        "complementary_passed": complementary_passed,
        "all_kkt_conditions_passed": (
            stationarity_passed
            and primal_feasibility
            and dual_feasibility
            and complementary_passed
        )
    }


# ============================================================
# 5. SCALAR INEQUALITY-CONSTRAINED OPTIMIZATION
# ============================================================

def solve_scalar_upper_bound_problem(
    target: float,
    upper_bound: float
) -> dict:
    """
    Solve:

        minimize f(x) = (x - target)^2

        subject to x <= upper_bound

    Standard constraint:

        g(x) = x - upper_bound <= 0

    Because this is a one-dimensional convex quadratic,
    its constrained solution is:

        x* = min(target, upper_bound)
    """

    if not np.isfinite(target) or not np.isfinite(upper_bound):
        raise ValueError("Inputs must be finite.")

    # Determine the constrained optimum.
    x_solution = min(target, upper_bound)

    # Objective gradient:
    # f'(x) = 2(x - target)

    objective_gradient = 2 * (
        x_solution - target
    )

    # Constraint gradient:
    # g'(x) = 1

    constraint_gradient = np.array([
        [1.0]
    ])

    # Constraint value:
    # g(x) = x - upper_bound

    constraint_value = np.array([
        x_solution - upper_bound
    ])

    # Stationarity:
    # f'(x) + lambda = 0
    multiplier = -objective_gradient

    multipliers = np.array([
        multiplier
    ])

    return {
        "x": x_solution,
        "objective": float(
            (x_solution - target)**2
        ),
        "objective_gradient": np.array([
            objective_gradient
        ]),
        "constraint_gradients": constraint_gradient,
        "constraint_values": constraint_value,
        "multipliers": multipliers
    }


# ============================================================
# 6. DEMONSTRATE LAGRANGE MULTIPLIERS
# ============================================================

def demonstrate_lagrange_multipliers() -> None:

    print("\n[1] EQUALITY-CONSTRAINED OPTIMIZATION")

    # Objective:
    # f(x,y) = x^2 + y^2
    #
    # Standard quadratic form:
    # 0.5 * x.T @ H @ x

    H = np.array([
        [2.0, 0.0],
        [0.0, 2.0]
    ])

    c = np.array([
        0.0,
        0.0
    ])

    # Equality constraint:
    # x + y = 2

    A = np.array([
        [1.0, 1.0]
    ])

    b = np.array([
        2.0
    ])

    result = solve_equality_constrained_quadratic(
        H,
        c,
        A,
        b
    )

    print("Objective: f(x,y) = x^2 + y^2")

    print("Constraint: x + y = 2")

    print("\nOptimal parameters:", result["solution"])

    print("Lagrange multiplier:", result["multipliers"])

    print("Minimum objective:", result["objective"])

    print(
        "Stationarity residual:",
        result["stationarity_residual"]
    )

    print(
        "Equality feasibility residual:",
        result["feasibility_residual"]
    )


# ============================================================
# 7. DEMONSTRATE ACTIVE INEQUALITY CONSTRAINT
# ============================================================

def demonstrate_active_constraint() -> None:

    print("\n[2] ACTIVE INEQUALITY CONSTRAINT")

    # Minimize (x - 3)^2 subject to x <= 1.

    result = solve_scalar_upper_bound_problem(
        target=3.0,
        upper_bound=1.0
    )

    kkt = verify_inequality_kkt(
        result["objective_gradient"],
        result["constraint_gradients"],
        result["constraint_values"],
        result["multipliers"]
    )

    print("Objective: (x - 3)^2")

    print("Constraint: x <= 1")

    print("\nConstrained solution:", result["x"])

    print("Minimum objective:", result["objective"])

    print("Objective gradient:", result["objective_gradient"])

    print("Constraint value:", result["constraint_values"])

    print("Multiplier:", result["multipliers"])

    print("\nKKT Verification:")

    print(
        "Stationarity:",
        kkt["stationarity_residual"]
    )

    print(
        "Primal feasibility:",
        kkt["primal_feasibility"]
    )

    print(
        "Dual feasibility:",
        kkt["dual_feasibility"]
    )

    print(
        "Complementary slackness:",
        kkt["complementary_slackness"]
    )

    print(
        "All KKT conditions passed:",
        kkt["all_kkt_conditions_passed"]
    )


# ============================================================
# 8. DEMONSTRATE INACTIVE INEQUALITY CONSTRAINT
# ============================================================

def demonstrate_inactive_constraint() -> None:

    print("\n[3] INACTIVE INEQUALITY CONSTRAINT")

    # Minimize (x - 0)^2 subject to x <= 1.

    result = solve_scalar_upper_bound_problem(
        target=0.0,
        upper_bound=1.0
    )

    kkt = verify_inequality_kkt(
        result["objective_gradient"],
        result["constraint_gradients"],
        result["constraint_values"],
        result["multipliers"]
    )

    print("Objective: x^2")

    print("Constraint: x <= 1")

    print("\nConstrained solution:", result["x"])

    print("Minimum objective:", result["objective"])

    print("Constraint value:", result["constraint_values"])

    print("Multiplier:", result["multipliers"])

    print("\nKKT Verification:")

    print(
        "Primal feasibility:",
        kkt["primal_feasibility"]
    )

    print(
        "Dual feasibility:",
        kkt["dual_feasibility"]
    )

    print(
        "Complementary slackness:",
        kkt["complementary_slackness"]
    )

    print(
        "All KKT conditions passed:",
        kkt["all_kkt_conditions_passed"]
    )


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 09")
    print("LAGRANGE MULTIPLIERS AND KKT CONDITIONS")
    print("=" * 70)

    demonstrate_lagrange_multipliers()

    demonstrate_active_constraint()

    demonstrate_inactive_constraint()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Equality-constrained optimization.
    H = np.eye(2) * 2

    c = np.zeros(2)

    A = np.array([
        [1.0, 1.0]
    ])

    b = np.array([
        2.0
    ])

    equality_result = solve_equality_constrained_quadratic(
        H,
        c,
        A,
        b
    )

    assert np.allclose(
        equality_result["solution"],
        [1.0, 1.0]
    )

    assert np.allclose(
        equality_result["multipliers"],
        [-2.0]
    )

    assert np.isclose(
        equality_result["objective"],
        2.0
    )

    assert np.allclose(
        equality_result["stationarity_residual"],
        0
    )

    assert np.allclose(
        equality_result["feasibility_residual"],
        0
    )

    # Active inequality constraint.
    active_result = solve_scalar_upper_bound_problem(
        3.0,
        1.0
    )

    active_kkt = verify_inequality_kkt(
        active_result["objective_gradient"],
        active_result["constraint_gradients"],
        active_result["constraint_values"],
        active_result["multipliers"]
    )

    assert np.isclose(
        active_result["x"],
        1.0
    )

    assert np.isclose(
        active_result["multipliers"][0],
        4.0
    )

    assert active_kkt["all_kkt_conditions_passed"]

    assert np.isclose(
        active_kkt["complementary_slackness"][0],
        0.0
    )

    # Inactive inequality constraint.
    inactive_result = solve_scalar_upper_bound_problem(
        0.0,
        1.0
    )

    inactive_kkt = verify_inequality_kkt(
        inactive_result["objective_gradient"],
        inactive_result["constraint_gradients"],
        inactive_result["constraint_values"],
        inactive_result["multipliers"]
    )

    assert np.isclose(
        inactive_result["x"],
        0.0
    )

    assert np.isclose(
        inactive_result["multipliers"][0],
        0.0
    )

    assert inactive_kkt["all_kkt_conditions_passed"]

    assert inactive_result["constraint_values"][0] < 0

    print("\n" + "=" * 70)
    print("ALL LAGRANGE MULTIPLIER AND KKT CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
