
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 06

Topics:
1. Optimization fundamentals
2. Objective functions
3. Gradient Descent
4. Learning rate
5. Single-variable optimization
6. Multivariable optimization
7. Batch Gradient Descent
8. Linear Regression using NumPy
9. Convergence and stopping criteria

Implementation: NumPy
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_parameters(
    parameters: np.ndarray
) -> np.ndarray:
    """Validate a finite, non-empty parameter vector."""

    parameters = np.asarray(
        parameters,
        dtype=float
    )

    if parameters.ndim != 1:
        raise ValueError(
            "Parameters must be one-dimensional."
        )

    if parameters.size == 0:
        raise ValueError(
            "Parameters cannot be empty."
        )

    if not np.all(np.isfinite(parameters)):
        raise ValueError(
            "Parameters must contain finite values."
        )

    return parameters


def validate_positive_scalar(
    value: float,
    name: str
) -> float:
    """Validate a finite positive scalar."""

    if isinstance(value, bool) or not np.isscalar(value):
        raise TypeError(
            f"{name} must be a numeric scalar."
        )

    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be positive and finite."
        )

    return value


# ============================================================
# 2. GENERIC GRADIENT DESCENT OPTIMIZER
# ============================================================

def gradient_descent(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.1,
    max_iterations: int = 1000,
    tolerance: float = 1e-8
) -> dict:
    """
    Generic Batch Gradient Descent optimizer.

    Update:
        parameters = parameters - learning_rate * gradient

    Stops when:
        gradient norm <= tolerance

    Or when maximum iterations are reached.
    """

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_positive_scalar(
        learning_rate,
        "learning_rate"
    )

    tolerance = validate_positive_scalar(
        tolerance,
        "tolerance"
    )

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations <= 0
    ):
        raise ValueError(
            "max_iterations must be a positive integer."
        )

    current_loss = float(
        objective(parameters)
    )

    if not np.isfinite(current_loss):
        raise FloatingPointError(
            "Initial objective value is not finite."
        )

    loss_history = [current_loss]

    converged = False
    iterations = 0

    for iteration in range(max_iterations):

        gradient = np.asarray(
            gradient_function(parameters),
            dtype=float
        )

        if gradient.shape != parameters.shape:
            raise ValueError(
                "Gradient shape must match parameter shape."
            )

        if not np.all(np.isfinite(gradient)):
            raise FloatingPointError(
                "Gradient contains non-finite values."
            )

        gradient_norm = float(
            np.linalg.norm(gradient)
        )

        if gradient_norm <= tolerance:
            converged = True
            break

        # Gradient Descent update.
        updated_parameters = (
            parameters - learning_rate * gradient
        )

        if not np.all(np.isfinite(updated_parameters)):
            raise FloatingPointError(
                "Parameter update produced non-finite values."
            )

        updated_loss = float(
            objective(updated_parameters)
        )

        if not np.isfinite(updated_loss):
            raise FloatingPointError(
                "Objective became non-finite."
            )

        parameters = updated_parameters

        current_loss = updated_loss

        loss_history.append(current_loss)

        iterations = iteration + 1

    # Check convergence after the final update.
    final_gradient = np.asarray(
        gradient_function(parameters),
        dtype=float
    )

    final_gradient_norm = float(
        np.linalg.norm(final_gradient)
    )

    if final_gradient_norm <= tolerance:
        converged = True

    return {
        "parameters": parameters,
        "loss": current_loss,
        "iterations": iterations,
        "gradient_norm": final_gradient_norm,
        "converged": converged,
        "loss_history": np.array(
            loss_history,
            dtype=float
        )
    }


# ============================================================
# 3. SINGLE-VARIABLE OPTIMIZATION
# ============================================================

def single_variable_objective(
    parameters: np.ndarray
) -> float:
    """
    J(w) = (w - 5)^2

    Global minimum at w = 5.
    """

    parameters = validate_parameters(parameters)

    if parameters.size != 1:
        raise ValueError(
            "Expected one parameter."
        )

    w = parameters[0]

    return float((w - 5)**2)


def single_variable_gradient(
    parameters: np.ndarray
) -> np.ndarray:
    """
    dJ/dw = 2(w - 5)
    """

    parameters = validate_parameters(parameters)

    w = parameters[0]

    return np.array([
        2 * (w - 5)
    ])


# ============================================================
# 4. MULTIVARIABLE OPTIMIZATION
# ============================================================

def multivariable_objective(
    parameters: np.ndarray
) -> float:
    """
    J(w1, w2) = (w1 - 3)^2 + 2(w2 + 1)^2

    Global minimum:
        w1 = 3
        w2 = -1
    """

    parameters = validate_parameters(parameters)

    if parameters.size != 2:
        raise ValueError(
            "Expected two parameters."
        )

    w1, w2 = parameters

    return float(
        (w1 - 3)**2
        + 2 * (w2 + 1)**2
    )


def multivariable_gradient(
    parameters: np.ndarray
) -> np.ndarray:
    """
    Gradient:

    dJ/dw1 = 2(w1 - 3)
    dJ/dw2 = 4(w2 + 1)
    """

    parameters = validate_parameters(parameters)

    w1, w2 = parameters

    return np.array([
        2 * (w1 - 3),
        4 * (w2 + 1)
    ])


# ============================================================
# 5. LINEAR REGRESSION OBJECTIVE
# ============================================================

def linear_regression_mse(
    parameters: np.ndarray,
    X: np.ndarray,
    y: np.ndarray
) -> float:
    """
    Linear Regression:

        prediction = w*x + b

    Mean Squared Error:

        MSE = mean((prediction - actual)^2)
    """

    parameters = validate_parameters(parameters)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 1 or y.ndim != 1:
        raise ValueError(
            "X and y must be one-dimensional."
        )

    if X.shape != y.shape:
        raise ValueError(
            "X and y must have matching shapes."
        )

    if X.size == 0:
        raise ValueError(
            "Training data cannot be empty."
        )

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError(
            "Training data must contain finite values."
        )

    if parameters.size != 2:
        raise ValueError(
            "Expected weight and bias parameters."
        )

    weight, bias = parameters

    predictions = weight * X + bias

    errors = predictions - y

    return float(
        np.mean(errors**2)
    )


# ============================================================
# 6. LINEAR REGRESSION GRADIENT
# ============================================================

def linear_regression_gradient(
    parameters: np.ndarray,
    X: np.ndarray,
    y: np.ndarray
) -> np.ndarray:
    """
    Analytical MSE gradients:

    dMSE/dw = (2/n) * sum(error * X)

    dMSE/db = (2/n) * sum(error)
    """

    parameters = validate_parameters(parameters)

    if parameters.size != 2:
        raise ValueError(
            "Expected weight and bias."
        )

    weight, bias = parameters

    predictions = weight * X + bias

    errors = predictions - y

    _n_samples = X.size

    weight_gradient = (
        2 * np.mean(errors * X)
    )

    bias_gradient = (
        2 * np.mean(errors)
    )

    return np.array([
        weight_gradient,
        bias_gradient
    ])


# ============================================================
# 7. DEMONSTRATE SINGLE-VARIABLE OPTIMIZATION
# ============================================================

def demonstrate_single_variable() -> None:

    print("\n[1] SINGLE-VARIABLE GRADIENT DESCENT")

    initial_parameters = np.array([-2.0])

    initial_loss = single_variable_objective(
        initial_parameters
    )

    result = gradient_descent(
        objective=single_variable_objective,
        gradient_function=single_variable_gradient,
        initial_parameters=initial_parameters,
        learning_rate=0.1,
        max_iterations=500,
        tolerance=1e-8
    )

    print("Objective: J(w) = (w - 5)^2")

    print("Initial parameter:", initial_parameters)
    print("Initial loss:", initial_loss)

    print("\nOptimized parameter:", result["parameters"])
    print("Final loss:", result["loss"])
    print("Iterations:", result["iterations"])
    print("Gradient norm:", result["gradient_norm"])
    print("Converged:", result["converged"])


# ============================================================
# 8. DEMONSTRATE MULTIVARIABLE OPTIMIZATION
# ============================================================

def demonstrate_multivariable() -> None:

    print("\n[2] MULTIVARIABLE GRADIENT DESCENT")

    initial_parameters = np.array([
        1.0,
        2.0
    ])

    initial_loss = multivariable_objective(
        initial_parameters
    )

    result = gradient_descent(
        objective=multivariable_objective,
        gradient_function=multivariable_gradient,
        initial_parameters=initial_parameters,
        learning_rate=0.1,
        max_iterations=500,
        tolerance=1e-8
    )

    print(
        "Objective: J(w1,w2) = "
        "(w1 - 3)^2 + 2(w2 + 1)^2"
    )

    print("Initial parameters:", initial_parameters)
    print("Initial loss:", initial_loss)

    print("\nOptimized parameters:", result["parameters"])
    print("Final loss:", result["loss"])
    print("Iterations:", result["iterations"])
    print("Gradient norm:", result["gradient_norm"])
    print("Converged:", result["converged"])


# ============================================================
# 9. DEMONSTRATE BATCH GRADIENT DESCENT FOR REGRESSION
# ============================================================

def demonstrate_linear_regression() -> None:

    print("\n[3] LINEAR REGRESSION USING GRADIENT DESCENT")

    # Reproducible synthetic dataset.
    rng = np.random.default_rng(42)

    X = np.linspace(
        -3,
        3,
        80
    )

    # True underlying relationship:
    # y = 3x + 4 + noise

    noise = rng.normal(
        loc=0,
        scale=0.3,
        size=X.size
    )

    y = 3 * X + 4 + noise

    # Parameters: [weight, bias]
    initial_parameters = np.array([
        0.0,
        0.0
    ])

    initial_loss = linear_regression_mse(
        initial_parameters,
        X,
        y
    )

    # Bind dataset to objective and gradient functions.
    objective = lambda parameters: linear_regression_mse(
        parameters,
        X,
        y
    )

    gradient_function = lambda parameters: (
        linear_regression_gradient(
            parameters,
            X,
            y
        )
    )

    result = gradient_descent(
        objective=objective,
        gradient_function=gradient_function,
        initial_parameters=initial_parameters,
        learning_rate=0.05,
        max_iterations=2000,
        tolerance=1e-8
    )

    weight, bias = result["parameters"]

    print("Dataset samples:", X.size)

    print("Actual relationship: y = 3x + 4 + noise")

    print("Initial parameters:", initial_parameters)
    print("Initial MSE:", initial_loss)

    print("\nLearned weight:", weight)
    print("Learned bias:", bias)

    print("Learned equation:")
    print(f"y = {weight:.6f}x + {bias:.6f}")

    print("\nFinal MSE:", result["loss"])
    print("Iterations:", result["iterations"])
    print("Gradient norm:", result["gradient_norm"])
    print("Converged:", result["converged"])


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 06")
    print("OPTIMIZATION FUNDAMENTALS AND GRADIENT DESCENT")
    print("=" * 70)

    demonstrate_single_variable()

    demonstrate_multivariable()

    demonstrate_linear_regression()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    # Single-variable optimization.
    single_result = gradient_descent(
        objective=single_variable_objective,
        gradient_function=single_variable_gradient,
        initial_parameters=np.array([-2.0]),
        learning_rate=0.1,
        max_iterations=500,
        tolerance=1e-8
    )

    assert np.allclose(
        single_result["parameters"],
        [5.0],
        atol=1e-6
    )

    assert single_result["loss"] < 1e-12

    assert single_result["converged"]

    # Multivariable optimization.
    multi_result = gradient_descent(
        objective=multivariable_objective,
        gradient_function=multivariable_gradient,
        initial_parameters=np.array([1.0, 2.0]),
        learning_rate=0.1,
        max_iterations=500,
        tolerance=1e-8
    )

    assert np.allclose(
        multi_result["parameters"],
        [3.0, -1.0],
        atol=1e-6
    )

    assert multi_result["loss"] < 1e-12

    assert multi_result["converged"]

    # Linear Regression.
    rng = np.random.default_rng(42)

    X = np.linspace(-3, 3, 80)

    y = (
        3 * X
        + 4
        + rng.normal(0, 0.3, size=X.size)
    )

    regression_objective = lambda parameters: (
        linear_regression_mse(
            parameters,
            X,
            y
        )
    )

    regression_gradient = lambda parameters: (
        linear_regression_gradient(
            parameters,
            X,
            y
        )
    )

    regression_result = gradient_descent(
        objective=regression_objective,
        gradient_function=regression_gradient,
        initial_parameters=np.array([0.0, 0.0]),
        learning_rate=0.05,
        max_iterations=2000,
        tolerance=1e-8
    )

    learned_weight, learned_bias = (
        regression_result["parameters"]
    )

    assert np.isclose(
        learned_weight,
        3.0,
        atol=0.1
    )

    assert np.isclose(
        learned_bias,
        4.0,
        atol=0.1
    )

    assert regression_result["loss"] < (
        linear_regression_mse(
            np.array([0.0, 0.0]),
            X,
            y
        )
    )

    assert regression_result["converged"]

    # Loss should not increase on these convex
    # objectives with the selected learning rates.
    assert np.all(
        np.diff(single_result["loss_history"]) <= 1e-12
    )

    assert np.all(
        np.diff(multi_result["loss_history"]) <= 1e-12
    )

    print("\n" + "=" * 70)
    print("ALL GRADIENT DESCENT AND OPTIMIZATION CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
