
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 10

Topics:
1. Numerical differentiation
2. Forward, backward and central differences
3. Step-size sensitivity
4. Numerical gradients
5. Analytical vs numerical gradient checking
6. Gradient checking for Linear Regression
7. Optimization using verified gradients
"""

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_vector(vector: np.ndarray, name: str = "vector") -> np.ndarray:
    """Validate and return a finite, non-empty 1D NumPy array."""

    result = np.asarray(vector, dtype=float)

    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector.")

    if result.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")

    return result


def validate_step_size(h: float) -> float:
    """Validate the finite-difference step size."""

    h = float(h)

    if not np.isfinite(h) or h <= 0:
        raise ValueError("Step size h must be finite and positive.")

    return h


def evaluate_scalar(function, value: float) -> float:
    """Evaluate a function and ensure it returns a finite scalar."""

    result = np.asarray(function(value), dtype=float)

    if result.ndim != 0:
        raise ValueError("Function must return a scalar.")

    result = float(result)

    if not np.isfinite(result):
        raise ValueError("Function returned a non-finite value.")

    return result


# ============================================================
# 2. NUMERICAL DERIVATIVES
# ============================================================

def numerical_derivative(
    function,
    x: float,
    h: float = 1e-5,
    method: str = "central"
) -> float:
    """
    Estimate a single-variable derivative.

    Supported methods:
    - forward
    - backward
    - central
    """

    x = float(x)
    h = validate_step_size(h)

    if not np.isfinite(x):
        raise ValueError("x must be finite.")

    if method == "forward":

        result = (
            evaluate_scalar(function, x + h)
            - evaluate_scalar(function, x)
        ) / h

    elif method == "backward":

        result = (
            evaluate_scalar(function, x)
            - evaluate_scalar(function, x - h)
        ) / h

    elif method == "central":

        result = (
            evaluate_scalar(function, x + h)
            - evaluate_scalar(function, x - h)
        ) / (2 * h)

    else:
        raise ValueError(
            "method must be 'forward', 'backward', or 'central'."
        )

    if not np.isfinite(result):
        raise ValueError("Numerical derivative is not finite.")

    return float(result)


# ============================================================
# 3. STEP-SIZE SENSITIVITY
# ============================================================

def demonstrate_step_size_sensitivity() -> None:
    """
    Show how changing h affects numerical derivative accuracy.
    """

    def function(x: float) -> float:
        return np.sin(x) + x**3

    def analytical_derivative(x: float) -> float:
        return np.cos(x) + 3 * x**2

    x = 0.7
    true_derivative = analytical_derivative(x)

    step_sizes = [1e-1, 1e-3, 1e-5, 1e-7, 1e-9]

    print("\n[1] STEP-SIZE SENSITIVITY")
    print(f"Evaluation point: x = {x}")
    print(f"True derivative: {true_derivative:.12f}")

    print("\nCentral Difference Approximation:")

    for h in step_sizes:

        approximation = numerical_derivative(
            function,
            x,
            h=h,
            method="central"
        )

        error = abs(approximation - true_derivative)

        print(
            f"h = {h:.0e} | "
            f"Approximation = {approximation:.12f} | "
            f"Absolute Error = {error:.3e}"
        )


# ============================================================
# 4. COMPARE FINITE DIFFERENCE METHODS
# ============================================================

def demonstrate_finite_differences() -> None:
    """
    Compare forward, backward and central difference.
    """

    def function(x: float) -> float:
        return x**3 - 2*x**2 + 4*x - 1

    def analytical_derivative(x: float) -> float:
        return 3*x**2 - 4*x + 4

    x = 2.0
    h = 1e-5

    true_value = analytical_derivative(x)

    methods = ["forward", "backward", "central"]

    print("\n[2] FINITE DIFFERENCE METHODS")
    print("Function: f(x) = x^3 - 2x^2 + 4x - 1")
    print(f"Evaluation point: x = {x}")
    print(f"Analytical derivative: {true_value}")

    for method in methods:

        approximation = numerical_derivative(
            function,
            x,
            h=h,
            method=method
        )

        error = abs(approximation - true_value)

        print(
            f"{method.capitalize():10s} | "
            f"Approximation = {approximation:.10f} | "
            f"Error = {error:.3e}"
        )


# ============================================================
# 5. NUMERICAL GRADIENT
# ============================================================

def numerical_gradient(
    function,
    parameters: np.ndarray,
    h: float = 1e-5
) -> np.ndarray:
    """
    Estimate the gradient using central differences.

    For n parameters, approximately 2n function evaluations
    are required.
    """

    parameters = validate_vector(parameters, "parameters").copy()
    h = validate_step_size(h)

    gradient = np.zeros_like(parameters)

    for i in range(len(parameters)):

        params_plus = parameters.copy()
        params_minus = parameters.copy()

        params_plus[i] += h
        params_minus[i] -= h

        value_plus = function(params_plus)
        value_minus = function(params_minus)

        value_plus = float(value_plus)
        value_minus = float(value_minus)

        if not np.isfinite(value_plus) or not np.isfinite(value_minus):
            raise ValueError("Objective returned a non-finite value.")

        gradient[i] = (value_plus - value_minus) / (2 * h)

    return gradient


# ============================================================
# 6. GRADIENT CHECKING
# ============================================================

def gradient_check(
    analytical_gradient: np.ndarray,
    numerical_gradient_value: np.ndarray
) -> tuple[float, bool]:
    """
    Compare analytical and numerical gradients.

    Relative error:

    || analytical - numerical ||
    -----------------------------------------
    max(1, || analytical || + || numerical ||)
    """

    analytical_gradient = validate_vector(
        analytical_gradient,
        "analytical_gradient"
    )

    numerical_gradient_value = validate_vector(
        numerical_gradient_value,
        "numerical_gradient"
    )

    if analytical_gradient.shape != numerical_gradient_value.shape:
        raise ValueError("Both gradients must have the same shape.")

    difference = np.linalg.norm(
        analytical_gradient - numerical_gradient_value
    )

    denominator = max(
        1.0,
        np.linalg.norm(analytical_gradient)
        + np.linalg.norm(numerical_gradient_value)
    )

    relative_error = difference / denominator

    passed = relative_error < 1e-7

    return float(relative_error), passed


# ============================================================
# 7. NONLINEAR OBJECTIVE GRADIENT CHECK
# ============================================================

def demonstrate_nonlinear_gradient_check() -> None:
    """
    Verify the gradient of a nonlinear two-variable function.
    """

    def objective(parameters: np.ndarray) -> float:

        x, y = parameters

        return (
            np.sin(x) * np.exp(y)
            + 0.5 * x**2
            + 2 * y**2
        )

    def analytical_gradient(parameters: np.ndarray) -> np.ndarray:

        x, y = parameters

        gradient_x = np.cos(x) * np.exp(y) + x

        gradient_y = np.sin(x) * np.exp(y) + 4 * y

        return np.array([gradient_x, gradient_y])

    parameters = np.array([0.4, -0.2])

    analytic = analytical_gradient(parameters)

    numeric = numerical_gradient(
        objective,
        parameters,
        h=1e-5
    )

    relative_error, passed = gradient_check(analytic, numeric)

    print("\n[3] NONLINEAR GRADIENT CHECK")

    print(f"Parameters: {parameters}")
    print(f"Objective value: {objective(parameters):.10f}")

    print(f"Analytical gradient: {analytic}")
    print(f"Numerical gradient:  {numeric}")

    print(f"Relative error: {relative_error:.3e}")
    print(f"Gradient check passed: {passed}")

    assert passed, "Nonlinear gradient check failed!"


# ============================================================
# 8. LINEAR REGRESSION OBJECTIVE
# ============================================================

def demonstrate_linear_regression_gradient_check() -> None:
    """
    Verify the analytical gradient of Linear Regression.

    Model:
        y_pred = w*x + b

    Loss:
        MSE = mean((y_pred - y)^2)
    """

    x = np.array([1., 2., 3., 4., 5., 6.])

    noise = np.array([-0.4, 0.2, -0.1, 0.3, -0.2, 0.1])

    y = 3.5 * x + 2.0 + noise

    def objective(parameters: np.ndarray) -> float:

        weight, bias = parameters

        predictions = weight * x + bias

        errors = predictions - y

        return float(np.mean(errors**2))

    def analytical_gradient(parameters: np.ndarray) -> np.ndarray:

        weight, bias = parameters

        predictions = weight * x + bias

        errors = predictions - y

        gradient_weight = 2 * np.mean(errors * x)

        gradient_bias = 2 * np.mean(errors)

        return np.array([gradient_weight, gradient_bias])

    initial_parameters = np.array([1.2, -0.5])

    analytic = analytical_gradient(initial_parameters)

    numeric = numerical_gradient(
        objective,
        initial_parameters,
        h=1e-5
    )

    relative_error, passed = gradient_check(analytic, numeric)

    print("\n[4] LINEAR REGRESSION GRADIENT CHECK")

    print(f"Initial parameters [w, b]: {initial_parameters}")
    print(f"Initial MSE: {objective(initial_parameters):.8f}")

    print(f"Analytical gradient: {analytic}")
    print(f"Numerical gradient:  {numeric}")

    print(f"Relative error: {relative_error:.3e}")
    print(f"Gradient check passed: {passed}")

    assert passed, "Linear Regression gradient check failed!"


# ============================================================
# 9. LINEAR REGRESSION USING GRADIENT DESCENT
# ============================================================

def train_linear_regression() -> None:
    """
    Train Linear Regression using its analytical gradient.
    """

    x = np.array([1., 2., 3., 4., 5., 6.])

    noise = np.array([-0.4, 0.2, -0.1, 0.3, -0.2, 0.1])

    y = 3.5 * x + 2.0 + noise

    def objective(parameters: np.ndarray) -> float:

        weight, bias = parameters

        predictions = weight * x + bias

        errors = predictions - y

        return float(np.mean(errors**2))

    def analytical_gradient(parameters: np.ndarray) -> np.ndarray:

        weight, bias = parameters

        predictions = weight * x + bias

        errors = predictions - y

        gradient_weight = 2 * np.mean(errors * x)

        gradient_bias = 2 * np.mean(errors)

        return np.array([gradient_weight, gradient_bias])

    # Initial parameters
    parameters = np.array([0.0, 0.0])

    learning_rate = 0.03
    iterations = 1500

    initial_loss = objective(parameters)

    # Gradient Descent
    for iteration in range(iterations):

        gradients = analytical_gradient(parameters)

        parameters -= learning_rate * gradients

    final_loss = objective(parameters)

    # Independent least-squares reference solution
    design_matrix = np.column_stack(
        [x, np.ones_like(x)]
    )

    reference_parameters, _, _, _ = np.linalg.lstsq(
        design_matrix,
        y,
        rcond=None
    )

    print("\n[5] LINEAR REGRESSION OPTIMIZATION")

    print("Initial parameters: [0.0, 0.0]")
    print(f"Final parameters:   {parameters}")
    print(f"Reference parameters: {reference_parameters}")

    print(f"Initial MSE: {initial_loss:.10f}")
    print(f"Final MSE:   {final_loss:.10f}")

    print(f"Learning rate: {learning_rate}")
    print(f"Iterations: {iterations}")

    print(
        "Parameters match least-squares solution:",
        np.allclose(parameters, reference_parameters, atol=1e-5)
    )

    assert final_loss < initial_loss

    assert np.allclose(
        parameters,
        reference_parameters,
        atol=1e-5
    ), "Gradient Descent did not converge sufficiently close to reference."


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 10")
    print("NUMERICAL OPTIMIZATION AND GRADIENT CHECKING")
    print("=" * 70)

    demonstrate_step_size_sensitivity()

    demonstrate_finite_differences()

    demonstrate_nonlinear_gradient_check()

    demonstrate_linear_regression_gradient_check()

    train_linear_regression()

    print("\n" + "=" * 70)
    print("ALL NUMERICAL OPTIMIZATION AND GRADIENT CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
