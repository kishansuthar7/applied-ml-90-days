
"""
MATHEMATICS FOR MACHINE LEARNING
CALCULUS - LESSON 07

Topics:
1. Learning Rate Scheduling
2. Step Decay
3. Exponential Decay
4. Cosine Decay
5. Momentum
6. AdaGrad
7. RMSProp
8. Adam
9. Optimizer Comparison

Implementation: NumPy
"""

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_parameters(
    parameters: np.ndarray
) -> np.ndarray:

    parameters = np.asarray(
        parameters,
        dtype=float
    )

    if parameters.ndim != 1 or parameters.size == 0:
        raise ValueError(
            "Parameters must be a non-empty 1D array."
        )

    if not np.all(np.isfinite(parameters)):
        raise ValueError(
            "Parameters must contain finite values."
        )

    return parameters


def validate_learning_rate(
    learning_rate: float
) -> float:

    if (
        isinstance(learning_rate, bool)
        or not np.isscalar(learning_rate)
    ):
        raise TypeError(
            "Learning rate must be numeric."
        )

    learning_rate = float(learning_rate)

    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            "Learning rate must be positive and finite."
        )

    return learning_rate


# ============================================================
# 2. OBJECTIVE FUNCTION
# ============================================================

def objective_function(
    parameters: np.ndarray
) -> float:
    """
    J(w1, w2) = (w1 - 3)^2 + 5(w2 + 2)^2

    Global minimum = [3, -2]
    """

    w1, w2 = validate_parameters(parameters)

    return float(
        (w1 - 3)**2
        + 5 * (w2 + 2)**2
    )


# ============================================================
# 3. ANALYTICAL GRADIENT
# ============================================================

def objective_gradient(
    parameters: np.ndarray
) -> np.ndarray:
    """
    Gradient:
        dJ/dw1 = 2(w1 - 3)
        dJ/dw2 = 10(w2 + 2)
    """

    w1, w2 = validate_parameters(parameters)

    return np.array([
        2 * (w1 - 3),
        10 * (w2 + 2)
    ])


# ============================================================
# 4. LEARNING RATE SCHEDULES
# ============================================================

def step_decay(
    initial_rate: float,
    iteration: int,
    drop_every: int = 100,
    factor: float = 0.5
) -> float:

    initial_rate = validate_learning_rate(initial_rate)

    if iteration < 0 or drop_every <= 0:
        raise ValueError("Invalid iteration or drop interval.")

    if not 0 < factor <= 1:
        raise ValueError("factor must be in (0, 1].")

    return initial_rate * factor ** (
        iteration // drop_every
    )


def exponential_decay(
    initial_rate: float,
    iteration: int,
    decay_rate: float = 0.005
) -> float:

    initial_rate = validate_learning_rate(initial_rate)

    if iteration < 0:
        raise ValueError("Iteration cannot be negative.")

    if decay_rate < 0 or not np.isfinite(decay_rate):
        raise ValueError("decay_rate must be non-negative.")

    return float(
        initial_rate * np.exp(-decay_rate * iteration)
    )


def cosine_decay(
    initial_rate: float,
    iteration: int,
    total_iterations: int
) -> float:

    initial_rate = validate_learning_rate(initial_rate)

    if total_iterations <= 0 or iteration < 0:
        raise ValueError("Invalid iteration configuration.")

    progress = min(iteration / total_iterations, 1.0)

    return float(
        initial_rate
        * 0.5
        * (1 + np.cos(np.pi * progress))
    )


# ============================================================
# 5. COMMON OPTIMIZER RESULT
# ============================================================

def optimizer_result(
    parameters: np.ndarray,
    iterations: int,
    loss_history: list[float],
    gradient_function,
    tolerance: float
) -> dict:

    final_gradient = gradient_function(parameters)

    return {
        "parameters": parameters.copy(),
        "loss": float(loss_history[-1]),
        "iterations": iterations,
        "gradient_norm": float(
            np.linalg.norm(final_gradient)
        ),
        "converged": (
            np.linalg.norm(final_gradient) <= tolerance
        ),
        "loss_history": np.asarray(
            loss_history,
            dtype=float
        )
    }


# ============================================================
# 6. VANILLA GRADIENT DESCENT
# ============================================================

def run_gradient_descent(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.08,
    max_iterations: int = 5000,
    tolerance: float = 1e-6
) -> dict:

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_learning_rate(
        learning_rate
    )

    loss_history = [objective(parameters)]

    iterations = 0

    for iteration in range(max_iterations):

        gradient = gradient_function(parameters)

        if np.linalg.norm(gradient) <= tolerance:
            break

        parameters -= learning_rate * gradient

        loss = objective(parameters)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Gradient Descent diverged."
            )

        loss_history.append(float(loss))

        iterations = iteration + 1

    return optimizer_result(
        parameters,
        iterations,
        loss_history,
        gradient_function,
        tolerance
    )


# ============================================================
# 7. GRADIENT DESCENT WITH MOMENTUM
# ============================================================

def run_momentum(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.05,
    beta: float = 0.9,
    max_iterations: int = 5000,
    tolerance: float = 1e-6
) -> dict:

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_learning_rate(
        learning_rate
    )

    velocity = np.zeros_like(parameters)

    loss_history = [objective(parameters)]

    iterations = 0

    for iteration in range(max_iterations):

        gradient = gradient_function(parameters)

        if np.linalg.norm(gradient) <= tolerance:
            break

        # Momentum accumulation.
        velocity = beta * velocity + gradient

        parameters -= learning_rate * velocity

        loss = objective(parameters)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Momentum optimization diverged."
            )

        loss_history.append(float(loss))

        iterations = iteration + 1

    return optimizer_result(
        parameters,
        iterations,
        loss_history,
        gradient_function,
        tolerance
    )


# ============================================================
# 8. ADAGRAD
# ============================================================

def run_adagrad(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.5,
    epsilon: float = 1e-8,
    max_iterations: int = 50000,
    tolerance: float = 1e-6
) -> dict:

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_learning_rate(
        learning_rate
    )

    accumulated_squared_gradients = np.zeros_like(
        parameters
    )

    loss_history = [objective(parameters)]

    iterations = 0

    for iteration in range(max_iterations):

        gradient = gradient_function(parameters)

        if np.linalg.norm(gradient) <= tolerance:
            break

        accumulated_squared_gradients += gradient**2

        adjusted_gradient = (
            gradient
            / (
                np.sqrt(accumulated_squared_gradients)
                + epsilon
            )
        )

        parameters -= learning_rate * adjusted_gradient

        loss = objective(parameters)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "AdaGrad optimization diverged."
            )

        loss_history.append(float(loss))

        iterations = iteration + 1

    return optimizer_result(
        parameters,
        iterations,
        loss_history,
        gradient_function,
        tolerance
    )


# ============================================================
# 9. RMSPROP
# ============================================================

def run_rmsprop(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.05,
    beta: float = 0.9,
    epsilon: float = 1e-8,
    max_iterations: int = 20000,
    tolerance: float = 1e-6
) -> dict:

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_learning_rate(
        learning_rate
    )

    squared_gradient_average = np.zeros_like(
        parameters
    )

    loss_history = [objective(parameters)]

    iterations = 0

    for iteration in range(max_iterations):

        gradient = gradient_function(parameters)

        if np.linalg.norm(gradient) <= tolerance:
            break

        squared_gradient_average = (
            beta * squared_gradient_average
            + (1 - beta) * gradient**2
        )

        adjusted_gradient = (
            gradient
            / (
                np.sqrt(squared_gradient_average)
                + epsilon
            )
        )

        parameters -= learning_rate * adjusted_gradient

        loss = objective(parameters)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "RMSProp optimization diverged."
            )

        loss_history.append(float(loss))

        iterations = iteration + 1

    return optimizer_result(
        parameters,
        iterations,
        loss_history,
        gradient_function,
        tolerance
    )


# ============================================================
# 10. ADAM
# ============================================================

def run_adam(
    objective,
    gradient_function,
    initial_parameters: np.ndarray,
    learning_rate: float = 0.1,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
    max_iterations: int = 10000,
    tolerance: float = 1e-6
) -> dict:

    parameters = validate_parameters(
        initial_parameters
    ).copy()

    learning_rate = validate_learning_rate(
        learning_rate
    )

    first_moment = np.zeros_like(parameters)

    second_moment = np.zeros_like(parameters)

    loss_history = [objective(parameters)]

    iterations = 0

    for iteration in range(1, max_iterations + 1):

        gradient = gradient_function(parameters)

        if np.linalg.norm(gradient) <= tolerance:
            break

        # First moment.
        first_moment = (
            beta1 * first_moment
            + (1 - beta1) * gradient
        )

        # Second moment.
        second_moment = (
            beta2 * second_moment
            + (1 - beta2) * gradient**2
        )

        # Bias correction.
        corrected_first_moment = (
            first_moment
            / (1 - beta1**iteration)
        )

        corrected_second_moment = (
            second_moment
            / (1 - beta2**iteration)
        )

        # Parameter update.
        parameters -= (
            learning_rate
            * corrected_first_moment
            / (
                np.sqrt(corrected_second_moment)
                + epsilon
            )
        )

        loss = objective(parameters)

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Adam optimization diverged."
            )

        loss_history.append(float(loss))

        iterations = iteration

    return optimizer_result(
        parameters,
        iterations,
        loss_history,
        gradient_function,
        tolerance
    )


# ============================================================
# 11. DEMONSTRATE LEARNING RATE SCHEDULES
# ============================================================

def demonstrate_schedules() -> None:

    print("\n[1] LEARNING RATE SCHEDULES")

    iterations = [
        0,
        100,
        200,
        300,
        500
    ]

    print(
        "\nIteration | Step Decay | Exponential | Cosine Decay"
    )

    for iteration in iterations:

        step = step_decay(
            0.1,
            iteration,
            drop_every=100,
            factor=0.5
        )

        exponential = exponential_decay(
            0.1,
            iteration,
            decay_rate=0.005
        )

        cosine = cosine_decay(
            0.1,
            iteration,
            total_iterations=500
        )

        print(
            f"{iteration:9d} | "
            f"{step:10.6f} | "
            f"{exponential:11.6f} | "
            f"{cosine:12.6f}"
        )


# ============================================================
# 12. COMPARE OPTIMIZERS
# ============================================================

def demonstrate_optimizer_comparison() -> None:

    print("\n[2] OPTIMIZER COMPARISON")

    initial_parameters = np.array([
        -4.0,
        4.0
    ])

    objective = objective_function

    gradient = objective_gradient

    optimizers = {
        "Gradient Descent": run_gradient_descent(
            objective,
            gradient,
            initial_parameters,
            learning_rate=0.08
        ),

        "Momentum": run_momentum(
            objective,
            gradient,
            initial_parameters,
            learning_rate=0.05,
            beta=0.9
        ),

        "AdaGrad": run_adagrad(
            objective,
            gradient,
            initial_parameters,
            learning_rate=0.5
        ),

        "RMSProp": run_rmsprop(
            objective,
            gradient,
            initial_parameters,
            learning_rate=0.05,
            beta=0.9
        ),

        "Adam": run_adam(
            objective,
            gradient,
            initial_parameters,
            learning_rate=0.1,
            beta1=0.9,
            beta2=0.999
        )
    }

    print("\nKnown optimum: [3, -2]")

    print("\nOptimizer results:")

    for name, result in optimizers.items():

        print(f"\n{name}")

        print(
            "Parameters:",
            result["parameters"]
        )

        print(
            "Final loss:",
            f"{result['loss']:.12e}"
        )

        print(
            "Iterations:",
            result["iterations"]
        )

        print(
            "Gradient norm:",
            f"{result['gradient_norm']:.12e}"
        )

        print(
            "Converged:",
            result["converged"]
        )

    return optimizers


# ============================================================
# 13. MAIN
# ============================================================

def main() -> None:

    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("CALCULUS - LESSON 07")
    print("LEARNING RATE SCHEDULING AND ADAPTIVE OPTIMIZERS")
    print("=" * 70)

    demonstrate_schedules()

    results = demonstrate_optimizer_comparison()

    # ========================================================
    # FINAL SELF-CHECKS
    # ========================================================

    expected_parameters = np.array([
        3.0,
        -2.0
    ])

    # All five methods should approach the known minimum.
    for name, result in results.items():

        assert np.allclose(
            result["parameters"],
            expected_parameters,
            atol=1e-5
        ), f"{name} failed to approach the optimum."

        assert result["loss"] < 1e-9, (
            f"{name} did not reach the required loss."
        )

        assert result["converged"], (
            f"{name} did not satisfy convergence tolerance."
        )

    # Schedule checks.
    assert np.isclose(
        step_decay(0.1, 100),
        0.05
    )

    assert np.isclose(
        exponential_decay(0.1, 0),
        0.1
    )

    assert np.isclose(
        cosine_decay(0.1, 500, 500),
        0.0,
        atol=1e-12
    )

    # Learning rates remain positive or zero.
    assert step_decay(0.1, 200) > 0
    assert exponential_decay(0.1, 200) > 0

    # Verify invalid learning rates.
    try:
        validate_learning_rate(0)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Zero learning rate should raise ValueError."
        )

    print("\n" + "=" * 70)
    print("ALL OPTIMIZER AND LEARNING RATE CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
