"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 05

NORMAL, UNIFORM AND EXPONENTIAL DISTRIBUTIONS

Topics:
1. Normal Distribution
2. PDF and CDF
3. Z-score
4. Empirical Rule
5. Uniform Distribution
6. Exponential Distribution
7. Memorylessness
8. NumPy Simulation
9. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_finite(value: float, name: str) -> float:

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


def validate_positive(value: float, name: str) -> float:

    value = validate_finite(value, name)

    if value <= 0:
        raise ValueError(f"{name} must be positive.")

    return value


# ============================================================
# 2. NORMAL DISTRIBUTION
# ============================================================

def normal_pdf(
    x: float,
    mean: float = 0.0,
    standard_deviation: float = 1.0
) -> float:
    """
    Normal distribution PDF.

    X ~ N(mean, standard_deviation^2)
    """

    x = validate_finite(x, "x")
    mean = validate_finite(mean, "mean")

    sigma = validate_positive(
        standard_deviation,
        "standard_deviation"
    )

    coefficient = (
        1.0 / (sigma * math.sqrt(2.0 * math.pi))
    )

    exponent = -0.5 * ((x - mean) / sigma) ** 2

    return coefficient * math.exp(exponent)


def normal_cdf(
    x: float,
    mean: float = 0.0,
    standard_deviation: float = 1.0
) -> float:
    """
    Normal distribution CDF.

    Uses the error function to calculate the Gaussian CDF.
    """

    x = validate_finite(x, "x")
    mean = validate_finite(mean, "mean")

    sigma = validate_positive(
        standard_deviation,
        "standard_deviation"
    )

    z = (x - mean) / (sigma * math.sqrt(2.0))

    return 0.5 * (1.0 + math.erf(z))


def normal_interval_probability(
    lower: float,
    upper: float,
    mean: float = 0.0,
    standard_deviation: float = 1.0
) -> float:
    """Calculate P(lower <= X <= upper)."""

    lower = validate_finite(lower, "lower")
    upper = validate_finite(upper, "upper")

    if lower > upper:
        raise ValueError(
            "lower cannot be greater than upper."
        )

    return (
        normal_cdf(upper, mean, standard_deviation)
        - normal_cdf(lower, mean, standard_deviation)
    )


def z_score(
    x: float,
    mean: float,
    standard_deviation: float
) -> float:
    """Standardize an observation."""

    x = validate_finite(x, "x")
    mean = validate_finite(mean, "mean")

    sigma = validate_positive(
        standard_deviation,
        "standard_deviation"
    )

    return (x - mean) / sigma


# ============================================================
# 3. UNIFORM DISTRIBUTION
# ============================================================

def validate_uniform_bounds(
    lower: float,
    upper: float
) -> tuple[float, float]:

    lower = validate_finite(lower, "lower")
    upper = validate_finite(upper, "upper")

    if lower >= upper:
        raise ValueError(
            "lower must be smaller than upper."
        )

    return lower, upper


def uniform_pdf(
    x: float,
    lower: float,
    upper: float
) -> float:
    """Continuous Uniform distribution PDF."""

    x = validate_finite(x, "x")

    lower, upper = validate_uniform_bounds(
        lower,
        upper
    )

    if lower <= x <= upper:
        return 1.0 / (upper - lower)

    return 0.0


def uniform_cdf(
    x: float,
    lower: float,
    upper: float
) -> float:
    """Continuous Uniform distribution CDF."""

    x = validate_finite(x, "x")

    lower, upper = validate_uniform_bounds(
        lower,
        upper
    )

    if x < lower:
        return 0.0

    if x >= upper:
        return 1.0

    return (x - lower) / (upper - lower)


def uniform_interval_probability(
    interval_lower: float,
    interval_upper: float,
    lower: float,
    upper: float
) -> float:
    """Calculate probability over a uniform interval."""

    a = validate_finite(interval_lower, "interval_lower")
    b = validate_finite(interval_upper, "interval_upper")

    lower, upper = validate_uniform_bounds(
        lower,
        upper
    )

    if a > b:
        raise ValueError(
            "interval_lower cannot exceed interval_upper."
        )

    a = max(a, lower)
    b = min(b, upper)

    if a >= b:
        return 0.0

    return (b - a) / (upper - lower)


def uniform_mean(lower: float, upper: float) -> float:

    lower, upper = validate_uniform_bounds(
        lower,
        upper
    )

    return (lower + upper) / 2.0


def uniform_variance(lower: float, upper: float) -> float:

    lower, upper = validate_uniform_bounds(
        lower,
        upper
    )

    return (upper - lower) ** 2 / 12.0


# ============================================================
# 4. EXPONENTIAL DISTRIBUTION
# ============================================================

def validate_rate(rate: float) -> float:

    return validate_positive(rate, "rate")


def exponential_pdf(
    x: float,
    rate: float
) -> float:
    """Exponential distribution PDF."""

    x = validate_finite(x, "x")
    rate = validate_rate(rate)

    if x < 0:
        return 0.0

    return rate * math.exp(-rate * x)


def exponential_cdf(
    x: float,
    rate: float
) -> float:
    """Exponential distribution CDF."""

    x = validate_finite(x, "x")
    rate = validate_rate(rate)

    if x < 0:
        return 0.0

    return 1.0 - math.exp(-rate * x)


def exponential_survival(
    x: float,
    rate: float
) -> float:
    """Calculate P(X > x)."""

    x = validate_finite(x, "x")
    rate = validate_rate(rate)

    if x < 0:
        return 1.0

    return math.exp(-rate * x)


def exponential_mean(rate: float) -> float:

    rate = validate_rate(rate)

    return 1.0 / rate


def exponential_variance(rate: float) -> float:

    rate = validate_rate(rate)

    return 1.0 / (rate ** 2)


# ============================================================
# 5. NORMAL DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_normal_distribution():

    mean = 5.0
    sigma = 2.0

    observation = 9.0

    z = z_score(
        observation,
        mean,
        sigma
    )

    probability_within_one_sigma = normal_interval_probability(
        mean - sigma,
        mean + sigma,
        mean,
        sigma
    )

    probability_within_two_sigma = normal_interval_probability(
        mean - 2 * sigma,
        mean + 2 * sigma,
        mean,
        sigma
    )

    probability_within_three_sigma = normal_interval_probability(
        mean - 3 * sigma,
        mean + 3 * sigma,
        mean,
        sigma
    )

    print("\n[1] NORMAL DISTRIBUTION")

    print(f"Mean: {mean}")
    print(f"Standard deviation: {sigma}")
    print(f"Variance: {sigma**2}")

    print(
        f"PDF at x={mean}: "
        f"{normal_pdf(mean, mean, sigma):.8f}"
    )

    print(
        f"CDF at x={mean}: "
        f"{normal_cdf(mean, mean, sigma):.8f}"
    )

    print(
        f"Observation: {observation}"
    )

    print(f"Z-score: {z:.6f}")

    print(
        f"Probability within 1 sigma: "
        f"{probability_within_one_sigma:.6f}"
    )

    print(
        f"Probability within 2 sigma: "
        f"{probability_within_two_sigma:.6f}"
    )

    print(
        f"Probability within 3 sigma: "
        f"{probability_within_three_sigma:.6f}"
    )

    assert np.isclose(
        z,
        2.0
    )

    assert np.isclose(
        normal_cdf(mean, mean, sigma),
        0.5
    )

    assert np.isclose(
        probability_within_one_sigma,
        0.6826894921,
        atol=1e-8
    )

    assert np.isclose(
        probability_within_two_sigma,
        0.9544997361,
        atol=1e-8
    )

    assert np.isclose(
        probability_within_three_sigma,
        0.9973002039,
        atol=1e-8
    )


# ============================================================
# 6. UNIFORM DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_uniform_distribution():

    lower = 2.0
    upper = 8.0
    point = 5.0

    mean = uniform_mean(lower, upper)

    var = uniform_variance(lower, upper)

    interval_probability = uniform_interval_probability(
        3.0,
        6.0,
        lower,
        upper
    )

    print("\n[2] UNIFORM DISTRIBUTION")

    print(f"Distribution: Uniform({lower}, {upper})")

    print(f"Mean: {mean:.6f}")

    print(f"Variance: {var:.6f}")

    print(
        f"PDF at x={point}: "
        f"{uniform_pdf(point, lower, upper):.6f}"
    )

    print(
        f"CDF at x={point}: "
        f"{uniform_cdf(point, lower, upper):.6f}"
    )

    print(
        f"P(3 <= X <= 6): "
        f"{interval_probability:.6f}"
    )

    assert np.isclose(mean, 5.0)

    assert np.isclose(var, 3.0)

    assert np.isclose(
        uniform_pdf(5.0, lower, upper),
        1.0 / 6.0
    )

    assert np.isclose(
        uniform_cdf(5.0, lower, upper),
        0.5
    )

    assert np.isclose(interval_probability, 0.5)


# ============================================================
# 7. EXPONENTIAL DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_exponential_distribution():

    rate = 0.5
    point = 2.0

    mean = exponential_mean(rate)

    var = exponential_variance(rate)

    probability_after_point = exponential_survival(
        point,
        rate
    )

    print("\n[3] EXPONENTIAL DISTRIBUTION")

    print(f"Rate lambda: {rate}")

    print(f"Mean waiting time: {mean:.6f}")

    print(f"Variance: {var:.6f}")

    print(
        f"PDF at x={point}: "
        f"{exponential_pdf(point, rate):.8f}"
    )

    print(
        f"CDF at x={point}: "
        f"{exponential_cdf(point, rate):.8f}"
    )

    print(
        f"P(X > {point}): "
        f"{probability_after_point:.8f}"
    )

    print(
        f"P(X > 4 | X > 2): "
        f"{exponential_survival(4.0, rate) / exponential_survival(2.0, rate):.8f}"
    )

    assert np.isclose(mean, 2.0)

    assert np.isclose(var, 4.0)

    assert np.isclose(
        exponential_cdf(point, rate),
        0.6321205588,
        atol=1e-8
    )

    assert np.isclose(
        probability_after_point,
        math.exp(-1.0)
    )

    # Memorylessness:
    # P(X > s+t | X > s) = P(X > t)

    left_side = (
        exponential_survival(4.0, rate)
        / exponential_survival(2.0, rate)
    )

    right_side = exponential_survival(2.0, rate)

    assert np.isclose(left_side, right_side)


# ============================================================
# 8. NUMPY SIMULATION
# ============================================================

def demonstrate_numpy_simulation():

    rng = np.random.default_rng(seed=42)

    number_of_trials = 200_000

    # Normal distribution

    normal_samples = rng.normal(
        loc=5.0,
        scale=2.0,
        size=number_of_trials
    )

    # Uniform distribution

    uniform_samples = rng.uniform(
        low=2.0,
        high=8.0,
        size=number_of_trials
    )

    # Exponential distribution
    # NumPy scale = 1 / rate

    exponential_samples = rng.exponential(
        scale=2.0,
        size=number_of_trials
    )

    print("\n[4] NUMPY SIMULATION")

    print(f"Number of samples: {number_of_trials:,}")

    distributions = [

        (
            "NORMAL",
            normal_samples,
            5.0,
            4.0,
            0.03,
            0.08
        ),

        (
            "UNIFORM",
            uniform_samples,
            5.0,
            3.0,
            0.02,
            0.05
        ),

        (
            "EXPONENTIAL",
            exponential_samples,
            2.0,
            4.0,
            0.03,
            0.15
        )

    ]

    for (
        name,
        samples,
        theoretical_mean,
        theoretical_variance,
        mean_tolerance,
        variance_tolerance
    ) in distributions:

        empirical_mean = float(np.mean(samples))

        empirical_variance = float(np.var(samples))

        print(f"\n{name}:")

        print(
            f"Theoretical mean: {theoretical_mean:.6f}"
        )

        print(
            f"Empirical mean:   {empirical_mean:.6f}"
        )

        print(
            f"Theoretical variance: {theoretical_variance:.6f}"
        )

        print(
            f"Empirical variance:   {empirical_variance:.6f}"
        )

        assert abs(
            empirical_mean - theoretical_mean
        ) < mean_tolerance

        assert abs(
            empirical_variance - theoretical_variance
        ) < variance_tolerance


# ============================================================
# 9. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "Zero normal standard deviation",
            lambda: normal_pdf(0, 0, 0)
        ),

        (
            "Reversed normal interval",
            lambda: normal_interval_probability(5, 2, 0, 1)
        ),

        (
            "Invalid uniform bounds",
            lambda: uniform_pdf(2, 5, 5)
        ),

        (
            "Invalid exponential rate",
            lambda: exponential_pdf(1, 0)
        ),

        (
            "Negative exponential rate",
            lambda: exponential_cdf(1, -2)
        ),

        (
            "Non-finite normal input",
            lambda: normal_pdf(float("nan"), 0, 1)
        )

    ]

    print("\n[5] INPUT VALIDATION")

    for description, operation in invalid_cases:

        try:
            operation()

        except ValueError:
            print(
                f"{description}: correctly rejected."
            )

        else:
            raise AssertionError(
                f"Invalid input was not rejected: {description}"
            )


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 05")

    print("NORMAL, UNIFORM AND EXPONENTIAL DISTRIBUTIONS")

    print("=" * 70)

    demonstrate_normal_distribution()

    demonstrate_uniform_distribution()

    demonstrate_exponential_distribution()

    demonstrate_numpy_simulation()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL NORMAL, UNIFORM AND EXPONENTIAL CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

