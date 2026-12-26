"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 03

RANDOM VARIABLES AND PROBABILITY DISTRIBUTIONS

Topics:
1. Random Variables
2. Discrete Probability Distributions
3. PMF and CDF
4. Expectation
5. Variance and Standard Deviation
6. Continuous Random Variables
7. PDF and Interval Probability
8. NumPy Simulation
9. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. DISTRIBUTION VALIDATION
# ============================================================

def validate_distribution(
    support: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a finite discrete probability distribution."""

    x = np.asarray(support, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    if x.ndim != 1 or p.ndim != 1:
        raise ValueError("Support and probabilities must be 1D arrays.")

    if x.size == 0 or x.size != p.size:
        raise ValueError(
            "Support and probabilities must be non-empty and have equal lengths."
        )

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(p)):
        raise ValueError("Support and probabilities must contain finite values.")

    if np.unique(x).size != x.size:
        raise ValueError("Support values must be unique.")

    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("Probabilities must lie between 0 and 1.")

    if not np.isclose(np.sum(p), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("Probabilities must sum to 1.")

    order = np.argsort(x)

    return x[order], p[order]


# ============================================================
# 2. PROBABILITY MASS FUNCTION (PMF)
# ============================================================

def pmf(
    value: float,
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    Calculate P(X = value) for a discrete random variable.
    """

    x, p = validate_distribution(support, probabilities)

    matches = np.isclose(
        x,
        float(value),
        atol=1e-12,
        rtol=0.0
    )

    return float(np.sum(p[matches]))


# ============================================================
# 3. CUMULATIVE DISTRIBUTION FUNCTION (CDF)
# ============================================================

def discrete_cdf(
    value: float,
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    Calculate F(value) = P(X <= value).
    """

    x, p = validate_distribution(support, probabilities)

    return float(np.sum(p[x <= float(value)]))


# ============================================================
# 4. EXPECTATION
# ============================================================

def expectation(
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    Calculate E[X] for a discrete random variable.

    E[X] = sum(x * P(X=x))
    """

    x, p = validate_distribution(support, probabilities)

    return float(np.dot(x, p))


# ============================================================
# 5. VARIANCE
# ============================================================

def variance(
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    Calculate Var(X) = E[(X - E[X])^2].
    """

    x, p = validate_distribution(support, probabilities)

    mean = float(np.dot(x, p))

    return float(np.dot((x - mean) ** 2, p))


# ============================================================
# 6. UNIFORM DISTRIBUTION PDF
# ============================================================

def uniform_pdf(
    value: float,
    lower: float,
    upper: float
) -> float:
    """
    PDF of a continuous Uniform(lower, upper) distribution.
    """

    lower = float(lower)
    upper = float(upper)
    value = float(value)

    if not all(math.isfinite(v) for v in (value, lower, upper)):
        raise ValueError("Arguments must be finite.")

    if lower >= upper:
        raise ValueError("lower must be smaller than upper.")

    return (
        1.0 / (upper - lower)
        if lower <= value <= upper
        else 0.0
    )


# ============================================================
# 7. UNIFORM DISTRIBUTION CDF
# ============================================================

def uniform_cdf(
    value: float,
    lower: float,
    upper: float
) -> float:
    """
    CDF of a continuous Uniform(lower, upper) distribution.
    """

    lower = float(lower)
    upper = float(upper)
    value = float(value)

    if not all(math.isfinite(v) for v in (value, lower, upper)):
        raise ValueError("Arguments must be finite.")

    if lower >= upper:
        raise ValueError("lower must be smaller than upper.")

    if value < lower:
        return 0.0

    if value >= upper:
        return 1.0

    return (value - lower) / (upper - lower)


# ============================================================
# 8. CONTINUOUS INTERVAL PROBABILITY
# ============================================================

def uniform_interval_probability(
    interval_lower: float,
    interval_upper: float,
    distribution_lower: float,
    distribution_upper: float,
) -> float:
    """
    Calculate P(a <= X <= b) for a continuous uniform variable.
    """

    a = float(interval_lower)
    b = float(interval_upper)
    lower = float(distribution_lower)
    upper = float(distribution_upper)

    if not all(math.isfinite(v) for v in (a, b, lower, upper)):
        raise ValueError("All interval bounds must be finite.")

    if lower >= upper:
        raise ValueError(
            "Distribution lower bound must be smaller than upper bound."
        )

    if a > b:
        raise ValueError(
            "Interval lower bound cannot exceed upper bound."
        )

    clipped_a = max(a, lower)
    clipped_b = min(b, upper)

    if clipped_a >= clipped_b:
        return 0.0

    return (clipped_b - clipped_a) / (upper - lower)


# ============================================================
# 9. RANDOM VARIABLE — TWO COIN TOSSES
# ============================================================

def demonstrate_random_variable_from_coin_tosses():

    outcomes = [
        ("H", "H"),
        ("H", "T"),
        ("T", "H"),
        ("T", "T")
    ]

    random_variable = {
        outcome: outcome.count("H")
        for outcome in outcomes
    }

    support = np.array([0, 1, 2], dtype=float)

    probabilities = np.array([
        0.25,
        0.50,
        0.25
    ])

    print("\n[1] RANDOM VARIABLE — TWO COIN TOSSES")

    print("Sample space:", outcomes)

    print("Random variable X = number of Heads")

    for outcome, value in random_variable.items():

        print(f"  Outcome {outcome} -> X = {value}")

    print("\nDistribution of X:")

    for value, probability in zip(support, probabilities):

        print(
            f"  P(X = {int(value)}) = {probability:.2f}"
        )

    assert sorted(random_variable.values()) == [0, 1, 1, 2]

    assert np.isclose(np.sum(probabilities), 1.0)


# ============================================================
# 10. PMF AND CDF DEMONSTRATION
# ============================================================

def demonstrate_discrete_pmf_cdf():

    support = np.array([0, 1, 2, 3], dtype=float)

    probabilities = np.array([
        0.10,
        0.20,
        0.40,
        0.30
    ])

    print("\n[2] DISCRETE DISTRIBUTION — PMF AND CDF")

    print("   x       PMF P(X=x)       CDF P(X<=x)")

    for value in support:

        print(
            f"  {int(value):>2}          "
            f"{pmf(value, support, probabilities):.2f}              "
            f"{discrete_cdf(value, support, probabilities):.2f}"
        )

    print(
        f"\nP(X = 2): {pmf(2, support, probabilities):.2f}"
    )

    print(
        f"P(X <= 2): {discrete_cdf(2, support, probabilities):.2f}"
    )

    print(
        f"P(X > 2): {1.0 - discrete_cdf(2, support, probabilities):.2f}"
    )

    assert np.isclose(pmf(2, support, probabilities), 0.40)

    assert np.isclose(
        discrete_cdf(2, support, probabilities),
        0.70
    )

    assert np.isclose(
        discrete_cdf(3, support, probabilities),
        1.0
    )


# ============================================================
# 11. EXPECTATION AND VARIANCE DEMONSTRATION
# ============================================================

def demonstrate_expectation_and_variance():

    support = np.array([0, 1, 2, 3], dtype=float)

    probabilities = np.array([
        0.10,
        0.20,
        0.40,
        0.30
    ])

    mean = expectation(support, probabilities)

    var = variance(support, probabilities)

    standard_deviation = math.sqrt(var)

    second_moment = float(
        np.dot(support ** 2, probabilities)
    )

    # Two-coin example

    coin_support = np.array([0, 1, 2], dtype=float)

    coin_probabilities = np.array([
        0.25,
        0.50,
        0.25
    ])

    print("\n[3] EXPECTATION, VARIANCE AND STANDARD DEVIATION")

    print(f"E[X] = {mean:.4f}")

    print(f"E[X^2] = {second_moment:.4f}")

    print(f"Var(X) = {var:.4f}")

    print(f"Standard deviation = {standard_deviation:.4f}")

    print("\nTwo-coin random variable:")

    print(
        f"E[X] = {expectation(coin_support, coin_probabilities):.4f}"
    )

    print(
        f"Var(X) = {variance(coin_support, coin_probabilities):.4f}"
    )

    assert np.isclose(mean, 1.9)

    assert np.isclose(second_moment, 4.5)

    assert np.isclose(var, 0.89)

    assert np.isclose(
        variance(coin_support, coin_probabilities),
        0.5
    )


# ============================================================
# 12. CONTINUOUS UNIFORM DISTRIBUTION
# ============================================================

def demonstrate_continuous_uniform_distribution():

    lower = 0.0
    upper = 1.0

    point = 0.4

    interval_probability = uniform_interval_probability(
        0.2,
        0.7,
        lower,
        upper
    )

    print("\n[4] CONTINUOUS RANDOM VARIABLE — UNIFORM(0, 1)")

    print(
        f"PDF at x={point}: "
        f"{uniform_pdf(point, lower, upper):.4f}"
    )

    print(
        f"CDF at x={point}: "
        f"{uniform_cdf(point, lower, upper):.4f}"
    )

    print(
        f"P(0.2 <= X <= 0.7): {interval_probability:.4f}"
    )

    print(
        "P(X = 0.5): 0.0000 "
        "(for a continuous random variable)"
    )

    assert np.isclose(
        uniform_pdf(point, lower, upper),
        1.0
    )

    assert np.isclose(
        uniform_cdf(point, lower, upper),
        0.4
    )

    assert np.isclose(interval_probability, 0.5)


# ============================================================
# 13. NUMPY SIMULATION
# ============================================================

def demonstrate_numpy_simulation():

    rng = np.random.default_rng(seed=42)

    support = np.array([0, 1, 2, 3])

    probabilities = np.array([
        0.10,
        0.20,
        0.40,
        0.30
    ])

    number_of_trials = 200_000

    samples = rng.choice(
        support,
        size=number_of_trials,
        p=probabilities
    )

    empirical_mean = float(np.mean(samples))

    empirical_variance = float(np.var(samples))

    theoretical_mean = expectation(
        support,
        probabilities
    )

    theoretical_variance = variance(
        support,
        probabilities
    )

    values, counts = np.unique(
        samples,
        return_counts=True
    )

    empirical_probabilities = counts / number_of_trials

    print("\n[5] NUMPY SIMULATION — EMPIRICAL VS THEORETICAL")

    print(f"Number of trials: {number_of_trials:,}")

    print("Value | Theoretical PMF | Empirical frequency")

    for value, empirical_probability in zip(
        values,
        empirical_probabilities
    ):

        theoretical_probability = pmf(
            value,
            support,
            probabilities
        )

        print(
            f"  {value}   |      {theoretical_probability:.4f}      |"
            f"       {empirical_probability:.4f}"
        )

    print(f"\nTheoretical mean: {theoretical_mean:.6f}")

    print(f"Empirical mean:   {empirical_mean:.6f}")

    print(
        f"Theoretical variance: {theoretical_variance:.6f}"
    )

    print(
        f"Empirical variance:   {empirical_variance:.6f}"
    )

    assert abs(empirical_mean - theoretical_mean) < 0.02

    assert abs(
        empirical_variance - theoretical_variance
    ) < 0.03

    assert np.all(
        np.abs(empirical_probabilities - probabilities) < 0.01
    )


# ============================================================
# 14. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "Probabilities do not sum to 1",
            lambda: validate_distribution(
                np.array([0, 1]),
                np.array([0.4, 0.4])
            )
        ),

        (
            "Negative probability",
            lambda: validate_distribution(
                np.array([0, 1]),
                np.array([1.1, -0.1])
            )
        ),

        (
            "Duplicate support values",
            lambda: validate_distribution(
                np.array([1, 1]),
                np.array([0.5, 0.5])
            )
        ),

        (
            "Invalid uniform interval",
            lambda: uniform_pdf(0.5, 1.0, 1.0)
        ),

        (
            "Reversed probability interval",
            lambda: uniform_interval_probability(
                0.8, 0.2, 0.0, 1.0
            )
        )

    ]

    print("\n[6] INPUT VALIDATION")

    for description, operation in invalid_cases:

        try:

            operation()

        except ValueError:

            print(f"{description}: correctly rejected.")

        else:

            raise AssertionError(
                f"Invalid input was not rejected: {description}"
            )


# ============================================================
# 15. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 03")

    print("RANDOM VARIABLES AND PROBABILITY DISTRIBUTIONS")

    print("=" * 70)

    demonstrate_random_variable_from_coin_tosses()

    demonstrate_discrete_pmf_cdf()

    demonstrate_expectation_and_variance()

    demonstrate_continuous_uniform_distribution()

    demonstrate_numpy_simulation()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print("ALL RANDOM VARIABLES AND DISTRIBUTION CHECKS PASSED!")

    print("=" * 70)


if __name__ == "__main__":
    main()

