"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 04

BERNOULLI, BINOMIAL AND POISSON DISTRIBUTIONS

Topics:
1. Bernoulli Distribution
2. Binomial Distribution
3. Poisson Distribution
4. PMF and CDF
5. Mean and Variance
6. Binomial-Poisson Approximation
7. NumPy Simulation
8. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_probability(
    probability: float,
    name: str = "probability"
) -> float:

    probability = float(probability)

    if not math.isfinite(probability):
        raise ValueError(f"{name} must be finite.")

    if not 0.0 <= probability <= 1.0:
        raise ValueError(
            f"{name} must lie between 0 and 1."
        )

    return probability


def validate_nonnegative_rate(
    rate: float,
    name: str = "rate"
) -> float:

    rate = float(rate)

    if not math.isfinite(rate) or rate < 0:
        raise ValueError(
            f"{name} must be finite and non-negative."
        )

    return rate


def validate_integer(
    value: int,
    name: str = "value"
) -> int:

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer.")  # noqa: TRY004

    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")  # noqa: TRY004

    return int(value)


# ============================================================
# 2. BERNOULLI DISTRIBUTION
# ============================================================

def bernoulli_pmf(k: int, p: float) -> float:
    """
    Calculate Bernoulli PMF.

    P(X=1) = p
    P(X=0) = 1-p
    """

    k = validate_integer(k, "k")
    p = validate_probability(p, "p")

    if k == 0:
        return 1.0 - p

    if k == 1:
        return p

    return 0.0


def bernoulli_cdf(k: int, p: float) -> float:
    """Calculate Bernoulli CDF: P(X <= k)."""

    k = validate_integer(k, "k")
    p = validate_probability(p, "p")

    if k < 0:
        return 0.0

    if k == 0:
        return 1.0 - p

    return 1.0


def bernoulli_mean(p: float) -> float:
    p = validate_probability(p, "p")
    return p


def bernoulli_variance(p: float) -> float:
    p = validate_probability(p, "p")
    return p * (1.0 - p)


# ============================================================
# 3. BINOMIAL DISTRIBUTION
# ============================================================

def binomial_pmf(k: int, n: int, p: float) -> float:
    """
    Calculate Binomial PMF.

    P(X=k) = C(n,k) * p^k * (1-p)^(n-k)
    """

    k = validate_integer(k, "k")
    n = validate_integer(n, "n")
    p = validate_probability(p, "p")

    if n < 0:
        raise ValueError("n must be non-negative.")

    if k < 0 or k > n:
        return 0.0

    combinations = math.comb(n, k)

    return (
        combinations
        * (p ** k)
        * ((1.0 - p) ** (n - k))
    )


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Calculate P(X <= k)."""

    k = validate_integer(k, "k")
    n = validate_integer(n, "n")
    p = validate_probability(p, "p")

    if n < 0:
        raise ValueError("n must be non-negative.")

    if k < 0:
        return 0.0

    if k >= n:
        return 1.0

    return float(
        sum(
            binomial_pmf(i, n, p)
            for i in range(k + 1)
        )
    )


def binomial_mean(n: int, p: float) -> float:
    n = validate_integer(n, "n")
    p = validate_probability(p, "p")

    if n < 0:
        raise ValueError("n must be non-negative.")

    return n * p


def binomial_variance(n: int, p: float) -> float:
    n = validate_integer(n, "n")
    p = validate_probability(p, "p")

    if n < 0:
        raise ValueError("n must be non-negative.")

    return n * p * (1.0 - p)


# ============================================================
# 4. POISSON DISTRIBUTION
# ============================================================

def poisson_pmf(k: int, rate: float) -> float:
    """
    Calculate Poisson PMF.

    P(X=k) = exp(-lambda) * lambda^k / k!
    """

    k = validate_integer(k, "k")
    rate = validate_nonnegative_rate(rate, "rate")

    if k < 0:
        return 0.0

    if rate == 0.0:
        return 1.0 if k == 0 else 0.0

    return (
        math.exp(-rate)
        * (rate ** k)
        / math.factorial(k)
    )


def poisson_cdf(k: int, rate: float) -> float:
    """Calculate Poisson CDF: P(X <= k)."""

    k = validate_integer(k, "k")
    rate = validate_nonnegative_rate(rate, "rate")

    if k < 0:
        return 0.0

    return float(
        sum(
            poisson_pmf(i, rate)
            for i in range(k + 1)
        )
    )


def poisson_mean(rate: float) -> float:
    rate = validate_nonnegative_rate(rate, "rate")
    return rate


def poisson_variance(rate: float) -> float:
    rate = validate_nonnegative_rate(rate, "rate")
    return rate


# ============================================================
# 5. BERNOULLI DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_bernoulli():

    p = 0.7

    print("\n[1] BERNOULLI DISTRIBUTION")

    print("Example: A customer purchases a product.")

    print(f"Success probability: {p:.4f}")
    print(f"Failure probability: {1-p:.4f}")

    print(f"P(X=0): {bernoulli_pmf(0, p):.6f}")
    print(f"P(X=1): {bernoulli_pmf(1, p):.6f}")

    print(f"P(X<=0): {bernoulli_cdf(0, p):.6f}")
    print(f"P(X<=1): {bernoulli_cdf(1, p):.6f}")

    print(f"Mean: {bernoulli_mean(p):.6f}")

    print(f"Variance: {bernoulli_variance(p):.6f}")

    assert np.isclose(bernoulli_pmf(0, p), 0.3)

    assert np.isclose(bernoulli_pmf(1, p), 0.7)

    assert np.isclose(bernoulli_mean(p), 0.7)

    assert np.isclose(bernoulli_variance(p), 0.21)

    assert np.isclose(
        bernoulli_pmf(0, p) + bernoulli_pmf(1, p),
        1.0
    )


# ============================================================
# 6. BINOMIAL DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_binomial():

    n = 10
    p = 0.3

    print("\n[2] BINOMIAL DISTRIBUTION")

    print(f"Number of trials: {n}")
    print(f"Success probability: {p}")

    print("\nProbability distribution:")

    total_probability = 0.0

    for k in range(n + 1):

        probability = binomial_pmf(k, n, p)

        total_probability += probability

        print(
            f"P(X={k:2d}) = {probability:.8f}"
        )

    print(
        f"\nSum of all probabilities: {total_probability:.10f}"
    )

    print(
        f"P(X=3): {binomial_pmf(3, n, p):.8f}"
    )

    print(
        f"P(X<=3): {binomial_cdf(3, n, p):.8f}"
    )

    print(
        f"P(X>=4): {1-binomial_cdf(3, n, p):.8f}"
    )

    print(f"\nTheoretical mean: {binomial_mean(n, p):.6f}")

    print(
        f"Theoretical variance: {binomial_variance(n, p):.6f}"
    )

    assert np.isclose(total_probability, 1.0)

    assert np.isclose(binomial_mean(n, p), 3.0)

    assert np.isclose(binomial_variance(n, p), 2.1)

    assert np.isclose(
        binomial_cdf(n, n, p),
        1.0
    )


# ============================================================
# 7. POISSON DISTRIBUTION DEMONSTRATION
# ============================================================

def demonstrate_poisson():

    rate = 2.5

    print("\n[3] POISSON DISTRIBUTION")

    print(
        f"Expected events per fixed interval: {rate}"
    )

    print("\nProbability distribution:")

    cumulative_probability = 0.0

    for k in range(11):

        probability = poisson_pmf(k, rate)

        cumulative_probability += probability

        print(
            f"P(X={k:2d}) = {probability:.8f}"
        )

    print(
        f"\nP(X=3): {poisson_pmf(3, rate):.8f}"
    )

    print(
        f"P(X<=3): {poisson_cdf(3, rate):.8f}"
    )

    print(
        f"Probability captured from 0 to 10: "
        f"{cumulative_probability:.10f}"
    )

    print(f"\nTheoretical mean: {poisson_mean(rate):.6f}")

    print(
        f"Theoretical variance: {poisson_variance(rate):.6f}"
    )

    assert np.isclose(
        sum(poisson_pmf(k, rate) for k in range(31)),
        1.0,
        atol=1e-10
    )

    assert np.isclose(poisson_mean(rate), 2.5)

    assert np.isclose(poisson_variance(rate), 2.5)


# ============================================================
# 8. BINOMIAL VS POISSON APPROXIMATION
# ============================================================

def demonstrate_poisson_approximation():

    n = 100
    p = 0.02

    rate = n * p

    print("\n[4] BINOMIAL VS POISSON APPROXIMATION")

    print(f"Binomial n: {n}")
    print(f"Binomial p: {p}")
    print(f"Poisson lambda = n*p: {rate}")

    print("\n k  |  Binomial PMF  |  Poisson PMF  | Absolute Error")

    for k in range(6):

        binomial_probability = binomial_pmf(
            k, n, p
        )

        poisson_probability = poisson_pmf(
            k, rate
        )

        absolute_error = abs(
            binomial_probability - poisson_probability
        )

        print(
            f"{k:2d}  |   {binomial_probability:.8f}  "
            f"|   {poisson_probability:.8f}  "
            f"|   {absolute_error:.8f}"
        )

    print(
        "\nInterpretation: Poisson approximates Binomial "
        "when n is large and p is small, with n*p fixed."
    )


# ============================================================
# 9. NUMPY SIMULATION
# ============================================================

def demonstrate_numpy_simulation():

    rng = np.random.default_rng(seed=42)

    trials = 200_000

    print("\n[5] NUMPY SIMULATION")

    print(f"Number of simulated experiments: {trials:,}")

    # Bernoulli simulation

    bernoulli_p = 0.7

    bernoulli_samples = rng.binomial(
        n=1,
        p=bernoulli_p,
        size=trials
    )

    bernoulli_empirical_mean = float(
        np.mean(bernoulli_samples)
    )

    bernoulli_empirical_variance = float(
        np.var(bernoulli_samples)
    )

    # Binomial simulation

    binomial_n = 10
    binomial_p = 0.3

    binomial_samples = rng.binomial(
        n=binomial_n,
        p=binomial_p,
        size=trials
    )

    binomial_empirical_mean = float(
        np.mean(binomial_samples)
    )

    binomial_empirical_variance = float(
        np.var(binomial_samples)
    )

    # Poisson simulation

    rate = 2.5

    poisson_samples = rng.poisson(
        lam=rate,
        size=trials
    )

    poisson_empirical_mean = float(
        np.mean(poisson_samples)
    )

    poisson_empirical_variance = float(
        np.var(poisson_samples)
    )

    print("\nBERNOULLI:")

    print(
        f"Theoretical mean: {bernoulli_mean(bernoulli_p):.6f}"
    )

    print(
        f"Empirical mean:   {bernoulli_empirical_mean:.6f}"
    )

    print(
        f"Theoretical variance: "
        f"{bernoulli_variance(bernoulli_p):.6f}"
    )

    print(
        f"Empirical variance:   "
        f"{bernoulli_empirical_variance:.6f}"
    )

    print("\nBINOMIAL:")

    print(
        f"Theoretical mean: "
        f"{binomial_mean(binomial_n, binomial_p):.6f}"
    )

    print(
        f"Empirical mean:   {binomial_empirical_mean:.6f}"
    )

    print(
        f"Theoretical variance: "
        f"{binomial_variance(binomial_n, binomial_p):.6f}"
    )

    print(
        f"Empirical variance:   {binomial_empirical_variance:.6f}"
    )

    print("\nPOISSON:")

    print(
        f"Theoretical mean: {poisson_mean(rate):.6f}"
    )

    print(
        f"Empirical mean:   {poisson_empirical_mean:.6f}"
    )

    print(
        f"Theoretical variance: {poisson_variance(rate):.6f}"
    )

    print(
        f"Empirical variance:   {poisson_empirical_variance:.6f}"
    )

    # Numerical verification

    assert abs(
        bernoulli_empirical_mean - bernoulli_p
    ) < 0.005

    assert abs(
        bernoulli_empirical_variance
        - bernoulli_variance(bernoulli_p)
    ) < 0.005

    assert abs(
        binomial_empirical_mean
        - binomial_mean(binomial_n, binomial_p)
    ) < 0.02

    assert abs(
        binomial_empirical_variance
        - binomial_variance(binomial_n, binomial_p)
    ) < 0.03

    assert abs(
        poisson_empirical_mean - rate
    ) < 0.02

    assert abs(
        poisson_empirical_variance - rate
    ) < 0.04


# ============================================================
# 10. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "Invalid probability",
            lambda: bernoulli_pmf(1, 1.5)
        ),

        (
            "Negative Binomial trials",
            lambda: binomial_pmf(1, -5, 0.5)
        ),

        (
            "Non-integer Binomial k",
            lambda: binomial_pmf(2.5, 10, 0.5)
        ),

        (
            "Negative Poisson rate",
            lambda: poisson_pmf(2, -1.0)
        ),

        (
            "Invalid Poisson rate",
            lambda: poisson_pmf(2, float("nan"))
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
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 04")

    print("BERNOULLI, BINOMIAL AND POISSON DISTRIBUTIONS")

    print("=" * 70)

    demonstrate_bernoulli()

    demonstrate_binomial()

    demonstrate_poisson()

    demonstrate_poisson_approximation()

    demonstrate_numpy_simulation()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL BERNOULLI, BINOMIAL AND POISSON CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

