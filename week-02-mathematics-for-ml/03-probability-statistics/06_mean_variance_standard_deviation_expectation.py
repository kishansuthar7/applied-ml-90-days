"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 06

MEAN, VARIANCE, STANDARD DEVIATION AND EXPECTATION

Topics:
1. Population and Sample Mean
2. Population and Sample Variance
3. Bessel's Correction
4. Standard Deviation
5. Standard Error of Mean
6. Weighted Expectation
7. Linear Transformation
8. Outlier Influence
9. NumPy Verification
10. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_data(
    data: np.ndarray,
    minimum_size: int = 1
) -> np.ndarray:
    """Validate a finite, non-empty one-dimensional dataset."""

    values = np.asarray(data, dtype=float)

    if values.ndim != 1:
        raise ValueError("Data must be one-dimensional.")

    if values.size < minimum_size:
        raise ValueError(
            f"At least {minimum_size} observations are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("Data must contain only finite values.")

    return values


def validate_distribution(
    support: np.ndarray,
    probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a discrete probability distribution."""

    x = np.asarray(support, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    if x.ndim != 1 or p.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if x.size == 0 or x.size != p.size:
        raise ValueError(
            "Support and probabilities must have equal non-zero lengths."
        )

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(p)):
        raise ValueError("Inputs must contain finite values.")

    if np.unique(x).size != x.size:
        raise ValueError("Support values must be unique.")

    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(
            "Probabilities must lie between 0 and 1."
        )

    if not np.isclose(
        np.sum(p),
        1.0,
        atol=1e-12,
        rtol=0.0
    ):
        raise ValueError("Probabilities must sum to 1.")

    return x, p


# ============================================================
# 2. MEAN
# ============================================================

def population_mean(data: np.ndarray) -> float:
    """Mean of an entire population."""

    values = validate_data(data)

    return float(np.mean(values))


def sample_mean(data: np.ndarray) -> float:
    """Mean of a sample."""

    values = validate_data(data)

    return float(np.mean(values))


# ============================================================
# 3. POPULATION AND SAMPLE VARIANCE
# ============================================================

def population_variance(data: np.ndarray) -> float:
    """
    Population variance:

    sigma^2 = sum((x - mu)^2) / N
    """

    values = validate_data(data)

    mean = population_mean(values)

    return float(
        np.mean((values - mean) ** 2)
    )


def sample_variance(data: np.ndarray) -> float:
    """
    Sample variance:

    s^2 = sum((x - sample_mean)^2) / (n - 1)

    Uses Bessel's correction.
    """

    values = validate_data(data, minimum_size=2)

    mean = sample_mean(values)

    squared_deviations = (values - mean) ** 2

    return float(
        np.sum(squared_deviations) / (values.size - 1)
    )


# ============================================================
# 4. STANDARD DEVIATION
# ============================================================

def population_standard_deviation(
    data: np.ndarray
) -> float:
    """Population standard deviation."""

    return math.sqrt(population_variance(data))


def sample_standard_deviation(
    data: np.ndarray
) -> float:
    """Sample standard deviation."""

    return math.sqrt(sample_variance(data))


# ============================================================
# 5. STANDARD ERROR OF THE MEAN
# ============================================================

def standard_error_of_mean(data: np.ndarray) -> float:
    """
    Estimated standard error:

    SE = sample standard deviation / sqrt(n)
    """

    values = validate_data(data, minimum_size=2)

    return (
        sample_standard_deviation(values)
        / math.sqrt(values.size)
    )


def theoretical_standard_error(
    population_std: float,
    sample_size: int
) -> float:
    """Theoretical SE when population standard deviation is known."""

    population_std = float(population_std)

    if not math.isfinite(population_std) or population_std < 0:
        raise ValueError(
            "Population standard deviation must be finite and non-negative."
        )

    if (
        isinstance(sample_size, (bool, np.bool_))
        or not isinstance(sample_size, (int, np.integer))
        or sample_size <= 0
    ):
        raise ValueError(
            "Sample size must be a positive integer."
        )

    return population_std / math.sqrt(sample_size)


# ============================================================
# 6. WEIGHTED EXPECTATION AND VARIANCE
# ============================================================

def weighted_expectation(
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    E[X] = sum(x * P(X=x))
    """

    x, p = validate_distribution(
        support,
        probabilities
    )

    return float(np.dot(x, p))


def weighted_variance(
    support: np.ndarray,
    probabilities: np.ndarray
) -> float:
    """
    Var(X) = E[(X - E[X])^2]
    """

    x, p = validate_distribution(
        support,
        probabilities
    )

    mean = weighted_expectation(x, p)

    return float(
        np.dot((x - mean) ** 2, p)
    )


# ============================================================
# 7. LINEAR TRANSFORMATION CALCULATION
# ============================================================

def calculate_linear_transformation(
    data: np.ndarray,
    scale: float,
    shift: float
) -> dict:
    """
    For Y = aX + b:

    E[Y] = aE[X] + b
    Var(Y) = a^2 Var(X)
    """

    values = validate_data(data)

    scale = float(scale)
    shift = float(shift)

    if not math.isfinite(scale) or not math.isfinite(shift):
        raise ValueError(
            "Transformation parameters must be finite."
        )

    transformed = scale * values + shift

    return {
        "transformed": transformed,
        "actual_mean": population_mean(transformed),
        "expected_mean": (
            scale * population_mean(values) + shift
        ),
        "actual_variance": population_variance(transformed),
        "expected_variance": (
            scale ** 2 * population_variance(values)
        )
    }


# ============================================================
# 8. POPULATION AND SAMPLE DEMONSTRATION
# ============================================================

def demonstrate_population_and_sample():

    data = np.array(
        [12, 15, 14, 10, 18, 20, 13, 17],
        dtype=float
    )

    mean_population = population_mean(data)
    mean_sample = sample_mean(data)

    var_population = population_variance(data)
    var_sample = sample_variance(data)

    std_population = population_standard_deviation(data)
    std_sample = sample_standard_deviation(data)

    se = standard_error_of_mean(data)

    print("\n[1] POPULATION AND SAMPLE STATISTICS")

    print(f"Dataset: {data}")

    print(f"Number of observations: {len(data)}")

    print(f"Population mean: {mean_population:.6f}")
    print(f"Sample mean:     {mean_sample:.6f}")

    print(f"\nPopulation variance: {var_population:.6f}")
    print(f"Sample variance:     {var_sample:.6f}")

    print(
        f"\nPopulation standard deviation: {std_population:.6f}"
    )

    print(
        f"Sample standard deviation:     {std_sample:.6f}"
    )

    print(f"\nEstimated standard error: {se:.6f}")

    print(
        f"NumPy population variance: {np.var(data, ddof=0):.6f}"
    )

    print(
        f"NumPy sample variance:    {np.var(data, ddof=1):.6f}"
    )

    assert np.isclose(mean_population, mean_sample)

    assert np.isclose(
        var_population,
        np.var(data, ddof=0)
    )

    assert np.isclose(
        var_sample,
        np.var(data, ddof=1)
    )

    assert var_sample > var_population

    assert std_sample > 0

    assert se > 0


# ============================================================
# 9. WEIGHTED EXPECTATION DEMONSTRATION
# ============================================================

def demonstrate_weighted_expectation():

    support = np.array([0, 1, 2, 3], dtype=float)

    probabilities = np.array([
        0.10,
        0.20,
        0.40,
        0.30
    ])

    mean = weighted_expectation(
        support,
        probabilities
    )

    var = weighted_variance(
        support,
        probabilities
    )

    second_moment = float(
        np.dot(support ** 2, probabilities)
    )

    print("\n[2] WEIGHTED EXPECTATION AND VARIANCE")

    print("Discrete random variable distribution:")

    for x, p in zip(support, probabilities):

        print(f"P(X={int(x)}) = {p:.2f}")

    print(f"\nE[X]: {mean:.6f}")
    print(f"E[X^2]: {second_moment:.6f}")
    print(f"Var(X): {var:.6f}")

    print(
        f"Standard deviation: {math.sqrt(var):.6f}"
    )

    assert np.isclose(mean, 1.9)
    assert np.isclose(second_moment, 4.5)
    assert np.isclose(var, 0.89)


# ============================================================
# 10. LINEAR TRANSFORMATION DEMONSTRATION
# ============================================================

def demonstrate_linear_transformation():

    data = np.array(
        [2, 4, 6, 8, 10],
        dtype=float
    )

    scale = 3.0
    shift = 5.0

    # Call the calculation function with its distinct name.
    result = calculate_linear_transformation(
        data,
        scale,
        shift
    )

    print("\n[3] LINEAR TRANSFORMATION")

    print(f"Original data: {data}")

    print(f"Transformation: Y = {scale}X + {shift}")

    print(f"Transformed data: {result['transformed']}")

    print(
        f"Actual E[Y]: {result['actual_mean']:.6f}"
    )

    print(
        f"Expected E[Y]: {result['expected_mean']:.6f}"
    )

    print(
        f"Actual Var(Y): {result['actual_variance']:.6f}"
    )

    print(
        f"Expected Var(Y): {result['expected_variance']:.6f}"
    )

    assert np.isclose(
        result["actual_mean"],
        result["expected_mean"]
    )

    assert np.isclose(
        result["actual_variance"],
        result["expected_variance"]
    )

    assert np.isclose(result["actual_mean"], 23.0)

    assert np.isclose(result["actual_variance"], 72.0)


# ============================================================
# 11. STANDARD ERROR AND SAMPLE SIZE
# ============================================================

def demonstrate_standard_error():

    population_std = 10.0

    sample_sizes = [25, 100, 400, 1600]

    print("\n[4] STANDARD ERROR AND SAMPLE SIZE")

    print(
        f"Known population standard deviation: {population_std}"
    )

    print("\nSample size | Theoretical standard error")

    results = []

    for n in sample_sizes:

        se = theoretical_standard_error(
            population_std,
            n
        )

        results.append(se)

        print(f"{n:11d} | {se:.6f}")

    print(
        "\nAs sample size increases, standard error decreases."
    )

    assert np.all(np.diff(results) < 0)

    assert np.isclose(results[0], 2.0)
    assert np.isclose(results[1], 1.0)
    assert np.isclose(results[2], 0.5)
    assert np.isclose(results[3], 0.25)

    # Empirical verification through repeated sampling.

    rng = np.random.default_rng(seed=42)

    repeated_samples = rng.normal(
        loc=50.0,
        scale=population_std,
        size=(20_000, 25)
    )

    sample_means = np.mean(
        repeated_samples,
        axis=1
    )

    empirical_se = float(
        np.std(sample_means, ddof=1)
    )

    expected_se = theoretical_standard_error(
        population_std,
        25
    )

    print("\nRepeated sampling experiment:")

    print("Number of repeated samples: 20,000")

    print("Observations per sample: 25")

    print(f"Expected standard error: {expected_se:.6f}")

    print(f"Empirical standard error: {empirical_se:.6f}")

    assert abs(empirical_se - expected_se) < 0.06


# ============================================================
# 12. OUTLIER INFLUENCE
# ============================================================

def demonstrate_outlier_influence():

    original = np.array(
        [10, 11, 12, 13, 14],
        dtype=float
    )

    with_outlier = np.array(
        [10, 11, 12, 13, 100],
        dtype=float
    )

    original_mean = population_mean(original)

    modified_mean = population_mean(with_outlier)

    original_std = population_standard_deviation(original)

    modified_std = population_standard_deviation(with_outlier)

    print("\n[5] EFFECT OF AN OUTLIER")

    print(f"Original dataset: {original}")

    print(f"Dataset with outlier: {with_outlier}")

    print(f"\nOriginal mean: {original_mean:.6f}")

    print(f"Modified mean: {modified_mean:.6f}")

    print(
        f"\nOriginal standard deviation: {original_std:.6f}"
    )

    print(
        f"Modified standard deviation: {modified_std:.6f}"
    )

    print(
        "\nObservation: An extreme value can significantly "
        "affect the mean and standard deviation."
    )

    assert modified_mean > original_mean

    assert modified_std > original_std


# ============================================================
# 13. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "Empty dataset",
            lambda: population_mean(np.array([]))
        ),

        (
            "Two-dimensional dataset",
            lambda: population_mean(
                np.array([[1, 2], [3, 4]])
            )
        ),

        (
            "Non-finite data",
            lambda: population_mean(
                np.array([1.0, np.nan, 3.0])
            )
        ),

        (
            "Sample variance with one observation",
            lambda: sample_variance(
                np.array([5.0])
            )
        ),

        (
            "Invalid probability distribution",
            lambda: weighted_expectation(
                np.array([0, 1]),
                np.array([0.4, 0.4])
            )
        ),

        (
            "Zero sample size",
            lambda: theoretical_standard_error(
                10.0,
                0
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
# 14. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 06")

    print("MEAN, VARIANCE, STANDARD DEVIATION AND EXPECTATION")

    print("=" * 70)

    demonstrate_population_and_sample()

    demonstrate_weighted_expectation()

    demonstrate_linear_transformation()

    demonstrate_standard_error()

    demonstrate_outlier_influence()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL MEAN, VARIANCE, STANDARD DEVIATION "
        "AND EXPECTATION CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

