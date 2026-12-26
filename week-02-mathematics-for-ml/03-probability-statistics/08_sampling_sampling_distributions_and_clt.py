"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 08

SAMPLING, SAMPLING DISTRIBUTIONS AND CENTRAL LIMIT THEOREM

Topics:
1. Sampling Methods
2. Simple Random Sampling
3. Systematic Sampling
4. Stratified Sampling
5. Sampling Distribution of the Mean
6. Standard Error
7. Central Limit Theorem
8. Law of Large Numbers vs CLT
9. Simulation from a Skewed Population
10. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_numeric_population(data: np.ndarray) -> np.ndarray:
    """Validate a non-empty, finite, one-dimensional population."""

    values = np.asarray(data, dtype=float)

    if values.ndim != 1:
        raise ValueError("Population must be one-dimensional.")

    if values.size == 0:
        raise ValueError("Population cannot be empty.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Population must contain only finite values.")

    return values


def validate_positive_integer(value: int, name: str) -> int:
    """Validate a positive integer."""

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
    ):
        raise ValueError(f"{name} must be an integer.")  # noqa: TRY004

    value = int(value)

    if value <= 0:
        raise ValueError(f"{name} must be positive.")

    return value


def validate_sample_size(sample_size: int, population_size: int) -> int:
    """Validate a sample size not exceeding population size."""

    sample_size = validate_positive_integer(
        sample_size,
        "sample_size"
    )

    if sample_size > population_size:
        raise ValueError(
            "Sample size cannot exceed population size."
        )

    return sample_size


def validate_repetitions(repetitions: int) -> int:
    """Validate simulation repetitions."""

    repetitions = validate_positive_integer(
        repetitions,
        "repetitions"
    )

    if repetitions < 2:
        raise ValueError("At least two repetitions are required.")

    return repetitions


# ============================================================
# 2. SIMPLE RANDOM SAMPLING
# ============================================================

def simple_random_sample(
    population: np.ndarray,
    sample_size: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Select observations without replacement.
    Every population member has an equal selection chance.
    """

    values = validate_numeric_population(population)

    sample_size = validate_sample_size(
        sample_size,
        values.size
    )

    return rng.choice(
        values,
        size=sample_size,
        replace=False
    )


# ============================================================
# 3. SYSTEMATIC SAMPLING
# ============================================================

def systematic_sample(
    population: np.ndarray,
    sample_size: int,
    rng: np.random.Generator
) -> np.ndarray:
    """
    Select observations at approximately regular intervals
    after choosing a random starting point.

    Note: Periodic population ordering can introduce bias.
    """

    values = validate_numeric_population(population)

    sample_size = validate_sample_size(
        sample_size,
        values.size
    )

    interval = values.size / sample_size

    start = rng.uniform(0.0, interval)

    indices = np.floor(
        start + np.arange(sample_size) * interval
    ).astype(int)

    return values[indices]


# ============================================================
# 4. STRATIFIED RANDOM SAMPLING
# ============================================================

def stratified_sample(
    population: np.ndarray,
    strata_labels: np.ndarray,
    sample_size_per_stratum: int,
    rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """
    Divide the population into groups (strata), then sample
    randomly within every group.

    This implementation uses equal allocation per stratum.
    """

    values = validate_numeric_population(population)

    labels = np.asarray(strata_labels)

    if labels.ndim != 1 or labels.size != values.size:
        raise ValueError(
            "Strata labels must match population size."
        )

    if (
        isinstance(sample_size_per_stratum, (bool, np.bool_))
        or not isinstance(
            sample_size_per_stratum,
            (int, np.integer)
        )
        or sample_size_per_stratum <= 0
    ):
        raise ValueError(
            "Sample size per stratum must be a positive integer."
        )

    result = {}

    for label in np.unique(labels):

        group = values[labels == label]

        if sample_size_per_stratum > group.size:
            raise ValueError(
                f"Stratum {label!r} has fewer members than requested."
            )

        sampled = rng.choice(
            group,
            size=int(sample_size_per_stratum),
            replace=False
        )

        result[str(label)] = sampled

    return result


# ============================================================
# 5. STANDARD ERROR
# ============================================================

def theoretical_standard_error(
    population_std: float,
    sample_size: int
) -> float:
    """
    Standard error of the sample mean:

    SE(X_bar) = sigma / sqrt(n)
    """

    population_std = float(population_std)

    if not math.isfinite(population_std) or population_std < 0:
        raise ValueError(
            "Population standard deviation must be finite and non-negative."
        )

    sample_size = validate_positive_integer(
        sample_size,
        "sample_size"
    )

    return population_std / math.sqrt(sample_size)


# ============================================================
# 6. SAMPLING DISTRIBUTION SIMULATION
# ============================================================

def simulate_sample_means(
    rng: np.random.Generator,
    sample_size: int,
    repetitions: int,
    population_mean: float,
    population_std: float
) -> np.ndarray:
    """
    Simulate sample means from an Exponential population.

    For an exponential distribution:

    Mean = scale
    Standard deviation = scale

    This creates a right-skewed population, allowing us to
    observe the Central Limit Theorem as sample size increases.
    """

    sample_size = validate_positive_integer(
        sample_size,
        "sample_size"
    )

    repetitions = validate_repetitions(repetitions)

    population_mean = float(population_mean)
    population_std = float(population_std)

    if not math.isfinite(population_mean) or population_mean <= 0:
        raise ValueError(
            "Population mean must be finite and positive."
        )

    if (
        not math.isfinite(population_std)
        or population_std <= 0
        or not np.isclose(population_mean, population_std)
    ):
        raise ValueError(
            "For this exponential population, mean and standard "
            "deviation must be equal and positive."
        )

    observations = rng.exponential(
        scale=population_mean,
        size=(repetitions, sample_size)
    )

    return np.mean(observations, axis=1)


# ============================================================
# 7. EMPIRICAL SKEWNESS
# ============================================================

def empirical_skewness(data: np.ndarray) -> float:
    """Calculate moment-based empirical skewness."""

    values = validate_numeric_population(data)

    mean = float(np.mean(values))

    centered = values - mean

    second_moment = float(
        np.mean(centered ** 2)
    )

    third_moment = float(
        np.mean(centered ** 3)
    )

    if second_moment == 0:
        raise ValueError(
            "Skewness is undefined for zero-variance data."
        )

    return third_moment / (second_moment ** 1.5)


# ============================================================
# 8. SAMPLING METHODS DEMONSTRATION
# ============================================================

def demonstrate_sampling_methods():

    rng = np.random.default_rng(seed=17)

    population = np.arange(1, 21, dtype=float)

    labels = np.array(
        ["A"] * 10 + ["B"] * 10
    )

    print("\n[1] SAMPLING METHODS")

    print(
        f"Population: {population.astype(int)}"
    )

    random_sample = simple_random_sample(
        population,
        sample_size=6,
        rng=rng
    )

    print(
        "\nSimple random sample:",
        random_sample.astype(int)
    )

    systematic = systematic_sample(
        population,
        sample_size=5,
        rng=rng
    )

    print(
        "Systematic sample:",
        systematic.astype(int)
    )

    stratified = stratified_sample(
        population,
        labels,
        sample_size_per_stratum=3,
        rng=rng
    )

    print("\nStratified sample:")

    for stratum, sample in stratified.items():

        print(
            f"Stratum {stratum}: {sample.astype(int)}"
        )

    assert random_sample.size == 6

    assert np.unique(random_sample).size == 6

    assert systematic.size == 5

    assert np.unique(systematic).size == 5

    assert stratified["A"].size == 3

    assert stratified["B"].size == 3


# ============================================================
# 9. LAW OF LARGE NUMBERS
# ============================================================

def demonstrate_law_of_large_numbers():

    rng = np.random.default_rng(seed=42)

    population_mean = 2.0

    sample_sizes = [10, 100, 1_000, 10_000]

    print("\n[2] LAW OF LARGE NUMBERS")

    print("Population: Exponential distribution")

    print(
        f"Theoretical population mean: {population_mean:.6f}"
    )

    observations = rng.exponential(
        scale=population_mean,
        size=sample_sizes[-1]
    )

    print("\nNumber of observations | Running sample mean")

    for n in sample_sizes:

        running_mean = float(
            np.mean(observations[:n])
        )

        print(
            f"{n:22d} | {running_mean:.6f}"
        )

    final_mean = float(np.mean(observations))

    assert abs(final_mean - population_mean) < 0.08


# ============================================================
# 10. CENTRAL LIMIT THEOREM
# ============================================================

def demonstrate_central_limit_theorem():

    rng = np.random.default_rng(seed=42)

    population_mean = 2.0

    population_std = 2.0

    repetitions = 20_000

    sample_sizes = [5, 30, 100]

    summaries = []

    print("\n[3] CENTRAL LIMIT THEOREM")

    print("Parent population: Exponential distribution")

    print(
        "The parent population is positively skewed."
    )

    print(
        f"Theoretical population mean: {population_mean:.6f}"
    )

    print(
        f"Theoretical population std: {population_std:.6f}"
    )

    print(
        f"Repeated samples per sample size: {repetitions:,}"
    )

    print(
        "\nSample size | Mean of sample means | Theoretical SE "
        "| Empirical SE | Skewness | 95% coverage"
    )

    for n in sample_sizes:

        sample_means = simulate_sample_means(
            rng=rng,
            sample_size=n,
            repetitions=repetitions,
            population_mean=population_mean,
            population_std=population_std
        )

        empirical_mean = float(
            np.mean(sample_means)
        )

        empirical_se = float(
            np.std(sample_means, ddof=1)
        )

        theoretical_se = theoretical_standard_error(
            population_std,
            n
        )

        skewness = empirical_skewness(sample_means)

        lower = population_mean - 1.96 * theoretical_se

        upper = population_mean + 1.96 * theoretical_se

        coverage = float(
            np.mean(
                (sample_means >= lower)
                & (sample_means <= upper)
            )
        )

        print(
            f"{n:11d} | "
            f"{empirical_mean:20.6f} | "
            f"{theoretical_se:14.6f} | "
            f"{empirical_se:12.6f} | "
            f"{skewness:8.4f} | "
            f"{coverage:12.4%}"
        )

        summaries.append({
            "sample_size": n,
            "empirical_mean": empirical_mean,
            "empirical_se": empirical_se,
            "theoretical_se": theoretical_se,
            "skewness": skewness,
            "coverage": coverage
        })

        assert abs(
            empirical_mean - population_mean
        ) < 0.03

        relative_se_error = abs(
            empirical_se - theoretical_se
        ) / theoretical_se

        assert relative_se_error < 0.05

        assert 0.92 < coverage < 0.98

    skewness_values = [
        item["skewness"] for item in summaries
    ]

    assert (
        skewness_values[0]
        > skewness_values[1]
        > skewness_values[2]
    )

    print(
        "\nObserved sample-mean skewness decreases "
        "as sample size increases."
    )

    print(
        "This supports the Central Limit Theorem."
    )


# ============================================================
# 11. STANDARDIZED SAMPLE MEANS
# ============================================================

def demonstrate_standardized_sample_means():

    rng = np.random.default_rng(seed=123)

    population_mean = 2.0

    population_std = 2.0

    sample_size = 100

    repetitions = 30_000

    sample_means = simulate_sample_means(
        rng=rng,
        sample_size=sample_size,
        repetitions=repetitions,
        population_mean=population_mean,
        population_std=population_std
    )

    se = theoretical_standard_error(
        population_std,
        sample_size
    )

    z_values = (
        sample_means - population_mean
    ) / se

    z_mean = float(np.mean(z_values))

    z_std = float(np.std(z_values, ddof=1))

    coverage = float(
        np.mean(np.abs(z_values) <= 1.96)
    )

    print("\n[4] STANDARDIZED SAMPLE MEANS")

    print(f"Sample size: {sample_size}")

    print(f"Number of repetitions: {repetitions:,}")

    print(f"Standardized mean: {z_mean:.6f}")

    print(
        f"Standardized standard deviation: {z_std:.6f}"
    )

    print(
        f"Proportion within -1.96 and +1.96: {coverage:.4%}"
    )

    print(
        "For sufficiently large samples, standardized sample means "
        "are approximately standard normal under CLT conditions."
    )

    assert abs(z_mean) < 0.03

    assert abs(z_std - 1.0) < 0.05

    assert 0.92 < coverage < 0.98


# ============================================================
# 12. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    rng = np.random.default_rng(seed=7)

    invalid_cases = [

        (
            "Empty population",
            lambda: simple_random_sample(
                np.array([]), 1, rng
            )
        ),

        (
            "Sample larger than population",
            lambda: simple_random_sample(
                np.array([1, 2, 3]), 4, rng
            )
        ),

        (
            "Non-integer sample size",
            lambda: simple_random_sample(
                np.array([1, 2, 3]), 1.5, rng
            )
        ),

        (
            "Mismatched strata labels",
            lambda: stratified_sample(
                np.array([1, 2, 3]),
                np.array(["A", "B"]),
                1,
                rng
            )
        ),

        (
            "Insufficient stratum size",
            lambda: stratified_sample(
                np.array([1, 2, 3]),
                np.array(["A", "A", "B"]),
                2,
                rng
            )
        ),

        (
            "Invalid standard deviation",
            lambda: theoretical_standard_error(
                -2.0, 10
            )
        ),

        (
            "Invalid repetitions",
            lambda: validate_repetitions(1)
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
# 13. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 08")

    print("SAMPLING, SAMPLING DISTRIBUTIONS AND CLT")

    print("=" * 70)

    demonstrate_sampling_methods()

    demonstrate_law_of_large_numbers()

    demonstrate_central_limit_theorem()

    demonstrate_standardized_sample_means()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL SAMPLING AND CENTRAL LIMIT THEOREM CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

