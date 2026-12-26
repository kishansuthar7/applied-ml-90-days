"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 09

CONFIDENCE INTERVALS AND STATISTICAL ESTIMATION

Topics:
1. Point Estimation
2. Z Confidence Interval
3. Student's T Confidence Interval
4. Margin of Error
5. Wilson Proportion Confidence Interval
6. Required Sample Size
7. Bootstrap Confidence Interval
8. Repeated Sampling Coverage
9. Input Validation
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, t

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_sample(data: np.ndarray) -> np.ndarray:
    """Validate a finite one-dimensional sample."""

    values = np.asarray(data, dtype=float)

    if values.ndim != 1:
        raise ValueError("Sample must be one-dimensional.")

    if values.size < 2:
        raise ValueError(
            "At least two observations are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Sample must contain only finite values."
        )

    return values


def validate_confidence_level(
    confidence_level: float
) -> float:
    """Validate confidence level strictly between 0 and 1."""

    confidence_level = float(confidence_level)

    if (
        not math.isfinite(confidence_level)
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError(
            "Confidence level must lie strictly between 0 and 1."
        )

    return confidence_level


def validate_positive(value: float, name: str) -> float:

    value = float(value)

    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )

    return value


# ============================================================
# 2. Z CONFIDENCE INTERVAL
# ============================================================

def z_confidence_interval(
    data: np.ndarray,
    population_std: float,
    confidence_level: float = 0.95
) -> dict:
    """
    Confidence interval for a population mean
    when population standard deviation is known.

    CI = sample_mean +/- z_critical * sigma / sqrt(n)
    """

    values = validate_sample(data)

    population_std = float(population_std)

    if (
        not math.isfinite(population_std)
        or population_std < 0
    ):
        raise ValueError(
            "Population standard deviation must be finite and non-negative."
        )

    confidence_level = validate_confidence_level(
        confidence_level
    )

    sample_size = values.size

    sample_mean = float(np.mean(values))

    alpha = 1.0 - confidence_level

    z_critical = float(
        norm.ppf(1.0 - alpha / 2.0)
    )

    standard_error = population_std / math.sqrt(sample_size)

    margin_of_error = z_critical * standard_error

    return {
        "sample_mean": sample_mean,
        "standard_error": standard_error,
        "critical_value": z_critical,
        "margin_of_error": margin_of_error,
        "lower": sample_mean - margin_of_error,
        "upper": sample_mean + margin_of_error,
        "confidence_level": confidence_level
    }


# ============================================================
# 3. T CONFIDENCE INTERVAL
# ============================================================

def t_confidence_interval(
    data: np.ndarray,
    confidence_level: float = 0.95
) -> dict:
    """
    Confidence interval for a population mean
    when population standard deviation is unknown.

    CI = sample_mean +/- t_critical * s / sqrt(n)
    """

    values = validate_sample(data)

    confidence_level = validate_confidence_level(
        confidence_level
    )

    sample_size = values.size

    sample_mean = float(np.mean(values))

    sample_std = float(np.std(values, ddof=1))

    degrees_of_freedom = sample_size - 1

    alpha = 1.0 - confidence_level

    t_critical = float(
        t.ppf(
            1.0 - alpha / 2.0,
            df=degrees_of_freedom
        )
    )

    standard_error = sample_std / math.sqrt(sample_size)

    margin_of_error = t_critical * standard_error

    return {
        "sample_mean": sample_mean,
        "sample_std": sample_std,
        "standard_error": standard_error,
        "degrees_of_freedom": degrees_of_freedom,
        "critical_value": t_critical,
        "margin_of_error": margin_of_error,
        "lower": sample_mean - margin_of_error,
        "upper": sample_mean + margin_of_error,
        "confidence_level": confidence_level
    }


# ============================================================
# 4. WILSON PROPORTION CONFIDENCE INTERVAL
# ============================================================

def wilson_proportion_interval(
    successes: int,
    sample_size: int,
    confidence_level: float = 0.95
) -> dict:
    """
    Calculate the Wilson score confidence interval
    for a population proportion.
    """

    if (
        isinstance(successes, (bool, np.bool_))
        or not isinstance(successes, (int, np.integer))
    ):
        raise ValueError("successes must be an integer.")  # noqa: TRY004

    if (
        isinstance(sample_size, (bool, np.bool_))
        or not isinstance(sample_size, (int, np.integer))
    ):
        raise ValueError("sample_size must be an integer.")  # noqa: TRY004

    successes = int(successes)
    sample_size = int(sample_size)

    if sample_size <= 0:
        raise ValueError(
            "Sample size must be positive."
        )

    if not 0 <= successes <= sample_size:
        raise ValueError(
            "Successes must lie between 0 and sample size."
        )

    confidence_level = validate_confidence_level(
        confidence_level
    )

    alpha = 1.0 - confidence_level

    z_critical = float(
        norm.ppf(1.0 - alpha / 2.0)
    )

    z_squared = z_critical ** 2

    proportion = successes / sample_size

    denominator = 1.0 + z_squared / sample_size

    center = (
        proportion + z_squared / (2.0 * sample_size)
    ) / denominator

    half_width = (
        z_critical
        * math.sqrt(
            proportion * (1.0 - proportion) / sample_size
            + z_squared / (4.0 * sample_size ** 2)
        )
        / denominator
    )

    return {
        "proportion": proportion,
        "lower": center - half_width,
        "upper": center + half_width,
        "confidence_level": confidence_level
    }


# ============================================================
# 5. REQUIRED SAMPLE SIZE
# ============================================================

def required_sample_size(
    population_std: float,
    margin_of_error: float,
    confidence_level: float = 0.95
) -> int:
    """
    Calculate required sample size for estimating a mean
    when population standard deviation is known.

    n = (z_critical * sigma / E)^2

    The result is rounded up.
    """

    population_std = float(population_std)

    if (
        not math.isfinite(population_std)
        or population_std < 0
    ):
        raise ValueError(
            "Population standard deviation must be non-negative."
        )

    margin_of_error = validate_positive(
        margin_of_error,
        "margin_of_error"
    )

    confidence_level = validate_confidence_level(
        confidence_level
    )

    alpha = 1.0 - confidence_level

    z_critical = float(
        norm.ppf(1.0 - alpha / 2.0)
    )

    calculated_size = (
        z_critical * population_std / margin_of_error
    ) ** 2

    return max(1, math.ceil(calculated_size))


# ============================================================
# 6. BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_mean_interval(
    data: np.ndarray,
    confidence_level: float = 0.95,
    repetitions: int = 10_000,
    rng: np.random.Generator | None = None
) -> dict:
    """
    Percentile bootstrap confidence interval for the mean.

    Samples are drawn with replacement from the original data.
    """

    values = validate_sample(data)

    confidence_level = validate_confidence_level(
        confidence_level
    )

    if (
        isinstance(repetitions, (bool, np.bool_))
        or not isinstance(repetitions, (int, np.integer))
        or repetitions < 100
    ):
        raise ValueError(
            "At least 100 bootstrap repetitions are required."
        )

    if rng is None:
        rng = np.random.default_rng(seed=42)

    bootstrap_samples = rng.choice(
        values,
        size=(int(repetitions), values.size),
        replace=True
    )

    bootstrap_means = np.mean(
        bootstrap_samples,
        axis=1
    )

    alpha = 1.0 - confidence_level

    lower, upper = np.quantile(
        bootstrap_means,
        [
            alpha / 2.0,
            1.0 - alpha / 2.0
        ]
    )

    return {
        "sample_mean": float(np.mean(values)),
        "bootstrap_mean": float(np.mean(bootstrap_means)),
        "lower": float(lower),
        "upper": float(upper),
        "repetitions": int(repetitions),
        "confidence_level": confidence_level
    }


# ============================================================
# 7. REPEATED SAMPLING COVERAGE SIMULATION
# ============================================================

def simulate_confidence_interval_coverage(
    repetitions: int = 10_000
) -> dict:
    """
    Simulate repeated samples from a normal population
    and compare the coverage of Z and T intervals.

    Population:
        Mean = 50
        Standard deviation = 10

    The true population mean is known for checking coverage.
    """

    if (
        isinstance(repetitions, (bool, np.bool_))
        or not isinstance(repetitions, (int, np.integer))
        or repetitions < 100
    ):
        raise ValueError(
            "At least 100 repetitions are required."
        )

    rng = np.random.default_rng(seed=42)

    population_mean = 50.0

    population_std = 10.0

    sample_size = 30

    confidence_level = 0.95

    samples = rng.normal(
        loc=population_mean,
        scale=population_std,
        size=(int(repetitions), sample_size)
    )

    sample_means = np.mean(samples, axis=1)

    alpha = 1.0 - confidence_level

    z_critical = norm.ppf(1.0 - alpha / 2.0)

    z_margin = (
        z_critical
        * population_std
        / math.sqrt(sample_size)
    )

    z_lower = sample_means - z_margin
    z_upper = sample_means + z_margin

    z_coverage = float(
        np.mean(
            (z_lower <= population_mean)
            & (population_mean <= z_upper)
        )
    )

    sample_stds = np.std(
        samples,
        axis=1,
        ddof=1
    )

    t_critical = t.ppf(
        1.0 - alpha / 2.0,
        df=sample_size - 1
    )

    t_margins = (
        t_critical
        * sample_stds
        / math.sqrt(sample_size)
    )

    t_lower = sample_means - t_margins
    t_upper = sample_means + t_margins

    t_coverage = float(
        np.mean(
            (t_lower <= population_mean)
            & (population_mean <= t_upper)
        )
    )

    return {
        "population_mean": population_mean,
        "population_std": population_std,
        "sample_size": sample_size,
        "repetitions": int(repetitions),
        "z_coverage": z_coverage,
        "t_coverage": t_coverage
    }


# ============================================================
# 8. POINT AND INTERVAL ESTIMATION
# ============================================================

def demonstrate_point_and_interval_estimation():

    data = np.array(
        [12, 15, 14, 10, 18, 20, 13, 17, 16, 14],
        dtype=float
    )

    mean = float(np.mean(data))

    print("\n[1] POINT AND INTERVAL ESTIMATION")

    print(f"Sample observations: {data}")

    print(f"Sample size: {data.size}")

    print(f"Point estimate of population mean: {mean:.6f}")

    print(
        "A point estimate provides a single estimate "
        "of the unknown population parameter."
    )

    ci = t_confidence_interval(
        data,
        confidence_level=0.95
    )

    print(
        f"\n95% T confidence interval: "
        f"[{ci['lower']:.6f}, {ci['upper']:.6f}]"
    )

    assert np.isclose(mean, 14.9)

    assert ci["lower"] < mean < ci["upper"]


# ============================================================
# 9. Z AND T INTERVAL DEMONSTRATION
# ============================================================

def demonstrate_z_and_t_intervals():

    data = np.array(
        [12, 15, 14, 10, 18, 20, 13, 17, 16, 14],
        dtype=float
    )

    population_std = 3.5

    print("\n[2] Z VS T CONFIDENCE INTERVALS")

    print(f"Sample size: {len(data)}")

    print(f"Sample mean: {np.mean(data):.6f}")

    print(
        f"Known population standard deviation: "
        f"{population_std:.6f}"
    )

    z_ci = z_confidence_interval(
        data,
        population_std,
        confidence_level=0.95
    )

    print("\nZ interval — population std known:")

    print(
        f"Critical Z: {z_ci['critical_value']:.6f}"
    )

    print(
        f"Standard error: {z_ci['standard_error']:.6f}"
    )

    print(
        f"Margin of error: {z_ci['margin_of_error']:.6f}"
    )

    print(
        f"95% CI: [{z_ci['lower']:.6f}, {z_ci['upper']:.6f}]"
    )

    t_ci = t_confidence_interval(
        data,
        confidence_level=0.95
    )

    print("\nT interval — population std unknown:")

    print(
        f"Degrees of freedom: {t_ci['degrees_of_freedom']}"
    )

    print(
        f"Critical T: {t_ci['critical_value']:.6f}"
    )

    print(
        f"Sample standard deviation: {t_ci['sample_std']:.6f}"
    )

    print(
        f"Standard error: {t_ci['standard_error']:.6f}"
    )

    print(
        f"Margin of error: {t_ci['margin_of_error']:.6f}"
    )

    print(
        f"95% CI: [{t_ci['lower']:.6f}, {t_ci['upper']:.6f}]"
    )

    assert z_ci["lower"] < z_ci["upper"]

    assert t_ci["lower"] < t_ci["upper"]

    assert t_ci["degrees_of_freedom"] == 9

    assert t_ci["critical_value"] > z_ci["critical_value"]


# ============================================================
# 10. CONFIDENCE LEVEL COMPARISON
# ============================================================

def demonstrate_confidence_levels():

    data = np.array(
        [12, 15, 14, 10, 18, 20, 13, 17, 16, 14],
        dtype=float
    )

    print("\n[3] CONFIDENCE LEVEL COMPARISON")

    print("Confidence | Lower bound | Upper bound | Margin of error")

    previous_margin = 0.0

    for level in [0.90, 0.95, 0.99]:

        interval = t_confidence_interval(
            data,
            confidence_level=level
        )

        margin = interval["margin_of_error"]

        print(
            f"{level:9.0%} | "
            f"{interval['lower']:11.6f} | "
            f"{interval['upper']:11.6f} | "
            f"{margin:15.6f}"
        )

        assert margin > previous_margin

        previous_margin = margin


# ============================================================
# 11. WILSON PROPORTION INTERVAL
# ============================================================

def demonstrate_proportion_interval():

    successes = 42
    sample_size = 100

    interval = wilson_proportion_interval(
        successes,
        sample_size,
        confidence_level=0.95
    )

    print("\n[4] WILSON PROPORTION CONFIDENCE INTERVAL")

    print(f"Successful outcomes: {successes}")

    print(f"Total observations: {sample_size}")

    print(
        f"Observed proportion: {interval['proportion']:.6f}"
    )

    print(
        f"95% Wilson interval: "
        f"[{interval['lower']:.6f}, {interval['upper']:.6f}]"
    )

    assert np.isclose(
        interval["proportion"],
        0.42
    )

    assert (
        interval["lower"]
        < interval["proportion"]
        < interval["upper"]
    )


# ============================================================
# 12. REQUIRED SAMPLE SIZE
# ============================================================

def demonstrate_required_sample_size():

    population_std = 10.0

    margin_of_error = 2.0

    confidence_level = 0.95

    sample_size = required_sample_size(
        population_std,
        margin_of_error,
        confidence_level
    )

    print("\n[5] REQUIRED SAMPLE SIZE")

    print(
        f"Population standard deviation: {population_std}"
    )

    print(
        f"Desired margin of error: {margin_of_error}"
    )

    print(
        f"Confidence level: {confidence_level:.0%}"
    )

    print(
        f"Required sample size: {sample_size}"
    )

    print(
        "The required sample size is rounded upward "
        "to ensure the desired margin of error."
    )

    assert sample_size == 97

    calculated_margin = (
        norm.ppf(0.975)
        * population_std
        / math.sqrt(sample_size)
    )

    assert calculated_margin <= margin_of_error

    assert (
        norm.ppf(0.975)
        * population_std
        / math.sqrt(sample_size - 1)
    ) > margin_of_error


# ============================================================
# 13. BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def demonstrate_bootstrap():

    data = np.array(
        [12, 15, 14, 10, 18, 20, 13, 17, 16, 14],
        dtype=float
    )

    rng = np.random.default_rng(seed=42)

    interval = bootstrap_mean_interval(
        data,
        confidence_level=0.95,
        repetitions=10_000,
        rng=rng
    )

    print("\n[6] BOOTSTRAP CONFIDENCE INTERVAL")

    print(f"Original sample mean: {interval['sample_mean']:.6f}")

    print(f"Bootstrap mean: {interval['bootstrap_mean']:.6f}")

    print(
        f"Bootstrap repetitions: {interval['repetitions']:,}"
    )

    print(
        f"95% Bootstrap CI: "
        f"[{interval['lower']:.6f}, {interval['upper']:.6f}]"
    )

    assert interval["lower"] < interval["upper"]

    assert (
        interval["lower"]
        < interval["sample_mean"]
        < interval["upper"]
    )


# ============================================================
# 14. REPEATED SAMPLING COVERAGE
# ============================================================

def demonstrate_interval_coverage():

    result = simulate_confidence_interval_coverage(
        repetitions=10_000
    )

    print("\n[7] REPEATED SAMPLING COVERAGE")

    print(
        f"True population mean: {result['population_mean']}"
    )

    print(
        f"Population standard deviation: {result['population_std']}"
    )

    print(
        f"Sample size per repetition: {result['sample_size']}"
    )

    print(
        f"Number of repetitions: {result['repetitions']:,}"
    )

    print(
        f"Z interval empirical coverage: "
        f"{result['z_coverage']:.2%}"
    )

    print(
        f"T interval empirical coverage: "
        f"{result['t_coverage']:.2%}"
    )

    print(
        "The empirical coverage should be close to the "
        "nominal 95% confidence level."
    )

    assert 0.93 < result["z_coverage"] < 0.97

    assert 0.93 < result["t_coverage"] < 0.97


# ============================================================
# 15. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "One-observation sample",
            lambda: validate_sample(np.array([5.0]))
        ),

        (
            "Non-finite sample",
            lambda: validate_sample(
                np.array([1.0, np.nan, 3.0])
            )
        ),

        (
            "Invalid confidence level",
            lambda: validate_confidence_level(1.0)
        ),

        (
            "Invalid population standard deviation",
            lambda: z_confidence_interval(
                np.array([1, 2, 3]),
                -1.0
            )
        ),

        (
            "Invalid proportion count",
            lambda: wilson_proportion_interval(110, 100)
        ),

        (
            "Non-integer successes",
            lambda: wilson_proportion_interval(42.5, 100)
        ),

        (
            "Zero margin of error",
            lambda: required_sample_size(10, 0)
        ),

        (
            "Insufficient bootstrap repetitions",
            lambda: bootstrap_mean_interval(
                np.array([1, 2, 3]),
                repetitions=10
            )
        )

    ]

    print("\n[8] INPUT VALIDATION")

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
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")

    print("PROBABILITY & STATISTICS - LESSON 09")

    print("CONFIDENCE INTERVALS AND STATISTICAL ESTIMATION")

    print("=" * 70)

    demonstrate_point_and_interval_estimation()

    demonstrate_z_and_t_intervals()

    demonstrate_confidence_levels()

    demonstrate_proportion_interval()

    demonstrate_required_sample_size()

    demonstrate_bootstrap()

    demonstrate_interval_coverage()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL CONFIDENCE INTERVAL AND STATISTICAL "
        "ESTIMATION CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

