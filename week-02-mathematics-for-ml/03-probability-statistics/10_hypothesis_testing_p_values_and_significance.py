"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 10

HYPOTHESIS TESTING, P-VALUES AND STATISTICAL SIGNIFICANCE

Topics:
1. Null and Alternative Hypotheses
2. Significance Level
3. P-values
4. One-Sample Z-Test
5. One-Sample T-Test
6. Welch's Two-Sample T-Test
7. Exact Binomial Test
8. Effect Size - Cohen's d
9. Type I Error Simulation
10. Input Validation
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

VALID_ALTERNATIVES = {
    "two-sided",
    "less",
    "greater"
}


def validate_sample(
    data: np.ndarray,
    minimum_size: int = 2
) -> np.ndarray:
    """Validate a finite one-dimensional sample."""

    values = np.asarray(data, dtype=float)

    if values.ndim != 1:
        raise ValueError(
            "Sample must be one-dimensional."
        )

    if values.size < minimum_size:
        raise ValueError(
            f"At least {minimum_size} observations are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "Sample must contain only finite values."
        )

    return values


def validate_alpha(alpha: float) -> float:
    """Validate significance level."""

    alpha = float(alpha)

    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError(
            "Alpha must be strictly between 0 and 1."
        )

    return alpha


def validate_alternative(alternative: str) -> str:
    """Validate test direction."""

    if alternative not in VALID_ALTERNATIVES:
        raise ValueError(
            "Alternative must be 'two-sided', 'less', or 'greater'."
        )

    return alternative


def validate_finite(value: float, name: str) -> float:
    """Validate a finite numerical value."""

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return value


# ============================================================
# 2. HYPOTHESIS DECISION
# ============================================================

def make_test_decision(
    p_value: float,
    alpha: float = 0.05
) -> str:
    """
    Decision rule:

    p-value <= alpha -> Reject H0
    p-value > alpha  -> Fail to reject H0
    """

    p_value = validate_finite(
        p_value,
        "p_value"
    )

    alpha = validate_alpha(alpha)

    if not 0 <= p_value <= 1:
        raise ValueError(
            "P-value must lie between 0 and 1."
        )

    if p_value <= alpha:
        return "Reject H0"

    return "Fail to reject H0"


# ============================================================
# 3. ONE-SAMPLE T-TEST
# ============================================================

def one_sample_t_test(
    data: np.ndarray,
    null_mean: float,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> dict:
    """
    One-sample Student's t-test.

    H0: population mean = null_mean

    Uses sample standard deviation because
    population standard deviation is unknown.
    """

    values = validate_sample(data)

    null_mean = validate_finite(
        null_mean,
        "null_mean"
    )

    alternative = validate_alternative(alternative)

    alpha = validate_alpha(alpha)

    sample_std = float(np.std(values, ddof=1))

    if sample_std == 0:
        raise ValueError(
            "T-test is undefined for a constant sample."
        )

    result = stats.ttest_1samp(
        values,
        popmean=null_mean,
        alternative=alternative
    )

    sample_mean = float(np.mean(values))

    standard_error = (
        sample_std / math.sqrt(values.size)
    )

    p_value = float(result.pvalue)

    return {
        "sample_mean": sample_mean,
        "sample_std": sample_std,
        "sample_size": values.size,
        "standard_error": standard_error,
        "degrees_of_freedom": values.size - 1,
        "test_statistic": float(result.statistic),
        "p_value": p_value,
        "alpha": alpha,
        "decision": make_test_decision(p_value, alpha),
        "alternative": alternative
    }


# ============================================================
# 4. ONE-SAMPLE Z-TEST
# ============================================================

def one_sample_z_test(
    data: np.ndarray,
    null_mean: float,
    population_std: float,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> dict:
    """
    One-sample Z-test.

    H0: population mean = null_mean

    Assumes population standard deviation is known.
    """

    values = validate_sample(data)

    null_mean = validate_finite(
        null_mean,
        "null_mean"
    )

    population_std = float(population_std)

    if (
        not math.isfinite(population_std)
        or population_std <= 0
    ):
        raise ValueError(
            "Population standard deviation must be positive."
        )

    alternative = validate_alternative(alternative)

    alpha = validate_alpha(alpha)

    sample_mean = float(np.mean(values))

    standard_error = (
        population_std / math.sqrt(values.size)
    )

    z_statistic = (
        sample_mean - null_mean
    ) / standard_error

    if alternative == "greater":

        p_value = float(
            stats.norm.sf(z_statistic)
        )

    elif alternative == "less":

        p_value = float(
            stats.norm.cdf(z_statistic)
        )

    else:

        p_value = float(
            2.0 * stats.norm.sf(abs(z_statistic))
        )

    return {
        "sample_mean": sample_mean,
        "sample_size": values.size,
        "population_std": population_std,
        "standard_error": standard_error,
        "test_statistic": z_statistic,
        "p_value": p_value,
        "alpha": alpha,
        "decision": make_test_decision(p_value, alpha),
        "alternative": alternative
    }


# ============================================================
# 5. WELCH'S TWO-SAMPLE T-TEST
# ============================================================

def welch_two_sample_t_test(
    group_a: np.ndarray,
    group_b: np.ndarray,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> dict:
    """
    Welch's independent two-sample t-test.

    H0: mean of group A = mean of group B

    Does not assume equal population variances.
    """

    a = validate_sample(group_a)

    b = validate_sample(group_b)

    alternative = validate_alternative(alternative)

    alpha = validate_alpha(alpha)

    variance_a = float(np.var(a, ddof=1))

    variance_b = float(np.var(b, ddof=1))

    component_a = variance_a / a.size

    component_b = variance_b / b.size

    standard_error = math.sqrt(
        component_a + component_b
    )

    if standard_error == 0:
        raise ValueError(
            "Welch's test is undefined when both groups have zero variance."
        )

    degrees_of_freedom = (
        (component_a + component_b) ** 2
        /
        (
            component_a ** 2 / (a.size - 1)
            + component_b ** 2 / (b.size - 1)
        )
    )

    result = stats.ttest_ind(
        a,
        b,
        equal_var=False,
        alternative=alternative
    )

    mean_a = float(np.mean(a))

    mean_b = float(np.mean(b))

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_difference": mean_a - mean_b,
        "sample_size_a": a.size,
        "sample_size_b": b.size,
        "standard_error": standard_error,
        "degrees_of_freedom": float(degrees_of_freedom),
        "test_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "alpha": alpha,
        "decision": make_test_decision(
            float(result.pvalue),
            alpha
        ),
        "alternative": alternative
    }


# ============================================================
# 6. EXACT BINOMIAL TEST
# ============================================================

def exact_binomial_test(
    successes: int,
    sample_size: int,
    null_probability: float,
    alternative: str = "two-sided",
    alpha: float = 0.05
) -> dict:
    """
    Exact one-sample binomial test.

    H0: population success probability = null_probability
    """

    if (
        isinstance(successes, (bool, np.bool_))
        or not isinstance(successes, (int, np.integer))
    ):
        raise ValueError(  # noqa: TRY004
            "successes must be an integer."
        )

    if (
        isinstance(sample_size, (bool, np.bool_))
        or not isinstance(sample_size, (int, np.integer))
    ):
        raise ValueError(  # noqa: TRY004
            "sample_size must be an integer."
        )

    successes = int(successes)

    sample_size = int(sample_size)

    if sample_size <= 0:
        raise ValueError(
            "sample_size must be positive."
        )

    if not 0 <= successes <= sample_size:
        raise ValueError(
            "successes must lie between 0 and sample_size."
        )

    null_probability = validate_finite(
        null_probability,
        "null_probability"
    )

    if not 0 <= null_probability <= 1:
        raise ValueError(
            "null_probability must lie between 0 and 1."
        )

    alternative = validate_alternative(alternative)

    alpha = validate_alpha(alpha)

    result = stats.binomtest(
        successes,
        n=sample_size,
        p=null_probability,
        alternative=alternative
    )

    sample_proportion = successes / sample_size

    return {
        "successes": successes,
        "sample_size": sample_size,
        "sample_proportion": sample_proportion,
        "null_probability": null_probability,
        "p_value": float(result.pvalue),
        "alpha": alpha,
        "decision": make_test_decision(
            float(result.pvalue),
            alpha
        ),
        "alternative": alternative
    }


# ============================================================
# 7. COHEN'S D EFFECT SIZE
# ============================================================

def cohens_d_one_sample(
    data: np.ndarray,
    null_mean: float
) -> float:
    """
    One-sample Cohen's d:

    d = (sample_mean - null_mean) / sample_std
    """

    values = validate_sample(data)

    null_mean = validate_finite(
        null_mean,
        "null_mean"
    )

    sample_std = float(
        np.std(values, ddof=1)
    )

    if sample_std == 0:
        raise ValueError(
            "Cohen's d is undefined for zero sample standard deviation."
        )

    return float(
        (np.mean(values) - null_mean) / sample_std
    )


# ============================================================
# 8. TYPE I ERROR SIMULATION
# ============================================================

def simulate_type_one_error(
    repetitions: int = 20_000,
    sample_size: int = 30,
    null_mean: float = 50.0,
    population_std: float = 10.0,
    alpha: float = 0.05
) -> dict:
    """
    Simulate a Z-test under a true null hypothesis.

    Since H0 is true, the proportion of rejected null
    hypotheses estimates the Type I error rate.
    """

    if (
        isinstance(repetitions, (bool, np.bool_))
        or not isinstance(repetitions, (int, np.integer))
        or repetitions < 100
    ):
        raise ValueError(
            "At least 100 repetitions are required."
        )

    if (
        isinstance(sample_size, (bool, np.bool_))
        or not isinstance(sample_size, (int, np.integer))
        or sample_size < 2
    ):
        raise ValueError(
            "Sample size must be an integer >= 2."
        )

    null_mean = validate_finite(
        null_mean,
        "null_mean"
    )

    population_std = float(population_std)

    if not math.isfinite(population_std) or population_std <= 0:
        raise ValueError(
            "Population standard deviation must be positive."
        )

    alpha = validate_alpha(alpha)

    rng = np.random.default_rng(seed=42)

    samples = rng.normal(
        loc=null_mean,
        scale=population_std,
        size=(int(repetitions), int(sample_size))
    )

    sample_means = np.mean(
        samples,
        axis=1
    )

    standard_error = (
        population_std / math.sqrt(sample_size)
    )

    z_statistics = (
        sample_means - null_mean
    ) / standard_error

    p_values = (
        2.0 * stats.norm.sf(np.abs(z_statistics))
    )

    rejected = p_values <= alpha

    rejection_rate = float(
        np.mean(rejected)
    )

    return {
        "repetitions": int(repetitions),
        "sample_size": int(sample_size),
        "alpha": alpha,
        "rejections": int(np.sum(rejected)),
        "rejection_rate": rejection_rate
    }


# ============================================================
# 9. DECISION AND P-VALUE INTERPRETATION
# ============================================================

def print_test_result(name: str, result: dict) -> None:
    """Display a test result in a consistent format."""

    print(f"\n{name}")

    print(
        f"Test statistic: {result['test_statistic']:.6f}"
    )

    print(
        f"P-value: {result['p_value']:.8f}"
    )

    print(
        f"Significance level: {result['alpha']:.4f}"
    )

    print(
        f"Decision: {result['decision']}"
    )

    if result["decision"] == "Reject H0":

        print(
            "Interpretation: The sample provides statistically "
            "significant evidence against H0."
        )

    else:

        print(
            "Interpretation: The sample does not provide "
            "sufficient evidence to reject H0."
        )


# ============================================================
# 10. ONE-SAMPLE T-TEST DEMONSTRATION
# ============================================================

def demonstrate_one_sample_t_test():

    sample = np.array(
        [52, 55, 51, 54, 53, 56, 52, 54, 55, 53],
        dtype=float
    )

    null_mean = 50.0

    result = one_sample_t_test(
        sample,
        null_mean,
        alternative="two-sided",
        alpha=0.05
    )

    effect_size = cohens_d_one_sample(
        sample,
        null_mean
    )

    print("\n[1] ONE-SAMPLE T-TEST")

    print(f"Sample: {sample}")

    print(f"Null population mean: {null_mean}")

    print(
        "H0: Population mean = 50"
    )

    print(
        "H1: Population mean != 50"
    )

    print(
        f"Sample mean: {result['sample_mean']:.6f}"
    )

    print(
        f"Sample standard deviation: {result['sample_std']:.6f}"
    )

    print(
        f"Degrees of freedom: {result['degrees_of_freedom']}"
    )

    print_test_result(
        "Two-sided T-test result:",
        result
    )

    print(
        f"\nCohen's d effect size: {effect_size:.6f}"
    )

    assert result["decision"] == "Reject H0"

    assert result["p_value"] < 0.05

    assert effect_size > 0


# ============================================================
# 11. ONE-SAMPLE Z-TEST DEMONSTRATION
# ============================================================

def demonstrate_one_sample_z_test():

    sample = np.array(
        [52, 55, 51, 54, 53, 56, 52, 54, 55, 53],
        dtype=float
    )

    null_mean = 50.0

    known_population_std = 5.0

    print("\n[2] ONE-SAMPLE Z-TEST")

    print(
        f"Known population standard deviation: "
        f"{known_population_std}"
    )

    print(
        "H0: Population mean = 50"
    )

    print(
        "H1: Population mean != 50"
    )

    result = one_sample_z_test(
        sample,
        null_mean,
        known_population_std,
        alternative="two-sided",
        alpha=0.05
    )

    print(
        f"Sample mean: {result['sample_mean']:.6f}"
    )

    print_test_result(
        "Z-test result:",
        result
    )

    # Demonstrate one-tailed alternative as well.

    one_sided = one_sample_z_test(
        sample,
        null_mean,
        known_population_std,
        alternative="greater",
        alpha=0.05
    )

    print(
        "\nRight-tailed test P-value: "
        f"{one_sided['p_value']:.8f}"
    )

    assert result["decision"] == "Reject H0"

    assert one_sided["p_value"] < result["p_value"]


# ============================================================
# 12. WELCH'S TWO-SAMPLE T-TEST DEMONSTRATION
# ============================================================

def demonstrate_welch_test():

    control = np.array(
        [48, 50, 49, 51, 47, 50, 52, 49, 48, 50],
        dtype=float
    )

    treatment = np.array(
        [53, 55, 54, 52, 56, 54, 55, 53, 57, 54],
        dtype=float
    )

    print("\n[3] WELCH'S TWO-SAMPLE T-TEST")

    print(f"Control group: {control}")

    print(f"Treatment group: {treatment}")

    print(
        "\nH0: Mean of control = Mean of treatment"
    )

    print(
        "H1: Mean of control != Mean of treatment"
    )

    result = welch_two_sample_t_test(
        control,
        treatment,
        alternative="two-sided",
        alpha=0.05
    )

    print(
        f"\nControl mean: {result['mean_a']:.6f}"
    )

    print(
        f"Treatment mean: {result['mean_b']:.6f}"
    )

    print(
        f"Mean difference: {result['mean_difference']:.6f}"
    )

    print(
        f"Degrees of freedom: "
        f"{result['degrees_of_freedom']:.6f}"
    )

    print_test_result(
        "Welch's test result:",
        result
    )

    assert result["decision"] == "Reject H0"

    assert result["mean_difference"] < 0


# ============================================================
# 13. EXACT BINOMIAL TEST DEMONSTRATION
# ============================================================

def demonstrate_binomial_test():

    successes = 62

    sample_size = 100

    null_probability = 0.50

    print("\n[4] EXACT BINOMIAL TEST")

    print(
        f"Observed successes: {successes}"
    )

    print(
        f"Total observations: {sample_size}"
    )

    print(
        f"Null success probability: {null_probability}"
    )

    print(
        "\nH0: Population proportion = 0.50"
    )

    print(
        "H1: Population proportion != 0.50"
    )

    result = exact_binomial_test(
        successes,
        sample_size,
        null_probability,
        alternative="two-sided",
        alpha=0.05
    )

    print(
        f"Observed sample proportion: "
        f"{result['sample_proportion']:.6f}"
    )

    print(
        f"P-value: {result['p_value']:.8f}"
    )

    print(
        f"Decision: {result['decision']}"
    )

    assert result["decision"] == "Reject H0"

    assert result["p_value"] < 0.05


# ============================================================
# 14. TYPE I ERROR DEMONSTRATION
# ============================================================

def demonstrate_type_one_error():

    result = simulate_type_one_error(
        repetitions=20_000,
        sample_size=30,
        null_mean=50.0,
        population_std=10.0,
        alpha=0.05
    )

    print("\n[5] TYPE I ERROR SIMULATION")

    print(
        "The null hypothesis is true in every simulated experiment."
    )

    print(
        "We check how often the test incorrectly rejects it."
    )

    print(
        f"Simulations: {result['repetitions']:,}"
    )

    print(
        f"Sample size per simulation: {result['sample_size']}"
    )

    print(
        f"Significance level: {result['alpha']:.2%}"
    )

    print(
        f"Incorrect rejections: {result['rejections']}"
    )

    print(
        f"Empirical Type I error rate: "
        f"{result['rejection_rate']:.2%}"
    )

    print(
        "The empirical error rate should be close to alpha "
        "over many repetitions."
    )

    assert 0.04 < result["rejection_rate"] < 0.06


# ============================================================
# 15. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "One-observation sample",
            lambda: one_sample_t_test(
                np.array([5.0]),
                3.0
            )
        ),

        (
            "Non-finite sample",
            lambda: one_sample_t_test(
                np.array([1.0, np.nan, 3.0]),
                2.0
            )
        ),

        (
            "Invalid alpha",
            lambda: validate_alpha(1.0)
        ),

        (
            "Invalid alternative",
            lambda: validate_alternative("medium")
        ),

        (
            "Zero population standard deviation",
            lambda: one_sample_z_test(
                np.array([1.0, 2.0, 3.0]),
                2.0,
                0.0
            )
        ),

        (
            "Constant T-test sample",
            lambda: one_sample_t_test(
                np.array([5.0, 5.0, 5.0]),
                4.0
            )
        ),

        (
            "Unequal variance test with insufficient sample",
            lambda: welch_two_sample_t_test(
                np.array([1.0]),
                np.array([2.0, 3.0])
            )
        ),

        (
            "Invalid binomial successes",
            lambda: exact_binomial_test(
                110,
                100,
                0.5
            )
        ),

        (
            "Invalid null proportion",
            lambda: exact_binomial_test(
                5,
                10,
                1.5
            )
        )

    ]

    print("\n[6] INPUT VALIDATION")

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

    print("PROBABILITY & STATISTICS - LESSON 10")

    print("HYPOTHESIS TESTING, P-VALUES AND STATISTICAL SIGNIFICANCE")

    print("=" * 70)

    demonstrate_one_sample_t_test()

    demonstrate_one_sample_z_test()

    demonstrate_welch_test()

    demonstrate_binomial_test()

    demonstrate_type_one_error()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL HYPOTHESIS TESTING AND STATISTICAL "
        "SIGNIFICANCE CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

