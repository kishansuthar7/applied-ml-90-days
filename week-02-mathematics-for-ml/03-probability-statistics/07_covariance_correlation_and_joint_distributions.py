"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 07

COVARIANCE, CORRELATION AND JOINT DISTRIBUTIONS

Topics:
1. Population and Sample Covariance
2. Pearson Correlation
3. Covariance Matrix
4. Linear Relationships
5. Zero Correlation vs Independence
6. Joint Probability Distribution
7. Marginal Distribution
8. Conditional Distribution
9. Joint Distribution Statistics
10. NumPy Simulation
11. Input Validation
"""

from __future__ import annotations

import numpy as np

# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def validate_pair(
    x: np.ndarray,
    y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Both variables must be 1D arrays.")

    if x.size != y.size:
        raise ValueError(
            "Both variables must have equal lengths."
        )

    if x.size < 2:
        raise ValueError(
            "At least two paired observations are required."
        )

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Variables must contain finite values.")

    return x, y


def validate_joint_distribution(
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    p = np.asarray(probabilities, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Support arrays must be one-dimensional.")

    if x.size == 0 or y.size == 0:
        raise ValueError("Support arrays cannot be empty.")

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Support values must be finite.")

    if np.unique(x).size != x.size:
        raise ValueError("X support values must be unique.")

    if np.unique(y).size != y.size:
        raise ValueError("Y support values must be unique.")

    if p.ndim != 2 or p.shape != (x.size, y.size):
        raise ValueError(
            "Joint probability matrix has an invalid shape."
        )

    if not np.all(np.isfinite(p)):
        raise ValueError("Joint probabilities must be finite.")

    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(
            "Joint probabilities must lie between 0 and 1."
        )

    if not np.isclose(
        np.sum(p),
        1.0,
        atol=1e-12,
        rtol=0.0
    ):
        raise ValueError(
            "Joint probabilities must sum to 1."
        )

    return x, y, p


def support_index(
    support: np.ndarray,
    value: float
) -> int:

    matches = np.flatnonzero(
        np.isclose(
            support,
            float(value),
            atol=1e-12,
            rtol=0.0
        )
    )

    if matches.size == 0:
        raise ValueError(
            f"Value {value} is not present in the support."
        )

    return int(matches[0])


# ============================================================
# 2. POPULATION AND SAMPLE COVARIANCE
# ============================================================

def population_covariance(
    x: np.ndarray,
    y: np.ndarray
) -> float:
    """
    Population covariance:

    Cov(X,Y) = sum((x-mu_x)*(y-mu_y)) / N
    """

    x, y = validate_pair(x, y)

    return float(
        np.mean(
            (x - np.mean(x)) * (y - np.mean(y))
        )
    )


def sample_covariance(
    x: np.ndarray,
    y: np.ndarray
) -> float:
    """
    Sample covariance:

    s_xy = sum((x-x_bar)*(y-y_bar)) / (n-1)
    """

    x, y = validate_pair(x, y)

    return float(
        np.sum(
            (x - np.mean(x)) * (y - np.mean(y))
        ) / (x.size - 1)
    )


# ============================================================
# 3. PEARSON CORRELATION
# ============================================================

def pearson_correlation(
    x: np.ndarray,
    y: np.ndarray
) -> float:
    """
    Pearson correlation coefficient:

    r = sample_covariance / (sample_std_x * sample_std_y)
    """

    x, y = validate_pair(x, y)

    std_x = np.std(x, ddof=1)
    std_y = np.std(y, ddof=1)

    if std_x == 0 or std_y == 0:
        raise ValueError(
            "Correlation is undefined for a constant variable."
        )

    correlation = sample_covariance(x, y) / (
        std_x * std_y
    )

    return float(correlation)


# ============================================================
# 4. COVARIANCE MATRIX
# ============================================================

def covariance_matrix(
    data: np.ndarray,
    ddof: int = 1
) -> np.ndarray:
    """
    Rows represent observations.
    Columns represent variables.

    ddof=0: population covariance matrix
    ddof=1: sample covariance matrix
    """

    values = np.asarray(data, dtype=float)

    if values.ndim != 2:
        raise ValueError(
            "Data must be a two-dimensional matrix."
        )

    if values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError(
            "At least two observations and two variables are required."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError("Data must contain finite values.")

    if ddof not in (0, 1):
        raise ValueError("ddof must be either 0 or 1.")

    if values.shape[0] <= ddof:
        raise ValueError("Insufficient observations for this ddof.")

    return np.cov(
        values,
        rowvar=False,
        ddof=ddof
    )


# ============================================================
# 5. JOINT PROBABILITY MASS FUNCTION
# ============================================================

def joint_pmf(
    x_value: float,
    y_value: float,
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> float:

    x, y, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    x_matches = np.flatnonzero(
        np.isclose(x, x_value, atol=1e-12, rtol=0.0)
    )

    y_matches = np.flatnonzero(
        np.isclose(y, y_value, atol=1e-12, rtol=0.0)
    )

    if x_matches.size == 0 or y_matches.size == 0:
        return 0.0

    return float(
        p[int(x_matches[0]), int(y_matches[0])]
    )


# ============================================================
# 6. MARGINAL DISTRIBUTIONS
# ============================================================

def marginal_pmf_x(
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> np.ndarray:

    _, _, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    return np.sum(p, axis=1)


def marginal_pmf_y(
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> np.ndarray:

    _, _, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    return np.sum(p, axis=0)


# ============================================================
# 7. CONDITIONAL DISTRIBUTION
# ============================================================

def conditional_pmf_y_given_x(
    x_value: float,
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> np.ndarray:
    """
    Return the full conditional PMF of Y given X=x_value.
    """

    x, _y, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    index = support_index(x, x_value)

    row = p[index, :]

    marginal_probability = float(np.sum(row))

    if marginal_probability == 0:
        raise ValueError(
            "Conditional distribution is undefined "
            "for a zero-probability conditioning event."
        )

    return row / marginal_probability


def conditional_probability_y_given_x(
    y_value: float,
    x_value: float,
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> float:

    x, y, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    x_index = support_index(x, x_value)

    y_matches = np.flatnonzero(
        np.isclose(y, y_value, atol=1e-12, rtol=0.0)
    )

    if y_matches.size == 0:
        return 0.0

    marginal_x = float(np.sum(p[x_index, :]))

    if marginal_x == 0:
        raise ValueError(
            "Conditional probability is undefined because P(X=x)=0."
        )

    return float(
        p[x_index, int(y_matches[0])] / marginal_x
    )


# ============================================================
# 8. INDEPENDENCE OF TWO DISCRETE VARIABLES
# ============================================================

def are_joint_variables_independent(
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> bool:
    """
    Independence requires:

    P(X=x,Y=y) = P(X=x)*P(Y=y)
    for every pair of support values.
    """

    _, _, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    px = np.sum(p, axis=1)
    py = np.sum(p, axis=0)

    independent_matrix = np.outer(px, py)

    return bool(
        np.allclose(
            p,
            independent_matrix,
            atol=1e-12,
            rtol=0.0
        )
    )


# ============================================================
# 9. JOINT DISTRIBUTION STATISTICS
# ============================================================

def joint_distribution_statistics(
    x_values: np.ndarray,
    y_values: np.ndarray,
    probabilities: np.ndarray
) -> dict:
    """Calculate means, variances, covariance and correlation."""

    x, y, p = validate_joint_distribution(
        x_values,
        y_values,
        probabilities
    )

    px = np.sum(p, axis=1)
    py = np.sum(p, axis=0)

    mean_x = float(np.dot(x, px))
    mean_y = float(np.dot(y, py))

    variance_x = float(
        np.dot((x - mean_x) ** 2, px)
    )

    variance_y = float(
        np.dot((y - mean_y) ** 2, py)
    )

    covariance = float(
        np.sum(
            p
            * (x[:, None] - mean_x)
            * (y[None, :] - mean_y)
        )
    )

    if variance_x == 0 or variance_y == 0:
        correlation = float("nan")
    else:
        correlation = covariance / math_sqrt_product(
            variance_x,
            variance_y
        )

    return {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "variance_x": variance_x,
        "variance_y": variance_y,
        "covariance": covariance,
        "correlation": correlation
    }


def math_sqrt_product(
    first: float,
    second: float
) -> float:
    """Square root of a non-negative product."""

    return float(np.sqrt(first * second))


# ============================================================
# 10. COVARIANCE AND CORRELATION DEMONSTRATION
# ============================================================

def demonstrate_covariance_and_correlation():

    x = np.array([1, 2, 3, 4, 5], dtype=float)

    y = np.array([2, 4, 5, 4, 5], dtype=float)

    negative_y = np.array(
        [10, 8, 6, 4, 2],
        dtype=float
    )

    cov_pop = population_covariance(x, y)
    cov_sample = sample_covariance(x, y)

    correlation = pearson_correlation(x, y)

    negative_correlation = pearson_correlation(
        x,
        negative_y
    )

    print("\n[1] COVARIANCE AND CORRELATION")

    print(f"X: {x}")
    print(f"Y: {y}")

    print(f"\nPopulation covariance: {cov_pop:.6f}")

    print(f"Sample covariance: {cov_sample:.6f}")

    print(f"Pearson correlation: {correlation:.6f}")

    print(
        f"\nNegative relationship correlation: "
        f"{negative_correlation:.6f}"
    )

    print(
        f"NumPy covariance: {np.cov(x, y, ddof=1)[0, 1]:.6f}"
    )

    print(
        f"NumPy correlation: {np.corrcoef(x, y)[0, 1]:.6f}"
    )

    assert np.isclose(cov_pop, 1.2)

    assert np.isclose(cov_sample, 1.5)

    assert np.isclose(correlation, 0.7745966692, atol=1e-9)

    assert np.isclose(negative_correlation, -1.0)


# ============================================================
# 11. COVARIANCE MATRIX DEMONSTRATION
# ============================================================

def demonstrate_covariance_matrix():

    data = np.array([
        [1, 2],
        [2, 4],
        [3, 5],
        [4, 4],
        [5, 5]
    ], dtype=float)

    matrix = covariance_matrix(data, ddof=1)

    eigenvalues = np.linalg.eigvalsh(matrix)

    print("\n[2] COVARIANCE MATRIX")

    print("Dataset: rows = observations, columns = variables")

    print("\nCovariance matrix:")

    print(matrix)

    print("\nEigenvalues:")

    print(eigenvalues)

    print("\nMatrix symmetric:", np.allclose(matrix, matrix.T))

    print(
        "Matrix positive semidefinite:",
        bool(np.all(eigenvalues >= -1e-10))
    )

    assert matrix.shape == (2, 2)

    assert np.allclose(matrix, matrix.T)

    assert np.all(eigenvalues >= -1e-10)

    assert np.allclose(
        matrix,
        np.cov(data, rowvar=False, ddof=1)
    )


# ============================================================
# 12. ZERO CORRELATION DOES NOT MEAN INDEPENDENCE
# ============================================================

def demonstrate_zero_correlation_caveat():

    x = np.array(
        [-2, -1, 0, 1, 2],
        dtype=float
    )

    y = x ** 2

    covariance = population_covariance(x, y)

    correlation = pearson_correlation(x, y)

    print("\n[3] ZERO CORRELATION VS INDEPENDENCE")

    print(f"X: {x}")

    print(f"Y = X^2: {y}")

    print(f"Population covariance: {covariance:.6f}")

    print(f"Pearson correlation: {correlation:.6f}")

    print(
        "Y is completely determined by X:",
        bool(np.array_equal(y, x ** 2))
    )

    print(
        "Conclusion: The variables are dependent "
        "despite having zero correlation."
    )

    assert np.isclose(covariance, 0.0, atol=1e-12)

    assert np.isclose(correlation, 0.0, atol=1e-12)


# ============================================================
# 13. JOINT, MARGINAL AND CONDITIONAL DISTRIBUTIONS
# ============================================================

def demonstrate_joint_distribution():

    x_values = np.array([0, 1], dtype=float)

    y_values = np.array([0, 1], dtype=float)

    probabilities = np.array([
        [0.40, 0.10],
        [0.10, 0.40]
    ])

    px = marginal_pmf_x(
        x_values,
        y_values,
        probabilities
    )

    py = marginal_pmf_y(
        x_values,
        y_values,
        probabilities
    )

    p_11 = joint_pmf(
        1,
        1,
        x_values,
        y_values,
        probabilities
    )

    conditional_y = conditional_pmf_y_given_x(
        1,
        x_values,
        y_values,
        probabilities
    )

    p_y1_given_x1 = conditional_probability_y_given_x(
        1,
        1,
        x_values,
        y_values,
        probabilities
    )

    independent = are_joint_variables_independent(
        x_values,
        y_values,
        probabilities
    )

    print("\n[4] JOINT PROBABILITY DISTRIBUTION")

    print("Joint probability matrix:")

    print("          Y=0     Y=1")

    for i, x_value in enumerate(x_values):

        print(
            f"X={int(x_value)}     "
            f"{probabilities[i, 0]:.2f}    "
            f"{probabilities[i, 1]:.2f}"
        )

    print("\nMarginal distribution of X:", px)

    print("Marginal distribution of Y:", py)

    print(f"\nP(X=1, Y=1): {p_11:.6f}")

    print("\nConditional distribution P(Y | X=1):")

    for y_value, probability in zip(
        y_values,
        conditional_y
    ):

        print(
            f"P(Y={int(y_value)} | X=1): {probability:.6f}"
        )

    print(
        f"\nP(Y=1 | X=1): {p_y1_given_x1:.6f}"
    )

    print(
        f"Are X and Y independent? {independent}"
    )

    assert np.allclose(px, [0.5, 0.5])

    assert np.allclose(py, [0.5, 0.5])

    assert np.isclose(p_11, 0.4)

    assert np.allclose(conditional_y, [0.2, 0.8])

    assert np.isclose(p_y1_given_x1, 0.8)

    assert independent is False

    stats = joint_distribution_statistics(
        x_values,
        y_values,
        probabilities
    )

    print("\nJoint distribution statistics:")

    for name, value in stats.items():

        print(f"{name}: {value:.6f}")

    assert np.isclose(stats["mean_x"], 0.5)

    assert np.isclose(stats["mean_y"], 0.5)

    assert np.isclose(stats["covariance"], 0.15)

    assert np.isclose(stats["correlation"], 0.6)


# ============================================================
# 14. NUMPY SIMULATION
# ============================================================

def demonstrate_numpy_simulation():

    rng = np.random.default_rng(seed=42)

    number_of_samples = 200_000

    x_values = np.array([0, 1])

    y_values = np.array([0, 1])

    probabilities = np.array([
        [0.40, 0.10],
        [0.10, 0.40]
    ])

    # Sample flattened joint distribution.

    sampled_indices = rng.choice(
        probabilities.size,
        size=number_of_samples,
        p=probabilities.ravel()
    )

    # Convert flattened indices into X and Y indices.

    number_of_y_values = len(y_values)

    x_samples = x_values[
        sampled_indices // number_of_y_values
    ]

    y_samples = y_values[
        sampled_indices % number_of_y_values
    ]

    empirical_covariance = float(
        np.cov(
            x_samples,
            y_samples,
            ddof=1
        )[0, 1]
    )

    empirical_correlation = float(
        np.corrcoef(x_samples, y_samples)[0, 1]
    )

    empirical_mean_x = float(np.mean(x_samples))

    empirical_mean_y = float(np.mean(y_samples))

    theoretical_stats = joint_distribution_statistics(
        x_values,
        y_values,
        probabilities
    )

    print("\n[5] NUMPY JOINT DISTRIBUTION SIMULATION")

    print(f"Number of samples: {number_of_samples:,}")

    print(
        f"Theoretical mean X: "
        f"{theoretical_stats['mean_x']:.6f}"
    )

    print(f"Empirical mean X: {empirical_mean_x:.6f}")

    print(
        f"\nTheoretical mean Y: "
        f"{theoretical_stats['mean_y']:.6f}"
    )

    print(f"Empirical mean Y: {empirical_mean_y:.6f}")

    print(
        f"\nTheoretical covariance: "
        f"{theoretical_stats['covariance']:.6f}"
    )

    print(
        f"Empirical covariance: {empirical_covariance:.6f}"
    )

    print(
        f"\nTheoretical correlation: "
        f"{theoretical_stats['correlation']:.6f}"
    )

    print(
        f"Empirical correlation: {empirical_correlation:.6f}"
    )

    assert abs(empirical_mean_x - 0.5) < 0.01

    assert abs(empirical_mean_y - 0.5) < 0.01

    assert abs(
        empirical_covariance - 0.15
    ) < 0.01

    assert abs(
        empirical_correlation - 0.6
    ) < 0.02


# ============================================================
# 15. INPUT VALIDATION
# ============================================================

def demonstrate_input_validation():

    invalid_cases = [

        (
            "Unequal paired array lengths",
            lambda: population_covariance(
                np.array([1, 2]),
                np.array([1, 2, 3])
            )
        ),

        (
            "Non-finite paired data",
            lambda: sample_covariance(
                np.array([1, np.nan, 3]),
                np.array([2, 3, 4])
            )
        ),

        (
            "Constant variable correlation",
            lambda: pearson_correlation(
                np.array([1, 1, 1]),
                np.array([2, 3, 4])
            )
        ),

        (
            "Invalid covariance matrix input",
            lambda: covariance_matrix(
                np.array([1, 2, 3])
            )
        ),

        (
            "Joint probabilities not summing to 1",
            lambda: validate_joint_distribution(
                np.array([0, 1]),
                np.array([0, 1]),
                np.array([[0.2, 0.2], [0.2, 0.2]])
            )
        ),

        (
            "Negative joint probability",
            lambda: validate_joint_distribution(
                np.array([0, 1]),
                np.array([0, 1]),
                np.array([[0.5, 0.6], [-0.1, 0.0]])
            )
        ),

        (
            "Zero probability conditioning event",
            lambda: conditional_pmf_y_given_x(
                0,
                np.array([0, 1]),
                np.array([0, 1]),
                np.array([[0.0, 0.0], [0.5, 0.5]])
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

    print("PROBABILITY & STATISTICS - LESSON 07")

    print("COVARIANCE, CORRELATION AND JOINT DISTRIBUTIONS")

    print("=" * 70)

    demonstrate_covariance_and_correlation()

    demonstrate_covariance_matrix()

    demonstrate_zero_correlation_caveat()

    demonstrate_joint_distribution()

    demonstrate_numpy_simulation()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL COVARIANCE, CORRELATION AND JOINT "
        "DISTRIBUTION CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

