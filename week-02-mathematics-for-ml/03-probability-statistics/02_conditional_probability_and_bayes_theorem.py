
"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 02

CONDITIONAL PROBABILITY AND BAYES' THEOREM

Topics:
1. Conditional Probability
2. Multiplication Rule
3. Independent and Dependent Events
4. Law of Total Probability
5. Bayes' Theorem
6. Base Rate Effect
7. NumPy Simulation
8. Input Validation
"""

from __future__ import annotations

import math

import numpy as np

# ============================================================
# 1. INPUT VALIDATION
# ============================================================

def validate_probability(
    value: float,
    name: str = "probability"
) -> float:
    """Validate probability within [0, 1]."""

    probability = float(value)

    if not math.isfinite(probability):
        raise ValueError(f"{name} must be finite.")

    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must lie between 0 and 1.")

    return probability


# ============================================================
# 2. CONDITIONAL PROBABILITY
# ============================================================

def conditional_probability(
    joint_probability: float,
    condition_probability: float
) -> float:
    """
    Calculate:

    P(A | B) = P(A intersection B) / P(B)
    """

    joint = validate_probability(
        joint_probability,
        "joint_probability"
    )

    condition = validate_probability(
        condition_probability,
        "condition_probability"
    )

    if condition == 0.0:
        raise ValueError(
            "Conditional probability is undefined when P(B) = 0."
        )

    if joint > condition + 1e-12:
        raise ValueError(
            "P(A intersection B) cannot exceed P(B)."
        )

    return joint / condition


# ============================================================
# 3. CHECK EVENT INDEPENDENCE
# ============================================================

def events_are_independent(
    probability_a: float,
    probability_b: float,
    probability_intersection: float,
    tolerance: float = 1e-12
) -> bool:
    """
    Two events are independent when:

    P(A intersection B) = P(A) * P(B)
    """

    p_a = validate_probability(probability_a, "probability_a")
    p_b = validate_probability(probability_b, "probability_b")

    p_intersection = validate_probability(
        probability_intersection,
        "probability_intersection"
    )

    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "Tolerance must be finite and non-negative."
        )

    return math.isclose(
        p_intersection,
        p_a * p_b,
        rel_tol=0.0,
        abs_tol=tolerance
    )


# ============================================================
# 4. LAW OF TOTAL PROBABILITY
# ============================================================

def total_probability(
    prior_probabilities: np.ndarray,
    conditional_probabilities: np.ndarray
) -> float:
    """
    Calculate:

    P(E) = sum P(H_i) * P(E | H_i)

    H_i must form a mutually exclusive and exhaustive partition.
    """

    priors = np.asarray(
        prior_probabilities,
        dtype=float
    )

    likelihoods = np.asarray(
        conditional_probabilities,
        dtype=float
    )

    if priors.ndim != 1 or likelihoods.ndim != 1:
        raise ValueError(
            "Inputs must be one-dimensional arrays."
        )

    if priors.size == 0 or priors.size != likelihoods.size:
        raise ValueError(
            "Inputs must be non-empty and have equal lengths."
        )

    if not np.all(np.isfinite(priors)):
        raise ValueError("Prior probabilities must be finite.")

    if not np.all(np.isfinite(likelihoods)):
        raise ValueError(
            "Conditional probabilities must be finite."
        )

    if np.any(priors < 0) or np.any(priors > 1):
        raise ValueError(
            "Prior probabilities must lie between 0 and 1."
        )

    if np.any(likelihoods < 0) or np.any(likelihoods > 1):
        raise ValueError(
            "Conditional probabilities must lie between 0 and 1."
        )

    if not np.isclose(priors.sum(), 1.0, atol=1e-12):
        raise ValueError(
            "Prior probabilities must sum to 1."
        )

    return float(np.dot(priors, likelihoods))


# ============================================================
# 5. BAYES' THEOREM
# ============================================================

def bayes_posterior(
    prior_probability: float,
    likelihood: float,
    evidence_probability: float
) -> float:
    """
    Calculate:

    P(H | E) = P(E | H) * P(H) / P(E)
    """

    prior = validate_probability(
        prior_probability,
        "prior_probability"
    )

    likelihood_value = validate_probability(
        likelihood,
        "likelihood"
    )

    evidence = validate_probability(
        evidence_probability,
        "evidence_probability"
    )

    if evidence == 0.0:
        raise ValueError(
            "Bayes' theorem is undefined when P(E) = 0."
        )

    numerator = prior * likelihood_value

    if numerator > evidence + 1e-12:
        raise ValueError(
            "P(H) * P(E | H) cannot exceed P(E)."
        )

    return numerator / evidence


# ============================================================
# 6. CONDITIONAL PROBABILITY — DICE EXAMPLE
# ============================================================

def demonstrate_conditional_probability():

    sample_space = set(range(1, 7))

    # Event A: even number
    event_a = {2, 4, 6}

    # Event B: number greater than 3
    event_b = {4, 5, 6}

    # Both events occur
    intersection = event_a & event_b

    p_a = len(event_a) / len(sample_space)
    p_b = len(event_b) / len(sample_space)

    p_intersection = (
        len(intersection) / len(sample_space)
    )

    p_a_given_b = conditional_probability(
        p_intersection,
        p_b
    )

    p_b_given_a = conditional_probability(
        p_intersection,
        p_a
    )

    print("\n[1] CONDITIONAL PROBABILITY — DICE EXAMPLE")

    print(f"Sample space: {sorted(sample_space)}")
    print(f"A = Even number: {sorted(event_a)}")
    print(f"B = Number greater than 3: {sorted(event_b)}")

    print(f"Intersection: {sorted(intersection)}")

    print(f"P(A): {p_a:.6f}")
    print(f"P(B): {p_b:.6f}")

    print(f"P(A intersection B): {p_intersection:.6f}")

    print(f"P(A | B): {p_a_given_b:.6f}")
    print(f"P(B | A): {p_b_given_a:.6f}")

    assert np.isclose(p_a_given_b, 2 / 3)
    assert np.isclose(p_b_given_a, 2 / 3)


# ============================================================
# 7. MULTIPLICATION RULE AND INDEPENDENCE
# ============================================================

def demonstrate_multiplication_and_independence():

    # Dependent events: Dice example

    p_b = 0.5
    p_a_given_b = 2 / 3

    joint_probability = p_a_given_b * p_b
    direct_probability = 2 / 6

    # Independent events:
    # Head on coin AND Even on dice

    p_heads = 0.5
    p_even = 0.5
    p_heads_and_even = 1 / 4

    independent = events_are_independent(
        p_heads,
        p_even,
        p_heads_and_even
    )

    # Dice events: Even and greater than 3

    dice_independent = events_are_independent(
        probability_a=0.5,
        probability_b=0.5,
        probability_intersection=1 / 3
    )

    print("\n[2] MULTIPLICATION RULE AND INDEPENDENCE")

    print(
        "P(A intersection B) = P(A | B) * P(B)"
    )

    print(
        f"Conditional calculation: {joint_probability:.6f}"
    )

    print(
        f"Direct calculation: {direct_probability:.6f}"
    )

    print(
        f"Coin Head and Dice Even independent: {independent}"
    )

    print(
        f"Dice Even and >3 independent: {dice_independent}"
    )

    assert np.isclose(
        joint_probability,
        direct_probability
    )

    assert independent is True
    assert dice_independent is False


# ============================================================
# 8. LAW OF TOTAL PROBABILITY — FACTORY EXAMPLE
# ============================================================

def demonstrate_total_probability():

    # Factory A produces 60%
    # Factory B produces 40%

    priors = np.array([0.60, 0.40])

    # Defect rate:
    # Factory A = 1%
    # Factory B = 3%

    defect_rates = np.array([0.01, 0.03])

    overall_defect_probability = total_probability(
        priors,
        defect_rates
    )

    # Probability that defective item came from Factory B

    factory_b_posterior = bayes_posterior(
        prior_probability=0.40,
        likelihood=0.03,
        evidence_probability=overall_defect_probability
    )

    print("\n[3] LAW OF TOTAL PROBABILITY")

    print("Factory A production share: 60%")
    print("Factory A defect rate: 1%")

    print("Factory B production share: 40%")
    print("Factory B defect rate: 3%")

    print(
        "Overall defect probability:",
        f"{overall_defect_probability:.6f}"
    )

    print(
        "P(Factory B | defective):",
        f"{factory_b_posterior:.6f}"
    )

    assert np.isclose(
        overall_defect_probability,
        0.018
    )

    assert np.isclose(
        factory_b_posterior,
        2 / 3
    )


# ============================================================
# 9. BAYES' THEOREM — MEDICAL TEST EXAMPLE
# ============================================================

def demonstrate_bayes_theorem():

    # Hypothetical medical testing scenario

    prior_disease = 0.01

    sensitivity = 0.95

    false_positive_rate = 0.05

    # Disease / No disease priors

    priors = np.array([
        prior_disease,
        1 - prior_disease
    ])

    # Positive test probability in each case

    likelihoods = np.array([
        sensitivity,
        false_positive_rate
    ])

    probability_positive = total_probability(
        priors,
        likelihoods
    )

    posterior = bayes_posterior(
        prior_probability=prior_disease,
        likelihood=sensitivity,
        evidence_probability=probability_positive
    )

    joint_probability = (
        prior_disease * sensitivity
    )

    print("\n[4] BAYES' THEOREM — MEDICAL TEST")

    print(
        f"Prior disease probability: {prior_disease:.6f}"
    )

    print(
        f"Sensitivity: {sensitivity:.6f}"
    )

    print(
        f"False positive rate: {false_positive_rate:.6f}"
    )

    print(
        f"P(positive test): {probability_positive:.6f}"
    )

    print(
        f"P(disease and positive): {joint_probability:.6f}"
    )

    print(
        f"P(disease | positive): {posterior:.6f}"
    )

    print(
        f"Posterior percentage: {posterior:.2%}"
    )

    print("\nInterpretation:")

    print(
        "A test with 95% sensitivity does not automatically "
        "mean a positive result gives a 95% disease probability."
    )

    print(
        "Prior prevalence and false-positive rate also matter."
    )

    assert np.isclose(probability_positive, 0.059)

    assert np.isclose(
        posterior,
        0.16101694915254236
    )


# ============================================================
# 10. NUMPY SIMULATION OF BAYESIAN UPDATING
# ============================================================

def simulate_bayes_example(
    number_of_trials: int = 500_000
):

    if (
        isinstance(number_of_trials, bool)
        or not isinstance(number_of_trials, int)
    ):
        raise ValueError(  # noqa: TRY004
            "number_of_trials must be a positive integer."
        )

    if number_of_trials <= 0:
        raise ValueError(
            "number_of_trials must be a positive integer."
        )

    rng = np.random.default_rng(seed=42)

    prevalence = 0.01
    sensitivity = 0.95
    false_positive_rate = 0.05

    # Generate disease status

    has_disease = (
        rng.random(number_of_trials) < prevalence
    )

    test_positive = np.zeros(
        number_of_trials,
        dtype=bool
    )

    disease_count = int(np.sum(has_disease))

    healthy_count = (
        number_of_trials - disease_count
    )

    # Generate positive test results for diseased people

    test_positive[has_disease] = (
        rng.random(disease_count) < sensitivity
    )

    # Generate false positives for healthy people

    test_positive[~has_disease] = (
        rng.random(healthy_count) < false_positive_rate
    )

    positive_count = int(np.sum(test_positive))

    if positive_count == 0:
        raise RuntimeError(
            "Simulation produced no positive tests."
        )

    empirical_positive_probability = (
        positive_count / number_of_trials
    )

    empirical_posterior = float(
        np.mean(has_disease[test_positive])
    )

    theoretical_positive_probability = 0.059

    theoretical_posterior = (
        0.16101694915254236
    )

    print("\n[5] NUMPY SIMULATION")

    print(
        f"Simulated people: {number_of_trials:,}"
    )

    print(
        f"People with disease: {disease_count:,}"
    )

    print(
        f"Positive test results: {positive_count:,}"
    )

    print(
        "P(positive) theoretical:",
        f"{theoretical_positive_probability:.6f}"
    )

    print(
        "P(positive) empirical:",
        f"{empirical_positive_probability:.6f}"
    )

    print(
        "P(disease | positive) theoretical:",
        f"{theoretical_posterior:.6f}"
    )

    print(
        "P(disease | positive) empirical:",
        f"{empirical_posterior:.6f}"
    )

    # Simulation values should be close to theory.

    assert abs(
        empirical_positive_probability
        - theoretical_positive_probability
    ) < 0.003

    assert abs(
        empirical_posterior
        - theoretical_posterior
    ) < 0.025


# ============================================================
# 11. INPUT VALIDATION TESTS
# ============================================================

def demonstrate_input_validation():

    print("\n[6] INPUT VALIDATION")

    invalid_cases = [

        (
            "Probability above 1",
            lambda: validate_probability(1.2)
        ),

        (
            "Negative probability",
            lambda: validate_probability(-0.1)
        ),

        (
            "Zero conditioning probability",
            lambda: conditional_probability(0.0, 0.0)
        ),

        (
            "Invalid prior probabilities",
            lambda: total_probability(
                np.array([0.2, 0.2]),
                np.array([0.1, 0.2])
            )
        ),

        (
            "Zero evidence probability",
            lambda: bayes_posterior(0.5, 0.5, 0.0)
        )

    ]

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
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print("MATHEMATICS FOR MACHINE LEARNING")
    print("PROBABILITY & STATISTICS - LESSON 02")

    print("CONDITIONAL PROBABILITY AND BAYES' THEOREM")

    print("=" * 70)

    demonstrate_conditional_probability()

    demonstrate_multiplication_and_independence()

    demonstrate_total_probability()

    demonstrate_bayes_theorem()

    simulate_bayes_example()

    demonstrate_input_validation()

    print("\n" + "=" * 70)

    print(
        "ALL CONDITIONAL PROBABILITY AND BAYES' "
        "THEOREM CHECKS PASSED!"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
