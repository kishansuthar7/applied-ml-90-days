"""
MATHEMATICS FOR MACHINE LEARNING
PROBABILITY & STATISTICS - LESSON 01
PROBABILITY FUNDAMENTALS

Topics:
1. Random experiments, outcomes and sample spaces
2. Events and event operations
3. Classical probability
4. Probability axioms
5. Complement and addition rules
6. Theoretical vs empirical probability
7. Reproducible NumPy simulations
"""

from collections.abc import Set as AbstractSet

import numpy as np


def classical_probability(event: AbstractSet, sample_space: AbstractSet) -> float:
    """Calculate probability for a finite, equally likely sample space."""
    if not isinstance(sample_space, AbstractSet) or not isinstance(event, AbstractSet):
        raise TypeError("event and sample_space must be sets.")

    if len(sample_space) == 0:
        raise ValueError("sample_space cannot be empty.")

    if not event.issubset(sample_space):
        raise ValueError("Every outcome in event must belong to sample_space.")

    return len(event) / len(sample_space)


def print_event_probability(name: str, event: AbstractSet, sample_space: AbstractSet) -> float:
    """Print an event and its classical probability."""
    probability = classical_probability(event, sample_space)
    print(f"{name}")
    print(f"  Outcomes: {sorted(event)}")
    print(f"  Probability: {len(event)}/{len(sample_space)} = {probability:.6f}")
    return probability


def demonstrate_random_experiments() -> None:
    """Introduce experiments, outcomes, sample spaces and events."""
    print("\n[1] RANDOM EXPERIMENTS, OUTCOMES AND SAMPLE SPACES")

    coin_space = {"H", "T"}
    head_event = {"H"}
    tail_event = {"T"}

    print(f"Coin sample space: {sorted(coin_space)}")
    print_event_probability("Event: getting Heads", head_event, coin_space)
    print_event_probability("Event: getting Tails", tail_event, coin_space)

    two_coin_space = {
        ("H", "H"),
        ("H", "T"),
        ("T", "H"),
        ("T", "T"),
    }
    at_least_one_head = {
        outcome for outcome in two_coin_space if "H" in outcome
    }

    print(f"\nTwo-coin sample space: {sorted(two_coin_space)}")
    p_at_least_one_head = print_event_probability(
        "Event: at least one Head in two tosses",
        at_least_one_head,
        two_coin_space,
    )

    assert np.isclose(p_at_least_one_head, 3 / 4)


def demonstrate_classical_probability_and_event_operations() -> None:
    """Demonstrate event intersection, union and addition rule."""
    print("\n[2] CLASSICAL PROBABILITY AND EVENT OPERATIONS")

    sample_space = set(range(1, 7))
    even_numbers = {2, 4, 6}
    greater_than_four = {5, 6}

    intersection = even_numbers & greater_than_four
    union = even_numbers | greater_than_four

    p_even = print_event_probability("Event A: rolling an even number", even_numbers, sample_space)
    p_greater_four = print_event_probability(
        "Event B: rolling a number greater than 4",
        greater_than_four,
        sample_space,
    )
    p_intersection = print_event_probability(
        "Intersection A ∩ B: both conditions are true",
        intersection,
        sample_space,
    )
    p_union = print_event_probability(
        "Union A ∪ B: at least one condition is true",
        union,
        sample_space,
    )

    # General addition rule: P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
    addition_rule_result = p_even + p_greater_four - p_intersection

    print(f"\nAddition rule result: {addition_rule_result:.6f}")
    print(f"Direct union probability: {p_union:.6f}")

    assert np.isclose(p_even, 3 / 6)
    assert np.isclose(p_greater_four, 2 / 6)
    assert np.isclose(p_intersection, 1 / 6)
    assert np.isclose(p_union, 4 / 6)
    assert np.isclose(addition_rule_result, p_union)


def demonstrate_probability_axioms_and_complement() -> None:
    """Verify the three probability axioms and complement rule."""
    print("\n[3] PROBABILITY AXIOMS AND COMPLEMENT RULE")

    sample_space = set(range(1, 7))
    even_event = {2, 4, 6}
    odd_event = {1, 3, 5}
    impossible_event = set()
    certain_event = sample_space
    not_even_event = sample_space - even_event

    p_even = classical_probability(even_event, sample_space)
    p_odd = classical_probability(odd_event, sample_space)
    p_impossible = classical_probability(impossible_event, sample_space)
    p_certain = classical_probability(certain_event, sample_space)
    p_not_even = classical_probability(not_even_event, sample_space)

    print(f"Axiom 1 — Non-negativity: P(A) = {p_even:.6f} >= 0")
    print(f"Axiom 2 — Normalization: P(S) = {p_certain:.6f}")
    print(f"Axiom 3 — Additivity for disjoint events: P(odd ∪ even) = {p_odd + p_even:.6f}")
    print(f"Impossible event: P(∅) = {p_impossible:.6f}")
    print(f"Complement: P(not A) = {p_not_even:.6f}")
    print(f"Complement check: P(A) + P(not A) = {p_even + p_not_even:.6f}")

    assert p_even >= 0
    assert np.isclose(p_certain, 1.0)
    assert np.isclose(p_odd + p_even, 1.0)
    assert np.isclose(p_impossible, 0.0)
    assert np.isclose(p_even + p_not_even, 1.0)


def demonstrate_theoretical_vs_empirical_probability() -> None:
    """Compare exact probabilities with reproducible simulations."""
    print("\n[4] THEORETICAL VS EMPIRICAL PROBABILITY")

    rng = np.random.default_rng(seed=42)
    number_of_trials = 100_000

    # Simulate one fair coin toss per trial: 1 = Heads, 0 = Tails.
    coin_results = rng.integers(0, 2, size=number_of_trials)
    empirical_heads = np.mean(coin_results == 1)
    theoretical_heads = 1 / 2

    # Simulate one fair six-sided die roll per trial.
    die_results = rng.integers(1, 7, size=number_of_trials)
    empirical_even = np.mean(die_results % 2 == 0)
    theoretical_even = 3 / 6

    empirical_greater_four = np.mean(die_results > 4)
    theoretical_greater_four = 2 / 6

    print(f"Number of trials: {number_of_trials:,}")
    print(f"Coin — theoretical P(Heads): {theoretical_heads:.6f}")
    print(f"Coin — empirical P(Heads):   {empirical_heads:.6f}")
    print(f"Die — theoretical P(Even):   {theoretical_even:.6f}")
    print(f"Die — empirical P(Even):     {empirical_even:.6f}")
    print(f"Die — theoretical P(> 4):    {theoretical_greater_four:.6f}")
    print(f"Die — empirical P(> 4):      {empirical_greater_four:.6f}")

    # With 100,000 trials, these tolerances are conservative for these events.
    assert abs(empirical_heads - theoretical_heads) < 0.01
    assert abs(empirical_even - theoretical_even) < 0.01
    assert abs(empirical_greater_four - theoretical_greater_four) < 0.01


def demonstrate_validation() -> None:
    """Check that invalid probability inputs are rejected."""
    print("\n[5] INPUT VALIDATION")

    try:
        classical_probability({7}, {1, 2, 3, 4, 5, 6})
    except ValueError:
        print("Invalid event outside sample space: correctly rejected.")
    else:
        raise AssertionError("An event outside the sample space was accepted.")

    try:
        classical_probability(set(), set())
    except ValueError:
        print("Empty sample space: correctly rejected.")
    else:
        raise AssertionError("An empty sample space was accepted.")


def main() -> None:
    print("=" * 70)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("PROBABILITY & STATISTICS - LESSON 01")
    print("PROBABILITY FUNDAMENTALS")
    print("=" * 70)

    demonstrate_random_experiments()
    demonstrate_classical_probability_and_event_operations()
    demonstrate_probability_axioms_and_complement()
    demonstrate_theoretical_vs_empirical_probability()
    demonstrate_validation()

    print("\n" + "=" * 70)
    print("ALL PROBABILITY FUNDAMENTALS CHECKS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    main()
