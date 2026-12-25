
"""
Lesson 04: Linear Independence, Span and Basis

Mathematics for Machine Learning.

Topics:
1. Linear combinations
2. Span membership
3. Linear independence
4. Linear dependence
5. Basis verification
6. Vector space dimensions
7. Matrix rank applications
"""

import numpy as np


def validate_vector(vector, name="vector"):
    """Convert input into a valid one-dimensional numerical vector."""

    try:
        vector = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must contain numerical values."
        ) from exc

    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if vector.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain finite values.")

    return vector


def build_vector_matrix(vectors):
    """Arrange vectors as columns of a matrix."""

    if not vectors:
        raise ValueError("At least one vector is required.")

    validated = [
        validate_vector(vector, f"vector_{i}")
        for i, vector in enumerate(vectors)
    ]

    dimensions = {vector.size for vector in validated}

    if len(dimensions) != 1:
        raise ValueError("All vectors must have equal dimensions.")

    return np.column_stack(validated)


def linear_combination(vectors, coefficients):
    """Calculate a linear combination of given vectors."""

    A = build_vector_matrix(vectors)

    coefficients = np.asarray(coefficients, dtype=np.float64)

    if coefficients.ndim != 1:
        raise ValueError("Coefficients must be one-dimensional.")

    if coefficients.size != A.shape[1]:
        raise ValueError(
            "Number of coefficients must match number of vectors."
        )

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Coefficients must be finite.")

    return A @ coefficients


def independence_report(vectors):
    """Determine whether the supplied vectors are linearly independent."""

    A = build_vector_matrix(vectors)

    rank = int(np.linalg.matrix_rank(A))
    number_of_vectors = A.shape[1]

    return {
        "matrix": A,
        "rank": rank,
        "number_of_vectors": number_of_vectors,
        "independent": rank == number_of_vectors,
        "dependent": rank < number_of_vectors,
    }


def vector_in_span(vectors, target):
    """Check whether target belongs to the span of given vectors."""

    A = build_vector_matrix(vectors)
    target = validate_vector(target, "target")

    if target.size != A.shape[0]:
        raise ValueError(
            "Target and input vectors must have equal dimensions."
        )

    augmented = np.column_stack((A, target))

    original_rank = np.linalg.matrix_rank(A)
    augmented_rank = np.linalg.matrix_rank(augmented)

    return original_rank == augmented_rank


def is_basis(vectors, space_dimension):
    """Check whether vectors form a basis of R^space_dimension."""

    if (
        isinstance(space_dimension, bool)
        or not isinstance(space_dimension, int)
        or space_dimension <= 0
    ):
        raise ValueError("Space dimension must be a positive integer.")

    A = build_vector_matrix(vectors)

    if A.shape[0] != space_dimension:
        return False

    rank = np.linalg.matrix_rank(A)

    return (
        A.shape[1] == space_dimension
        and rank == space_dimension
    )


def run_demonstration():
    """Demonstrate all concepts with numerical examples."""

    print("=" * 60)
    print(" MATHEMATICS FOR MACHINE LEARNING")
    print(" LESSON 04: INDEPENDENCE, SPAN AND BASIS")
    print("=" * 60)

    # 1. Linear combination

    print("\n[1] LINEAR COMBINATION")

    a = np.array([1, 2])
    b = np.array([3, 1])

    result = linear_combination([a, b], [2, 3])

    print("Vector A:", a)
    print("Vector B:", b)
    print("2A + 3B:", result)

    # 2. Independent vectors

    print("\n[2] LINEAR INDEPENDENCE")

    independent_vectors = [
        np.array([1, 2]),
        np.array([3, 1])
    ]

    report = independence_report(independent_vectors)

    print("Matrix:")
    print(report["matrix"])
    print("Rank:", report["rank"])
    print("Number of vectors:", report["number_of_vectors"])
    print("Independent:", report["independent"])

    # 3. Dependent vectors

    print("\n[3] LINEAR DEPENDENCE")

    dependent_vectors = [
        np.array([1, 2]),
        np.array([2, 4])
    ]

    report = independence_report(dependent_vectors)

    print("Matrix:")
    print(report["matrix"])
    print("Rank:", report["rank"])
    print("Number of vectors:", report["number_of_vectors"])
    print("Dependent:", report["dependent"])

    # 4. Span membership

    print("\n[4] SPAN MEMBERSHIP")

    basis_vectors = [
        np.array([1, 0]),
        np.array([0, 1])
    ]

    target = np.array([5, 7])

    print("Target:", target)
    print(
        "Target belongs to span:",
        vector_in_span(basis_vectors, target)
    )

    # 5. A vector outside the span of one vector

    print("\n[5] SINGLE VECTOR SPAN")

    one_vector = [np.array([1, 2])]

    print(
        "Target [2, 4] in span:",
        vector_in_span(one_vector, [2, 4])
    )

    print(
        "Target [1, 0] in span:",
        vector_in_span(one_vector, [1, 0])
    )

    # 6. Basis verification

    print("\n[6] BASIS VERIFICATION")

    standard_basis = [
        np.array([1, 0]),
        np.array([0, 1])
    ]

    print(
        "Standard basis of R2:",
        is_basis(standard_basis, space_dimension=2)
    )

    # 7. Independent but not a basis of R3

    print("\n[7] INDEPENDENT BUT NOT A BASIS")

    two_vectors_in_r3 = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0])
    ]

    print(
        "Basis of R3:",
        is_basis(two_vectors_in_r3, space_dimension=3)
    )

    # 8. Dependent but spanning set

    print("\n[8] SPANNING SET WITH REDUNDANT VECTOR")

    spanning_set = [
        np.array([1, 0]),
        np.array([0, 1]),
        np.array([1, 1])
    ]

    report = independence_report(spanning_set)

    print("Rank:", report["rank"])
    print("Number of vectors:", report["number_of_vectors"])
    print("Independent:", report["independent"])

    print(
        "Spans R2:",
        report["rank"] == 2
    )

    # 9. Self-checks

    assert np.allclose(result, [11, 7])

    assert independence_report(
        independent_vectors
    )["independent"]

    assert independence_report(
        dependent_vectors
    )["dependent"]

    assert vector_in_span(basis_vectors, [5, 7])

    assert vector_in_span(one_vector, [2, 4])

    assert not vector_in_span(one_vector, [1, 0])

    assert is_basis(standard_basis, 2)

    assert not is_basis(two_vectors_in_r3, 3)

    assert not independence_report(spanning_set)["independent"]

    print("\n" + "=" * 60)
    print("ALL LINEAR ALGEBRA CHECKS PASSED!")
    print("=" * 60)


if __name__ == "__main__":
    run_demonstration()
