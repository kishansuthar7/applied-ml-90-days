
"""
Lesson 05: Vector Spaces and Subspaces

Mathematics for Machine Learning.

Topics:
1. Vector space examples
2. Linear combination
3. Subspace membership
4. Zero vector condition
5. Addition closure
6. Scalar multiplication closure
7. Subspace verification for line equations
8. Invalid subspace examples
9. Span and subspace relationship
"""

import numpy as np

TOLERANCE = 1e-9


def validate_vector(vector, name="vector"):
    """Validate a finite one-dimensional numerical vector."""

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


def linear_combination(u, v, alpha, beta):
    """Calculate alpha*u + beta*v."""

    u = validate_vector(u, "u")
    v = validate_vector(v, "v")

    if u.shape != v.shape:
        raise ValueError("Vectors must have the same dimensions.")

    if not np.isfinite(alpha) or not np.isfinite(beta):
        raise ValueError("Coefficients must be finite.")

    return alpha * u + beta * v


def is_on_line(point, a, b, c, tolerance=TOLERANCE):
    """
    Check whether a 2D point satisfies:

        a*x + b*y = c
    """

    point = validate_vector(point, "point")

    if point.size != 2:
        raise ValueError("Point must contain exactly two components.")

    values = np.array([a, b, c], dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("Line coefficients must be finite.")

    x, y = point

    return bool(
        np.isclose(
            a * x + b * y,
            c,
            atol=tolerance,
            rtol=0.0
        )
    )


def line_is_subspace(a, b, c, tolerance=TOLERANCE):
    """
    Determine whether the solution set of

        a*x + b*y = c

    is a subspace of R2.

    For a non-degenerate line, it must pass through the origin.
    The equation 0*x + 0*y = 0 represents all of R2.
    """

    coefficients = np.array([a, b, c], dtype=float)

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Line coefficients must be finite.")

    if np.isclose(a, 0, atol=tolerance) and np.isclose(
        b, 0, atol=tolerance
    ):
        return bool(np.isclose(c, 0, atol=tolerance))

    # A line is a subspace only if it passes through the origin.
    return bool(np.isclose(c, 0, atol=tolerance))


def check_sample_closure(vectors, scalars, membership_function):
    """
    Demonstrate closure over selected test cases.

    This is a numerical illustration, not a formal proof
    for an arbitrary mathematical set.
    """

    vectors = [
        validate_vector(v, "sample vector")
        for v in vectors
    ]

    # Check zero vector.
    zero = np.zeros_like(vectors[0])

    if not membership_function(zero):
        return False

    # Check scalar multiplication.
    for vector in vectors:
        for scalar in scalars:
            result = scalar * vector

            if not membership_function(result):
                return False

    # Check pairwise addition.
    for u in vectors:
        for v in vectors:
            result = u + v

            if not membership_function(result):
                return False

    return True


def main():
    print("=" * 65)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 05: VECTOR SPACES AND SUBSPACES")
    print("=" * 65)

    # 1. Linear combination.

    print("\n[1] LINEAR COMBINATION")

    u = np.array([1, 2])
    v = np.array([3, 1])

    result = linear_combination(u, v, 2, 3)

    print("Vector U:", u)
    print("Vector V:", v)
    print("2U + 3V:", result)

    # 2. Subspace: y = 2x.
    # Equivalent equation: 2x - y = 0.

    print("\n[2] LINE THROUGH ORIGIN")

    print(
        "Contains zero:",
        is_on_line([0, 0], 2, -1, 0)
    )

    print(
        "Contains [1, 2]:",
        is_on_line([1, 2], 2, -1, 0)
    )

    print(
        "Contains [2, 4]:",
        is_on_line([2, 4], 2, -1, 0)
    )

    print(
        "Is subspace:",
        line_is_subspace(2, -1, 0)
    )

    # 3. Verify sample closure.

    print("\n[3] SAMPLE CLOSURE CHECK")

    line_membership = lambda point: is_on_line(
        point, 2, -1, 0
    )

    samples = [
        np.array([1, 2]),
        np.array([3, 6]),
        np.array([-2, -4])
    ]

    print(
        "Addition and scalar closure on samples:",
        check_sample_closure(
            samples,
            [-2, 0, 1, 3],
            line_membership
        )
    )

    # 4. Shifted line: y = 2x + 1.
    # Equivalent equation: 2x - y = -1.

    print("\n[4] SHIFTED LINE")

    print(
        "Contains zero:",
        is_on_line([0, 0], 2, -1, -1)
    )

    print(
        "Is subspace:",
        line_is_subspace(2, -1, -1)
    )

    # 5. Another valid subspace: x + y = 0.

    print("\n[5] ANOTHER SUBSPACE")

    print(
        "Contains [1, -1]:",
        is_on_line([1, -1], 1, 1, 0)
    )

    print(
        "Is subspace:",
        line_is_subspace(1, 1, 0)
    )

    # 6. Union of two axes: x*y = 0.

    print("\n[6] UNION OF TWO AXES")

    u = np.array([1, 0])
    v = np.array([0, 1])

    union_membership = lambda point: bool(
        np.isclose(point[0] * point[1], 0)
    )

    print("U belongs:", union_membership(u))
    print("V belongs:", union_membership(v))

    result = u + v

    print("U + V:", result)
    print("U + V belongs:", union_membership(result))

    # 7. Span of two standard basis vectors.

    print("\n[7] SPAN OF STANDARD BASIS")

    e1 = np.array([1, 0])
    e2 = np.array([0, 1])

    target = linear_combination(e1, e2, 5, 7)

    print("5e1 + 7e2:", target)

    # 8. Self-checks.

    assert np.allclose(result, [1, 1])

    assert np.allclose(
        linear_combination([1, 2], [3, 1], 2, 3),
        [11, 7]
    )

    assert line_is_subspace(2, -1, 0)
    assert line_is_subspace(1, 1, 0)

    assert not line_is_subspace(2, -1, -1)

    assert is_on_line([0, 0], 2, -1, 0)
    assert not is_on_line([0, 0], 2, -1, -1)

    assert check_sample_closure(
        samples,
        [-2, 0, 1, 3],
        line_membership
    )

    assert union_membership(u)
    assert union_membership(v)
    assert not union_membership(u + v)

    assert np.allclose(target, [5, 7])

    print("\n" + "=" * 65)
    print("ALL VECTOR SPACE AND SUBSPACE CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
