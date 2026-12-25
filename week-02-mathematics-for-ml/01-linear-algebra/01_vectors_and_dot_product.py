
"""
Lesson 01: Vectors and Dot Product
Mathematics for Machine Learning

Concepts:
1. Vector addition
2. Scalar multiplication
3. Dot product
4. L1, L2 and L-infinity norms
5. Cosine similarity
6. Linear regression prediction
7. Orthogonality
"""

from collections.abc import Sequence

import numpy as np

VectorInput = Sequence[float] | np.ndarray


def to_vector(values: VectorInput, name: str = "vector") -> np.ndarray:
    """Convert input into a valid one-dimensional numerical vector."""

    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain valid numerical values.") from exc

    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if vector.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")

    return vector


def vector_add(a: VectorInput, b: VectorInput) -> np.ndarray:
    """Add two vectors of equal dimensions."""

    a = to_vector(a, "a")
    b = to_vector(b, "b")

    if a.shape != b.shape:
        raise ValueError("Vectors must have equal dimensions.")

    return a + b


def scalar_multiply(scalar: float, vector: VectorInput) -> np.ndarray:
    """Multiply every component by a scalar."""

    if isinstance(scalar, bool) or not np.isscalar(scalar):
        raise ValueError("Scalar must be a single numerical value.")

    scalar = float(scalar)

    if not np.isfinite(scalar):
        raise ValueError("Scalar must be finite.")

    vector = to_vector(vector)

    return scalar * vector


def dot_product(a: VectorInput, b: VectorInput) -> float:
    """Calculate the dot product of two equal-sized vectors."""

    a = to_vector(a, "a")
    b = to_vector(b, "b")

    if a.shape != b.shape:
        raise ValueError("Vectors must have equal dimensions.")

    return float(np.dot(a, b))


def calculate_norm(vector: VectorInput, order: float = 2) -> float:
    """Calculate L1, L2 or L-infinity vector norm."""

    vector = to_vector(vector)

    if order not in (1, 2, np.inf):
        raise ValueError("Supported norm orders are 1, 2 and infinity.")

    return float(np.linalg.norm(vector, ord=order))


def cosine_similarity(a: VectorInput, b: VectorInput) -> float:
    """Calculate cosine similarity between two non-zero vectors."""

    a = to_vector(a, "a")
    b = to_vector(b, "b")

    if a.shape != b.shape:
        raise ValueError("Vectors must have equal dimensions.")

    norm_a = calculate_norm(a)
    norm_b = calculate_norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")

    similarity = dot_product(a, b) / (norm_a * norm_b)

    return float(np.clip(similarity, -1.0, 1.0))


def linear_prediction(
    features: VectorInput,
    weights: VectorInput,
    bias: float
) -> float:
    """Calculate one linear model prediction."""

    features = to_vector(features, "features")
    weights = to_vector(weights, "weights")

    if features.shape != weights.shape:
        raise ValueError("Features and weights must have equal dimensions.")

    bias = float(bias)

    if not np.isfinite(bias):
        raise ValueError("Bias must be finite.")

    return dot_product(features, weights) + bias


def run_demonstration() -> None:
    """Demonstrate vector operations and their ML applications."""

    print("=" * 55)
    print("      MATHEMATICS FOR MACHINE LEARNING")
    print("         LESSON 01: VECTORS")
    print("=" * 55)

    # 1. Vector creation
    a = np.array([2, 3])
    b = np.array([4, 1])

    print("\n[1] VECTOR INFORMATION")
    print("Vector A:", a)
    print("Vector B:", b)
    print("Shape of A:", a.shape)
    print("Dimensions of A:", a.ndim)

    # 2. Vector addition
    print("\n[2] VECTOR ADDITION")
    print("A + B:", vector_add(a, b))

    # 3. Scalar multiplication
    print("\n[3] SCALAR MULTIPLICATION")
    print("3 * A:", scalar_multiply(3, a))

    # 4. Dot product
    print("\n[4] DOT PRODUCT")
    print("Element-wise multiplication:", a * b)
    print("Dot product:", dot_product(a, b))

    # 5. Vector norms
    x = np.array([3, -4])

    print("\n[5] VECTOR NORMS")
    print("Vector:", x)
    print("L1 norm:", calculate_norm(x, order=1))
    print("L2 norm:", calculate_norm(x, order=2))
    print("L-infinity norm:", calculate_norm(x, order=np.inf))

    # 6. Cosine similarity
    similarity = cosine_similarity(a, b)

    angle = np.degrees(
        np.arccos(np.clip(similarity, -1.0, 1.0))
    )

    print("\n[6] COSINE SIMILARITY")
    print("Cosine similarity:", round(similarity, 5))
    print("Angle in degrees:", round(angle, 2))

    # 7. Orthogonality
    c = np.array([1, 2])
    d = np.array([2, -1])

    print("\n[7] ORTHOGONALITY")
    print("Vector C:", c)
    print("Vector D:", d)
    print("Dot product:", dot_product(c, d))
    print("Are vectors orthogonal:", np.isclose(dot_product(c, d), 0))

    # 8. Linear regression prediction
    features = np.array([10, 4, 2])
    weights = np.array([0.8, -0.3, 1.2])
    bias = 2.5

    prediction = linear_prediction(features, weights, bias)

    print("\n[8] LINEAR REGRESSION PREDICTION")
    print("Features:", features)
    print("Weights:", weights)
    print("Bias:", bias)
    print("Prediction:", round(prediction, 4))

    # 9. Batch predictions using matrix multiplication
    X = np.array([
        [10, 4, 2],
        [5, 3, 1],
        [0, 2, 4]
    ])

    predictions = X @ weights + bias

    print("\n[9] BATCH PREDICTIONS")
    print(predictions)

    # 10. Basic self-checks
    assert np.allclose(vector_add(a, b), [6, 4])
    assert np.allclose(scalar_multiply(3, a), [6, 9])
    assert np.isclose(dot_product(a, b), 11)
    assert np.isclose(calculate_norm([3, 4]), 5)
    assert np.isclose(cosine_similarity([1, 0], [1, 0]), 1)
    assert np.isclose(dot_product(c, d), 0)
    assert np.isclose(prediction, 11.7)
    assert np.allclose(predictions, [11.7, 6.8, 6.7])

    print("\n" + "=" * 55)
    print("ALL BASIC SELF-CHECKS PASSED!")
    print("=" * 55)


if __name__ == "__main__":
    run_demonstration()

