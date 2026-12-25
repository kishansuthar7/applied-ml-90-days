
"""
MATHEMATICS FOR MACHINE LEARNING
LESSON 06: LINEAR TRANSFORMATIONS

Topics:
1. Linear transformations
2. Additivity and homogeneity
3. Matrix representation
4. Scaling, rotation, reflection, projection and shear
5. Linear vs nonlinear transformations
6. Kernel, image, rank and nullity
"""

import numpy as np

# ============================================================
# 1. BASIC VALIDATION AND TRANSFORMATION
# ============================================================

def validate_matrix(matrix: np.ndarray) -> np.ndarray:
    """Validate a 2D matrix and return it as a float array."""
    matrix = np.asarray(matrix, dtype=float)

    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix must contain finite values.")

    return matrix


def validate_vector(vector: np.ndarray) -> np.ndarray:
    """Validate a 1D vector and return it as a float array."""
    vector = np.asarray(vector, dtype=float)

    if vector.ndim != 1:
        raise ValueError("Input must be a 1D vector.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Vector must contain finite values.")

    return vector


def apply_transform(matrix: np.ndarray,
                    vector: np.ndarray) -> np.ndarray:
    """Apply a matrix transformation T(x) = Ax."""

    matrix = validate_matrix(matrix)
    vector = validate_vector(vector)

    if matrix.shape[1] != vector.shape[0]:
        raise ValueError(
            "Matrix columns must match vector dimensions."
        )

    return matrix @ vector


# ============================================================
# 2. CHECK ADDITIVITY AND HOMOGENEITY NUMERICALLY
# ============================================================

def check_linearity(
    transform,
    input_dimension: int,
    samples: int = 100,
    seed: int = 42,
    tolerance: float = 1e-10
) -> tuple[bool, bool]:

    rng = np.random.default_rng(seed)

    additivity_passed = True
    homogeneity_passed = True

    for _ in range(samples):

        u = rng.normal(size=input_dimension)
        v = rng.normal(size=input_dimension)
        scalar = rng.normal()

        # Additivity:
        # T(u + v) == T(u) + T(v)

        left_add = transform(u + v)
        right_add = transform(u) + transform(v)

        if not np.allclose(
            left_add, right_add, atol=tolerance
        ):
            additivity_passed = False

        # Homogeneity:
        # T(cu) == cT(u)

        left_scalar = transform(scalar * u)
        right_scalar = scalar * transform(u)

        if not np.allclose(
            left_scalar, right_scalar, atol=tolerance
        ):
            homogeneity_passed = False

    return additivity_passed, homogeneity_passed


# ============================================================
# 3. COMMON MATRIX TRANSFORMATIONS
# ============================================================

def demonstrate_transformations() -> None:

    vector = np.array([2.0, 3.0])

    transformations = {
        "SCALING": np.array([
            [2, 0],
            [0, 3]
        ]),

        "ROTATION 90 DEGREES": np.array([
            [0, -1],
            [1, 0]
        ]),

        "REFLECTION ACROSS X-AXIS": np.array([
            [1, 0],
            [0, -1]
        ]),

        "PROJECTION ON X-AXIS": np.array([
            [1, 0],
            [0, 0]
        ]),

        "SHEAR": np.array([
            [1, 1],
            [0, 1]
        ])
    }

    for name, matrix in transformations.items():

        result = apply_transform(matrix, vector)

        print(f"\n{name}")
        print("Transformation matrix:\n", matrix)
        print("Input vector:", vector)
        print("Output vector:", result)


# ============================================================
# 4. LINEAR VS NONLINEAR TRANSFORMATIONS
# ============================================================

def demonstrate_linearity() -> None:

    matrix = np.array([
        [2, 0],
        [0, 3]
    ], dtype=float)

    linear_transform = lambda x: matrix @ x

    nonlinear_square = lambda x: x ** 2

    def translation(x: np.ndarray) -> np.ndarray:
        return x + np.array([2.0, 3.0])

    print("\nLINEARITY CHECKS")

    for name, transform in [
        ("Matrix transformation", linear_transform),
        ("Element-wise square", nonlinear_square),
        ("Translation", translation)
    ]:

        additivity, homogeneity = check_linearity(
            transform,
            input_dimension=2
        )

        print(f"\n{name}")
        print("Additivity:", additivity)
        print("Homogeneity:", homogeneity)

        print(
            "Linear transformation:",
            additivity and homogeneity
        )


# ============================================================
# 5. KERNEL, IMAGE, RANK AND NULLITY
# ============================================================

def demonstrate_kernel_and_image() -> None:

    matrix = np.array([
        [1, 2, 0],
        [0, 1, 1]
    ], dtype=float)

    print("\nKERNEL AND IMAGE")

    print("Matrix:\n", matrix)
    print("Matrix shape:", matrix.shape)

    # Rank = number of independent columns.
    rank = np.linalg.matrix_rank(matrix)

    # Number of columns = input dimension.
    input_dimension = matrix.shape[1]

    # Rank-Nullity Theorem:
    nullity = input_dimension - rank

    print("Rank:", rank)
    print("Nullity:", nullity)
    print("Rank + Nullity:", rank + nullity)

    # A known kernel vector for this matrix.
    kernel_vector = np.array([-2, 1, -1], dtype=float)

    kernel_result = matrix @ kernel_vector

    print("\nKernel vector:", kernel_vector)
    print("A @ kernel_vector:", kernel_result)

    # Demonstrate an output in the image.
    input_vector = np.array([1, 2, 3], dtype=float)

    output_vector = apply_transform(
        matrix,
        input_vector
    )

    print("\nInput vector:", input_vector)
    print("Output vector:", output_vector)

    # The image is the column space of the matrix.
    print("\nColumn space:\n", matrix)


# ============================================================
# 6. MAIN
# ============================================================

def main() -> None:

    print("=" * 65)
    print("MATHEMATICS FOR MACHINE LEARNING")
    print("LESSON 06: LINEAR TRANSFORMATIONS")
    print("=" * 65)

    demonstrate_transformations()

    demonstrate_linearity()

    demonstrate_kernel_and_image()

    # --------------------------------------------------------
    # SELF-CHECKS
    # --------------------------------------------------------

    A = np.array([
        [2, 0],
        [0, 3]
    ], dtype=float)

    vector = np.array([2, 3], dtype=float)

    result = apply_transform(A, vector)

    assert np.allclose(result, [4, 9])

    linear_check = check_linearity(
        lambda x: A @ x,
        input_dimension=2
    )

    assert linear_check == (True, True)

    nonlinear_check = check_linearity(
        lambda x: x ** 2,
        input_dimension=2
    )

    assert nonlinear_check != (True, True)

    kernel_matrix = np.array([
        [1, 2, 0],
        [0, 1, 1]
    ], dtype=float)

    kernel_vector = np.array([-2, 1, -1], dtype=float)

    assert np.allclose(
        kernel_matrix @ kernel_vector,
        [0, 0]
    )

    rank = np.linalg.matrix_rank(kernel_matrix)
    nullity = kernel_matrix.shape[1] - rank

    assert rank + nullity == kernel_matrix.shape[1]

    print("\n" + "=" * 65)
    print("ALL LINEAR TRANSFORMATION CHECKS PASSED!")
    print("=" * 65)


if __name__ == "__main__":
    main()
