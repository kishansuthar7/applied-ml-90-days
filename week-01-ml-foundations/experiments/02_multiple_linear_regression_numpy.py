
import numpy as np

# Features:
# 1. Study hours
# 2. Attendance percentage
# 3. Practice tests

X = np.array([
    [1, 60, 1],
    [2, 70, 2],
    [3, 75, 2],
    [4, 80, 3],
    [5, 90, 4],
    [6, 95, 5]
], dtype=float)

# Target values: Examination scores

y = np.array([30, 40, 46, 55, 65, 74], dtype=float)


print("Feature Matrix:")
print(X)

print("\nTarget Values:")
print(y)

print("\nFeature Matrix Shape:", X.shape)
print("Target Shape:", y.shape)

print("Total Samples:", X.shape[0])
print("Total Features:", X.shape[1])


# Multiple Linear Regression Prediction

weights = np.array([5.0, 0.2, 3.0])

bias = 10.0

predictions = X @ weights + bias

print("\nPredicted Values:")
print(predictions)

print("\nActual Values:")
print(y)
