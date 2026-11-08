import numpy as np

# Input feature: Hours studied
X = np.array([1, 2, 3, 4, 5], dtype=float)

# Target: Examination scores
y = np.array([25, 35, 45, 55, 65], dtype=float)


print("Input Features (X):", X)
print("Target Values (y):", y)

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("Number of samples:", len(X))


# Model Parameters
weight = 5.0
bias = 10.0


# Prediction Function
def predict(X, weight, bias):
    return weight * X + bias


# Generate Predictions
predictions = predict(X, weight, bias)

print("\nActual Values:", y)
print("Predicted Values:", predictions)


# Mean Squared Error Function
def calculate_mse(actual, predicted):

    errors = actual - predicted

    squared_errors = errors ** 2

    mse = np.mean(squared_errors)

    return mse

# Calculate Model Error
mse = calculate_mse(y, predictions)

print("\nMean Squared Error:", mse)
