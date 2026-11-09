
import numpy as np

# Input features:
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

# Target values
y = np.array([30, 40, 46, 55, 65, 74], dtype=float)

print("Feature Matrix:")
print(X)

print("\nTarget Values:")
print(y)

print("\nDataset Shape:", X.shape)


# Calculate feature statistics

feature_mean = np.mean(X, axis=0)
feature_std = np.std(X, axis=0)

# Prevent division by zero
if np.any(feature_std == 0):
    raise ValueError("A feature has zero standared deviation.")

# Standardize features
X_scaled = (X - feature_mean) / feature_std

print("\nFeature Means:")
print(feature_mean)

print("\nFeature Standard Deviations:")
print(feature_std)

print("\nStandardized Feature Matrix:")
print(X_scaled)

print("\nStandardized Shape:", X_scaled.shape)

# Multiple Linear Regression Predition:

def predict(X, weights, bias):
    return X @ weights + bias


# Mean Squared Error

def calculate_mse(actual, predicted):

    errors = actual - predicted

    squared_errors = errors ** 2

    return np.mean(squared_errors)


# Multiple Linear Regression Training

def train_gradient_descent(
    X,
    y,
    learning_rate=0.05,
    epochs=10000
):

    # Number of samples and features
    samples, features = X.shape

    # Initialize weights and bias
    weights = np.zeros(features)
    bias = 0.0

    # Store training loss
    loss_history = []

    # Training loop
    for epoch in range(epochs):

        # Step 1: Make predictions
        predictions = predict(X, weights, bias)

        # Step 2: Calculate errors
        errors = predictions - y

        # Step 3: Calculate gradients
        dw = (2 / samples) * (X.T @ errors)

        db = (2 / samples) * np.sum(errors)

        # Step 4: Update weights and bias
        weights -= learning_rate * dw

        bias -= learning_rate * db

        # Step 5: Calculate updated predictions
        updated_predictions = predict(X, weights, bias)

        # Step 6: Calculate MSE
        mse = calculate_mse(y, updated_predictions)

        if not np.isfinite(mse):
            raise FloatingPointError(
                "Training diverged. Check the learning rate."
            )

        loss_history.append(mse)

    return weights, bias, loss_history


# Train the model

weights, bias, loss_history = train_gradient_descent(
    X_scaled,
    y,
    learning_rate=0.05,
    epochs=10000
)

print("\n========== TRAINED MODEL ==========")

print("Learned Weights:", weights)

print("Learned Bias:", bias)

print("Final Training MSE:", loss_history[-1])


# Predictions using trained parameters

final_predictions = predict(
    X_scaled,
    weights,
    bias
)

print("\n========== MODEL PREDICTIONS ==========")

print("Actual Values:", y)

print("Predicted Values:", final_predictions)

print("\nFinal MSE:", calculate_mse(y, final_predictions))
