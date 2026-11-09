import numpy as np
import matplotlib.pyplot as plt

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


# Gradient Descent Training Function

def train_gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=3000
):

    # Number of training samples
    n = len(X)

    # Initialize model parameters
    weight = 0.0
    bias = 0.0

    # Store error after every iteration
    loss_history = []

    # Training loop
    for epoch in range(epochs):

        # Step 1: Make predictions
        predictions = predict(X, weight, bias)

        # Step 2: Calculate prediction errors
        errors = predictions - y

        # Step 3: Calculate gradients
        dw = (2 / n) * np.sum(errors * X)

        db = (2 / n) * np.sum(errors)

        # Step 4: Update parameters
        weight = weight - learning_rate * dw

        bias = bias - learning_rate * db

        # Step 5: Calculate updated MSE
        updated_predictions = predict(X, weight, bias)

        with np.errstate(over="ignore", invalid="ignore"):

           mse = calculate_mse(y, updated_predictions)

        loss_history.append(mse)

        # Stop if training becomes unstable
        if not np.isfinite(mse):
           break

    return weight, bias, loss_history


# Train the Linear Regression Model

trained_weight, trained_bias, loss_history = train_gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=3000
)

print("\n========== TRAINED MODEL ==========")

print("Learned Weight:", trained_weight)

print("Learned Bias:", trained_bias)

print("Final MSE:", loss_history[-1])


# Predictions using trained parameters

final_predictions = predict(
    X,
    trained_weight,
    trained_bias
)

print("\nActual Values:", y)

print("Predicted Values:", final_predictions)

# Predict the score for 6 study hours

new_prediction = predict(
    np.array([6.0]),
    trained_weight,
    trained_bias
)

print("\nPredicted score for 6 study hours:", new_prediction[0])

# ==========================================
# LEARNING RATE COMPARISON
# ==========================================

learning_rates = [0.0001, 0.001, 0.01, 0.1]

print("\n========== LEARNING RATE EXPERIMENTS ==========")

for lr in learning_rates:

    weight, bias, history = train_gradient_descent(
        X,
        y,
        learning_rate=lr,
        epochs=3000
    )

    final_mse = history[-1]

    print(f"\nLearning Rate: {lr}")
    print(f"Learned Weight: {weight:.6f}")
    print(f"Learned Bias: {bias:.6f}")

    if np.isfinite(final_mse):
        print(f"Final MSE: {final_mse:.10f}")
        print("Status: Training completed")
    else:
        print("Final MSE: Non-finite")
        print("Status: Diverged")


# ==========================================
# VISUALIZATION 01: REGRESSION LINE
# ==========================================

plt.figure(figsize=(9, 5))

plt.scatter(
    X,
    y,
    label="Actual Data"
)

plt.plot(
    X,
    final_predictions,
    label="Predicted Regression Line"
)

plt.xlabel("Hours Studied")
plt.ylabel("Examination Score")

plt.title("Linear Regression: Actual vs Predicted")

plt.legend()
plt.grid(True)

plt.show()


# ==========================================
# VISUALIZATION 02: ACTUAL VS PREDICTED
# ==========================================

plt.figure(figsize=(7, 5))

plt.scatter(
    y,
    final_predictions,
    label="Model Predictions"
)

minimum = min(y.min(), final_predictions.min())
maximum = max(y.max(), final_predictions.max())

# Ideal prediction reference line
plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")

plt.title("Actual vs Predicted Scores")

plt.legend()
plt.grid(True)

plt.show()

# ==========================================
# VISUALIZATION 03: LOSS CURVE
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(loss_history) + 1),
    loss_history,
    label="Training Loss"
)

plt.xlabel("Training Epochs")
plt.ylabel("Mean Squared Error")

plt.title("Gradient Descent: Loss Curve")

plt.yscale("log")

plt.legend()
plt.grid(True)

plt.show()