
# ============================================================
# APPLIED ML - 90 DAYS
# LESSON 12: CLASSIFICATION METRICS & THRESHOLD OPTIMIZATION
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 01: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data

# Positive class = Malignant (1)
# Negative class = Benign (0)

y = (dataset.target == 0).astype(int)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)


# ============================================================
# STEP 02: TRAIN, VALIDATION AND TEST SPLIT
# ============================================================

# First separate the final test set

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining data into training and validation

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\n========== DATA SPLITTING ==========")

print("Training Samples:", X_train.shape[0])
print("Validation Samples:", X_val.shape[0])
print("Testing Samples:", X_test.shape[0])


# ============================================================
# STEP 03: CREATE MODEL PIPELINE
# ============================================================

model = make_pipeline(

    StandardScaler(),

    LogisticRegression(
        max_iter=5000,
        solver="lbfgs"
    )

)


# ============================================================
# STEP 04: TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed!")


# ============================================================
# STEP 05: VALIDATION PROBABILITIES
# ============================================================

# Only validation probabilities are used
# for threshold selection.

val_probabilities = model.predict_proba(X_val)[:, 1]


# ============================================================
# STEP 06: TEST DIFFERENT THRESHOLDS
# ============================================================

thresholds = np.arange(0.10, 0.91, 0.05)

threshold_results = []

print("\n========== THRESHOLD EXPERIMENTS ==========")

for threshold in thresholds:

    # Convert probability into class predictions

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    # Calculate metrics

    precision = precision_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    threshold_results.append({

        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy

    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | "
        f"Accuracy: {accuracy:.4f}"
    )


# ============================================================
# STEP 07: SELECT BEST THRESHOLD USING VALIDATION F1
# ============================================================

best_result = max(
    threshold_results,
    key=lambda result: result["f1"]
)

best_threshold = best_result["threshold"]

print("\n========== OPTIMAL THRESHOLD ==========")

print("Selected Threshold:", best_threshold)

print("Validation Precision:", best_result["precision"])

print("Validation Recall:", best_result["recall"])

print("Validation F1:", best_result["f1"])


# ============================================================
# STEP 08: FINAL TEST PREDICTIONS
# ============================================================

# Test set is used only after selecting threshold.

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# ============================================================
# STEP 09: FINAL TEST EVALUATION
# ============================================================

test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    zero_division=0
)

test_auc = roc_auc_score(
    y_test,
    test_probabilities
)

test_ap = average_precision_score(
    y_test,
    test_probabilities
)


print("\n========== FINAL TEST RESULTS ==========")

print("Selected Threshold:", best_threshold)

print(f"Accuracy: {test_accuracy:.4f}")

print(f"Precision: {test_precision:.4f}")

print(f"Recall: {test_recall:.4f}")

print(f"F1 Score: {test_f1:.4f}")

print(f"ROC-AUC: {test_auc:.4f}")

print(f"Average Precision: {test_ap:.4f}")


# ============================================================
# STEP 10: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

print("\n========== FINAL CONFUSION MATRIX ==========")

print(cm)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    )
)


# ============================================================
# STEP 11: PLOT THRESHOLD VS CLASSIFICATION METRICS
# ============================================================

threshold_values = [
    result["threshold"]
    for result in threshold_results
]

precision_values = [
    result["precision"]
    for result in threshold_results
]

recall_values = [
    result["recall"]
    for result in threshold_results
]

f1_values = [
    result["f1"]
    for result in threshold_results
]


plt.figure(figsize=(9, 5))

plt.plot(
    threshold_values,
    precision_values,
    marker="o",
    label="Precision"
)

plt.plot(
    threshold_values,
    recall_values,
    marker="o",
    label="Recall"
)

plt.plot(
    threshold_values,
    f1_values,
    marker="o",
    label="F1 Score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    label="Selected Threshold"
)

plt.xlabel("Classification Threshold")

plt.ylabel("Metric Score")

plt.title("Threshold Optimization on Validation Data")

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# STEP 12: ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {test_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# STEP 13: PRECISION-RECALL CURVE
# ============================================================

pr_precision, pr_recall, pr_thresholds = precision_recall_curve(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(
    pr_recall,
    pr_precision,
    label=f"Average Precision = {test_ap:.4f}"
)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("Precision-Recall Curve")

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# STEP 14: CONFUSION MATRIX VISUALIZATION
# ============================================================

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

display.plot()

plt.title("Final Test Confusion Matrix")

plt.show()


print("\n========== THRESHOLD OPTIMIZATION COMPLETED ==========")
