
# ============================================================
# APPLIED ML - 90 DAYS
# WEEK 01 - LESSON 11
# LOGISTIC REGRESSION CLASSIFICATION
# ============================================================

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================
# STEP 01: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data

# Original sklearn labels:
# 0 = Malignant
# 1 = Benign
#
# Convert labels so:
# 0 = Benign
# 1 = Malignant

y = (dataset.target == 0).astype(int)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)

print("Target Shape:", y.shape)

print("Total Samples:", X.shape[0])

print("Total Features:", X.shape[1])

print("\nFeature Names:")
print(dataset.feature_names)

print("\nClass Mapping:")
print("0 = Benign")
print("1 = Malignant")


# ============================================================
# STEP 02: CLASS DISTRIBUTION
# ============================================================

unique, counts = np.unique(
    y,
    return_counts=True
)

print("\n========== CLASS DISTRIBUTION ==========")

for label, count in zip(unique, counts):

    class_name = "Malignant" if label == 1 else "Benign"

    print(f"{class_name}: {count}")


# ============================================================
# STEP 03: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("X_train:", X_train.shape)

print("X_test:", X_test.shape)

print("y_train:", y_train.shape)

print("y_test:", y_test.shape)


# ============================================================
# STEP 04: CREATE LOGISTIC REGRESSION PIPELINE
# ============================================================

model = make_pipeline(

    StandardScaler(),

    LogisticRegression(
        max_iter=5000,
        solver="lbfgs"
    )

)


# ============================================================
# STEP 05: TRAIN MODEL
# ============================================================

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed!")


# ============================================================
# STEP 06: GENERATE PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

# Probability of positive class (Malignant)

y_probability = model.predict_proba(X_test)[:, 1]

print("\n========== PREDICTIONS ==========")

print("Actual Values:")
print(y_test)

print("\nPredicted Values:")
print(y_pred)

print("\nMalignancy Probabilities:")
print(y_probability)


# ============================================================
# STEP 07: EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\n========== MODEL EVALUATION ==========")

print(f"Accuracy:  {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall:    {recall:.4f}")

print(f"F1 Score:  {f1:.4f}")

print(f"ROC-AUC:   {roc_auc:.4f}")


# ============================================================
# STEP 08: CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\n========== CONFUSION MATRIX ==========")

print("Rows = Actual Classes")
print("Columns = Predicted Classes")

print("Class 0 = Benign")
print("Class 1 = Malignant")

print(cm)


# ============================================================
# STEP 09: CLASSIFICATION REPORT
# ============================================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malignant"],
        zero_division=0
    )
)


# ============================================================
# STEP 10: STRATIFIED K-FOLD CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(
    estimator=model,
    X=X_train,
    y=y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)


print("\n========== STRATIFIED CV RESULTS ==========")

for metric in scoring:

    scores = cv_results[f"test_{metric}"]

    print(
        f"Mean {metric.upper()}: "
        f"{scores.mean():.4f}"
    )

    print(
        f"Std {metric.upper()}: "
        f"{scores.std(ddof=1):.4f}"
    )


print("\n========== CLASSIFICATION COMPLETED ==========")
