
# ============================================================
# APPLIED ML - 90 DAYS
# WEEK 01 - LESSON 14
# KNN, NAIVE BAYES AND SUPPORT VECTOR MACHINES
# ============================================================

import numpy as np
from sklearn.datasets import load_breast_cancer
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
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ============================================================
# STEP 01: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data

# Original dataset:
# 0 = Malignant
# 1 = Benign

# Our mapping:
# 0 = Benign
# 1 = Malignant

y = (dataset.target == 0).astype(int)

feature_names = dataset.feature_names

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)

print("Target Shape:", y.shape)

print("Total Samples:", X.shape[0])

print("Total Features:", X.shape[1])

print("\nClass Mapping:")

print("0 = Benign")

print("1 = Malignant")


# ============================================================
# STEP 02: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training Samples:", X_train.shape[0])

print("Testing Samples:", X_test.shape[0])

print("Training Features:", X_train.shape[1])


# ============================================================
# STEP 03: DEFINE CLASSIFICATION MODELS
# ============================================================

# K-NEAREST NEIGHBORS

knn_model = make_pipeline(

    StandardScaler(),

    KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        metric="minkowski",
        p=2
    )

)


# GAUSSIAN NAIVE BAYES

# GaussianNB models feature distributions
# separately within each class.
# StandardScaler is not required here.

naive_bayes_model = GaussianNB(
    var_smoothing=1e-9
)


# SUPPORT VECTOR MACHINE

svm_model = make_pipeline(

    StandardScaler(),

    SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )

)


# Store all models

models = {

    "KNN": knn_model,

    "Gaussian Naive Bayes": naive_bayes_model,

    "Support Vector Machine": svm_model

}


# ============================================================
# STEP 04: CREATE CROSS-VALIDATION STRATEGY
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


# ============================================================
# STEP 05: TRAIN AND EVALUATE EACH MODEL
# ============================================================

model_results = {}

for name, model in models.items():

    print("\n" + "=" * 55)

    print(f"MODEL: {name.upper()}")

    print("=" * 55)


    # --------------------------------------------------------
    # MODEL TRAINING
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # TRAINING AND TESTING PREDICTIONS
    # --------------------------------------------------------

    train_predictions = model.predict(X_train)

    test_predictions = model.predict(X_test)


    # --------------------------------------------------------
    # OBTAIN POSITIVE-CLASS SCORES
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        test_scores = model.predict_proba(X_test)[:, 1]

    else:

        test_scores = model.decision_function(X_test)


    # --------------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    precision = precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        test_scores
    )


    # --------------------------------------------------------
    # DISPLAY TEST RESULTS
    # --------------------------------------------------------

    print("\n========== TEST PERFORMANCE ==========")

    print(f"Training Accuracy: {train_accuracy:.4f}")

    print(f"Testing Accuracy:  {test_accuracy:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall: {recall:.4f}")

    print(f"F1 Score: {f1:.4f}")

    print(f"ROC-AUC: {roc_auc:.4f}")


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    print("\nConfusion Matrix:")

    print(cm)


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            test_predictions,
            labels=[0, 1],
            target_names=["Benign", "Malignant"],
            zero_division=0
        )
    )


    # ========================================================
    # STEP 06: STRATIFIED CROSS-VALIDATION
    # ========================================================

    cv_results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )


    print("\n========== CROSS-VALIDATION RESULTS ==========")

    cv_metrics = {}

    for metric in scoring:

        scores = cv_results[f"test_{metric}"]

        mean_score = scores.mean()

        std_score = scores.std(ddof=1)

        cv_metrics[metric] = mean_score

        print(
            f"Mean {metric.upper()}: {mean_score:.4f}"
        )

        print(
            f"Std {metric.upper()}: {std_score:.4f}"
        )


    # --------------------------------------------------------
    # SAVE MODEL RESULTS
    # --------------------------------------------------------

    model_results[name] = {

        "training_accuracy": train_accuracy,

        "test_accuracy": test_accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "roc_auc": roc_auc,

        "cv_metrics": cv_metrics

    }


# ============================================================
# STEP 07: FINAL MODEL COMPARISON
# ============================================================

print("\n========== FINAL MODEL COMPARISON ==========")

# Rank models according to mean cross-validation ROC-AUC.

# Higher ROC-AUC is better.

sorted_models = sorted(
    model_results.items(),
    key=lambda item: item[1]["cv_metrics"]["roc_auc"],
    reverse=True
)


for rank, (name, results) in enumerate(
    sorted_models,
    start=1
):

    print(f"\nRank: {rank}")

    print(f"Model: {name}")

    print(
        f"CV ROC-AUC: "
        f"{results['cv_metrics']['roc_auc']:.4f}"
    )

    print(
        f"Test Accuracy: "
        f"{results['test_accuracy']:.4f}"
    )

    print(
        f"Test Precision: "
        f"{results['precision']:.4f}"
    )

    print(
        f"Test Recall: "
        f"{results['recall']:.4f}"
    )

    print(
        f"Test F1: "
        f"{results['f1']:.4f}"
    )


# ============================================================
# STEP 08: BEST CROSS-VALIDATION CANDIDATE
# ============================================================

best_model_name, best_results = sorted_models[0]

print("\n========== BEST CV CANDIDATE ==========")

print("Selected Model:", best_model_name)

print(
    "Mean CV ROC-AUC:",
    best_results["cv_metrics"]["roc_auc"]
)

print(
    "Test ROC-AUC:",
    best_results["roc_auc"]
)

print("\n========== CLASSIFICATION EXPERIMENT COMPLETED ==========")
