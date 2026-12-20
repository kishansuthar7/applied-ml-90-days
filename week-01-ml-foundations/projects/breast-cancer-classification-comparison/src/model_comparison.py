
# ============================================================
# APPLIED ML - 90 DAYS
# PROJECT: BREAST CANCER CLASSIFICATION MODEL COMPARISON
#
# Purpose:
# Compare six classification algorithms using:
# - Train/Test Evaluation
# - Stratified 5-Fold Cross-Validation
# - Classification Metrics
# - ROC Curves
# - Confusion Matrices
# - Model Performance Comparison
# ============================================================


# ============================================================
# STEP 01: IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ============================================================
# STEP 02: PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "outputs"

FIGURE_DIR = OUTPUT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TEST_SIZE = 0.20

N_SPLITS = 5


# ============================================================
# STEP 03: LOAD DATASET
# ============================================================

dataset = load_breast_cancer()

X = dataset.data

# Original Scikit-learn labels:
# 0 = Malignant
# 1 = Benign

# Our project labels:
# 0 = Benign
# 1 = Malignant

y = (dataset.target == 0).astype(int)

feature_names = dataset.feature_names

class_names = ["Benign", "Malignant"]


print("\n" + "=" * 65)

print("BREAST CANCER CLASSIFICATION MODEL COMPARISON")

print("=" * 65)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", X.shape)

print("Target Shape:", y.shape)

print("Total Observations:", X.shape[0])

print("Total Features:", X.shape[1])


# ============================================================
# STEP 04: CLASS DISTRIBUTION
# ============================================================

unique_classes, class_counts = np.unique(
    y,
    return_counts=True
)

print("\n========== CLASS DISTRIBUTION ==========")

for class_id, count in zip(
    unique_classes,
    class_counts
):

    print(
        f"{class_names[class_id]}: {count}"
    )


# ============================================================
# STEP 05: TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training Features:", X_train.shape)

print("Testing Features:", X_test.shape)

print("Training Targets:", y_train.shape)

print("Testing Targets:", y_test.shape)


# Verify dataset consistency

assert X_train.shape[0] == y_train.shape[0]

assert X_test.shape[0] == y_test.shape[0]


# ============================================================
# STEP 06: DEFINE CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# STEP 07: DEFINE CLASSIFICATION MODELS
# ============================================================

models = {

    "Logistic Regression": make_pipeline(

        StandardScaler(),

        LogisticRegression(
            max_iter=5000,
            solver="lbfgs",
            random_state=RANDOM_STATE
        )

    ),

    "Decision Tree": DecisionTreeClassifier(

        criterion="gini",
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE

    ),

    "Random Forest": RandomForestClassifier(

        n_estimators=200,
        max_depth=5,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=1

    ),

    "KNN": make_pipeline(

        StandardScaler(),

        KNeighborsClassifier(
            n_neighbors=5,
            weights="uniform",
            metric="minkowski",
            p=2
        )

    ),

    "Gaussian Naive Bayes": GaussianNB(
        var_smoothing=1e-9
    ),

    "SVM": make_pipeline(

        StandardScaler(),

        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        )

    )

}


# ============================================================
# STEP 08: DEFINE EVALUATION METRICS
# ============================================================

scoring = {

    "accuracy": "accuracy",

    "precision": "precision",

    "recall": "recall",

    "f1": "f1",

    "roc_auc": "roc_auc"

}


# ============================================================
# STEP 09: INITIALIZE RESULT STORAGE
# ============================================================

model_results = []

roc_data = {}

confusion_matrices = {}

trained_models = {}


# ============================================================
# STEP 10: MODEL TRAINING AND EVALUATION
# ============================================================

for model_name, model in models.items():

    print("\n" + "=" * 65)

    print(f"MODEL: {model_name.upper()}")

    print("=" * 65)


    # --------------------------------------------------------
    # CROSS-VALIDATION
    # --------------------------------------------------------

    print("\nRunning Stratified Cross-Validation...")

    cv_results = cross_validate(

        estimator=model,

        X=X_train,

        y=y_train,

        cv=cv,

        scoring=scoring,

        return_train_score=True,

        n_jobs=1

    )


    cv_accuracy = cv_results["test_accuracy"].mean()

    cv_precision = cv_results["test_precision"].mean()

    cv_recall = cv_results["test_recall"].mean()

    cv_f1 = cv_results["test_f1"].mean()

    cv_roc_auc = cv_results["test_roc_auc"].mean()

    cv_roc_auc_std = cv_results["test_roc_auc"].std(ddof=1)


    # --------------------------------------------------------
    # FINAL MODEL TRAINING
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    trained_models[model_name] = model


    # --------------------------------------------------------
    # TRAIN AND TEST PREDICTIONS
    # --------------------------------------------------------

    train_predictions = model.predict(X_train)

    test_predictions = model.predict(X_test)


    # --------------------------------------------------------
    # CLASSIFICATION SCORES FOR ROC-AUC
    # --------------------------------------------------------

    if hasattr(model, "predict_proba"):

        test_scores = model.predict_proba(X_test)[:, 1]

    else:

        test_scores = model.decision_function(X_test)


    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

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

    test_roc_auc = roc_auc_score(
        y_test,
        test_scores
    )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    confusion_matrices[model_name] = cm


    # --------------------------------------------------------
    # ROC CURVE DATA
    # --------------------------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_test,
        test_scores
    )

    roc_data[model_name] = {

        "fpr": fpr,

        "tpr": tpr,

        "auc": test_roc_auc

    }


    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    model_results.append({

        "Model": model_name,

        "CV_Accuracy": cv_accuracy,

        "CV_Precision": cv_precision,

        "CV_Recall": cv_recall,

        "CV_F1": cv_f1,

        "CV_ROC_AUC": cv_roc_auc,

        "CV_ROC_AUC_STD": cv_roc_auc_std,

        "Train_Accuracy": train_accuracy,

        "Test_Accuracy": test_accuracy,

        "Test_Precision": test_precision,

        "Test_Recall": test_recall,

        "Test_F1": test_f1,

        "Test_ROC_AUC": test_roc_auc

    })


    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n========== CROSS-VALIDATION RESULTS ==========")

    print(f"CV Accuracy: {cv_accuracy:.4f}")

    print(f"CV Precision: {cv_precision:.4f}")

    print(f"CV Recall: {cv_recall:.4f}")

    print(f"CV F1: {cv_f1:.4f}")

    print(f"CV ROC-AUC: {cv_roc_auc:.4f}")

    print(f"CV ROC-AUC STD: {cv_roc_auc_std:.4f}")


    print("\n========== TEST RESULTS ==========")

    print(f"Training Accuracy: {train_accuracy:.4f}")

    print(f"Testing Accuracy: {test_accuracy:.4f}")

    print(f"Test Precision: {test_precision:.4f}")

    print(f"Test Recall: {test_recall:.4f}")

    print(f"Test F1: {test_f1:.4f}")

    print(f"Test ROC-AUC: {test_roc_auc:.4f}")


    print("\nConfusion Matrix:")

    print(cm)


# ============================================================
# STEP 11: CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(model_results)

# Rank using mean cross-validation ROC-AUC

results_df = results_df.sort_values(
    by="CV_ROC_AUC",
    ascending=False
).reset_index(drop=True)

results_df.insert(
    0,
    "Rank",
    np.arange(1, len(results_df) + 1)
)


print("\n========== FINAL MODEL COMPARISON ==========")

print(
    results_df.round(4).to_string(index=False)
)


# ============================================================
# STEP 12: SAVE RESULTS TO CSV
# ============================================================

csv_path = OUTPUT_DIR / "model_comparison_results.csv"

results_df.to_csv(
    csv_path,
    index=False
)

print("\nResults saved to:")

print(csv_path)


# ============================================================
# STEP 13: ROC CURVE COMPARISON
# ============================================================

plt.figure(figsize=(10, 7))

for model_name, data in roc_data.items():

    plt.plot(

        data["fpr"],

        data["tpr"],

        label=f"{model_name} (AUC = {data['auc']:.4f})"

    )


plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Random Classifier"

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison - Six Classification Models")

plt.legend(loc="lower right")

plt.grid(True)

plt.tight_layout()


roc_path = FIGURE_DIR / "roc_curve_comparison.png"

plt.savefig(
    roc_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nROC comparison saved:", roc_path)


# ============================================================
# STEP 14: CONFUSION MATRIX COMPARISON
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 10)
)

for ax, model_name in zip(
    axes.ravel(),
    models.keys()
):

    display = ConfusionMatrixDisplay(

        confusion_matrix=confusion_matrices[model_name],

        display_labels=class_names

    )

    display.plot(
        ax=ax,
        colorbar=False
    )

    ax.set_title(model_name)


fig.suptitle(
    "Confusion Matrix Comparison - Six Models",
    fontsize=16
)

plt.tight_layout()


confusion_path = FIGURE_DIR / "confusion_matrix_comparison.png"

plt.savefig(
    confusion_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrices saved:", confusion_path)


# ============================================================
# STEP 15: CROSS-VALIDATION ROC-AUC COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.bar(

    results_df["Model"],

    results_df["CV_ROC_AUC"]

)

plt.xlabel("Classification Models")

plt.ylabel("Mean Cross-Validation ROC-AUC")

plt.title("Model Comparison - Mean CV ROC-AUC")

plt.ylim(0, 1.05)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()


comparison_path = FIGURE_DIR / "cv_roc_auc_comparison.png"

plt.savefig(
    comparison_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nCV comparison saved:", comparison_path)


# ============================================================
# STEP 16: FINAL MODEL SELECTION
# ============================================================

best_model = results_df.iloc[0]

print("\n========== BEST CROSS-VALIDATION CANDIDATE ==========")

print("Selected Model:", best_model["Model"])

print("Mean CV ROC-AUC:", best_model["CV_ROC_AUC"])

print("CV ROC-AUC STD:", best_model["CV_ROC_AUC_STD"])

print("Test Accuracy:", best_model["Test_Accuracy"])

print("Test F1:", best_model["Test_F1"])

print("Test ROC-AUC:", best_model["Test_ROC_AUC"])


print("\n========== PROJECT COMPLETED SUCCESSFULLY ==========")
