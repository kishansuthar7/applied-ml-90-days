
# Breast Cancer Classification - ML Model Comparison

## Project Overview

This project implements and compares six supervised Machine Learning
classification algorithms using the Breast Cancer Wisconsin Diagnostic
dataset available through Scikit-learn.

The primary objective is to evaluate different classification approaches
using a consistent train-test split and Stratified K-Fold Cross-Validation.

## Problem Statement

Build a binary classification system that predicts whether an observation
belongs to the Benign or Malignant class based on numerical features.

**Important:** This is an educational ML project, not a clinical diagnostic
system.

## Dataset Information

Dataset: Breast Cancer Wisconsin (Diagnostic)

Source: Scikit-learn built-in dataset.

- Total observations: 569
- Total features: 30
- Classification type: Binary
- Target classes: Benign and Malignant

### Class Mapping

- 0 = Benign
- 1 = Malignant

## Machine Learning Algorithms

Six classification algorithms are implemented:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Gaussian Naive Bayes
6. Support Vector Machine (RBF Kernel)

## Project Architecture

```text
breast-cancer-classification-comparison/
│
├── src/
│   └── model_comparison.py
│
├── outputs/
│   ├── figures/
│   │   ├── roc_curve_comparison.png
│   │   ├── confusion_matrix_comparison.png
│   │   └── cv_roc_auc_comparison.png
│   │
│   └── model_comparison_results.csv
│
└── README.md
```

## Methodology

### 1. Data Loading

Load the built-in Breast Cancer dataset and inspect its features,
observations and class distribution.

### 2. Preprocessing

Apply StandardScaler inside pipelines for algorithms that benefit
from feature scaling:

- Logistic Regression
- KNN
- SVM

Decision Tree, Random Forest and Gaussian Naive Bayes use their
respective models without mandatory feature standardization.

### 3. Train-Test Split

- Training data: 80%
- Testing data: 20%
- Random state: 42
- Stratification: Enabled

### 4. Cross-Validation

Use Stratified 5-Fold Cross-Validation on the training data.

This provides a more robust comparison than using one validation split.

### 5. Model Evaluation

The following metrics are calculated:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Training Accuracy
- Mean Cross-Validation ROC-AUC
- Cross-Validation ROC-AUC Standard Deviation

### 6. Model Comparison

Models are ranked using their mean Cross-Validation ROC-AUC.

The held-out test set is reserved for final evaluation.

## Visualizations

The project generates:

1. ROC Curve Comparison
2. Confusion Matrix Comparison
3. Cross-Validation ROC-AUC Comparison

## Generated Outputs

The script saves:

- Model evaluation results as CSV.
- ROC curve comparison image.
- Confusion matrix comparison image.
- Cross-validation comparison image.

All generated artifacts are stored inside the outputs directory.

## How to Run

### Step 1: Open the project root

Open the `applied-ml-90-days` directory in VS Code.

### Step 2: Activate the virtual environment

PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Alternatively, execute Python using:

```powershell
.\.venv\Scripts\python.exe
```

### Step 3: Run the experiment

```powershell
.\.venv\Scripts\python.exe .\week-01-ml-foundations\projects\breast-cancer-classification-comparison\src\model_comparison.py
```

### Step 4: Inspect the results

Open the `outputs` directory to examine the CSV and generated figures.

## Technology Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Git and GitHub

## Key Learning Outcomes

- Understanding six supervised classification algorithms.
- Building reusable model evaluation workflows.
- Applying feature scaling correctly.
- Understanding Stratified K-Fold Cross-Validation.
- Comparing classification metrics.
- Interpreting ROC curves and confusion matrices.
- Saving reproducible ML experiment results.

## Limitations

- The project uses a single stratified holdout split.
- Model hyperparameters are baseline configurations, not fully optimized.
- Results depend on the selected dataset and split.
- The model has not undergone external or clinical validation.
- Performance metrics do not establish medical diagnostic suitability.

## Future Improvements

- Hyperparameter optimization.
- Model interpretability using SHAP.
- Threshold optimization.
- FastAPI deployment.
- Streamlit dashboard.
- Automated testing.
- Model versioning and monitoring.

## Author

Kishan Suthar

Applied ML / Data Science Learning Portfolio
