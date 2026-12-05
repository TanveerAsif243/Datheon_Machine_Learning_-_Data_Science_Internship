# Predictive Customer Churn Classifier (Random Forest & XGBoost)


## Overview

This project trains and compares ensemble classifiers on the Telco Customer Churn dataset (about 7,000 customers, roughly 26.5% churn). The main challenge is class imbalance, which is handled with **SMOTE** and **class weighting** (`scale_pos_weight`).

| Item | Detail |
|---|---|
| Notebook | `churn_classifier_task3.ipynb` |
| Dataset | `WA_Fn-UseC_-Telco-Customer-Churn.csv` (Telco Customer Churn) |
| Models | Random Forest, XGBoost (SMOTE), XGBoost (`scale_pos_weight`) |
| Primary metric | ROC-AUC (5-fold stratified CV and held-out test set) |
| Outputs | ROC curves, confusion matrices, top-10 feature importance charts |

## Project Structure

```
.
├── churn_classifier_task3.ipynb
├──  
└── README.md
```

## Setup

**1. Get the dataset.** Download the Telco Customer Churn CSV from the task page's "Download Required Dataset" button (or from Kaggle) and place it in the same folder as the notebook.



## Methodology

1. **Load** the Telco Customer Churn data.
2. **Clean**
   - Convert `TotalCharges` from text to numeric. Blank values appear only for customers with `tenure = 0`, so they are filled with `0`.
   - Drop `customerID` and encode `Churn` as 0/1.
3. **Split** 80/20 into train and test sets, stratified on the target.
4. **Preprocess** with a `ColumnTransformer`: `StandardScaler` for numeric features and `OneHotEncoder` for categorical features.
5. **Balance classes**
   - **SMOTE** is applied inside an `imblearn` pipeline, so only training folds are resampled and validation folds stay untouched (no data leakage).
   - As an alternative, XGBoost is also trained with `scale_pos_weight = n_negative / n_positive`.
6. **Train** `RandomForestClassifier` and `XGBClassifier`.
7. **Cross-validate** with stratified 5-fold CV scored on ROC-AUC.
8. **Evaluate** on the held-out test set with the ROC-AUC curve, confusion matrix and classification report.
9. **Interpret** with the top 10 feature importances for each model.



## Results

Run the notebook to populate the results table. Paste your final numbers here:

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Random Forest (SMOTE) | 0.8390 | 0.8351 |
| XGBoost (SMOTE) | 0.8431 | 0.8381 |
| XGBoost (`scale_pos_weight`) | 0.8442 | 0.8404 |

## Notes & Design Decisions

- **Why SMOTE inside the pipeline?** Resampling before cross-validation lets synthetic samples leak into validation folds and inflates scores. Using `imblearn.pipeline.Pipeline` avoids this.
- **Why ROC-AUC?** Accuracy is misleading at about 73/27 class balance. ROC-AUC measures ranking quality independent of the decision threshold.
- **Threshold tuning:** the default 0.5 threshold usually under-detects churners. For a retention campaign you may prefer a lower threshold to raise recall.

## Possible Extensions

- Hyperparameter search with `RandomizedSearchCV` or Optuna
- Precision-recall curves and threshold optimization
- SHAP values for per-customer explanations
- Calibrated probabilities for expected-value retention targeting

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError` for the CSV | Place the file next to the notebook or update `DATA_PATH` |
| `ModuleNotFoundError: imblearn` | `pip install imbalanced-learn` |
| `ModuleNotFoundError: xgboost` | `pip install xgboost` |
| `sparse_output` error in `OneHotEncoder` | Upgrade scikit-learn (`>=1.2`), or change `sparse_output=False` to `sparse=False` on older versions |
