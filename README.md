# Machine Learning & Data Science Internship Portfolio

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458)
![NLTK](https://img.shields.io/badge/NLTK-NLP-green)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

A collection of four end-to-end machine learning projects completed during the **Datheon Machine Learning & Data Science Internship**. Together they cover the main supervised-learning workflows: multi-class classification, regression with regularization, imbalanced-data classification with ensembles, and NLP text classification.

---

## Table of Contents
1. [Projects at a Glance](#-projects-at-a-glance)
2. [Repository Structure](#-repository-structure)
3. [Project Summaries](#-project-summaries)
4. [Setup & Installation](#-setup--installation)
5. [How to Run Any Project](#-how-to-run-any-project)
6. [Skills Demonstrated](#-skills-demonstrated)
7. [Common Practices Across Projects](#-common-practices-across-projects)

---

## Projects at a Glance

| # | Project | Problem Type | Key Techniques | Best Result |
|---|---|---|---|---|
| 1 | [Iris Multi-Class Classification](#1-iris-multi-class-classification) | Multi-class classification | Logistic Regression, Decision Tree | 93.3% accuracy |
| 2 | [Housing Price Prediction](#2-housing-price-prediction-ridge--lasso) | Regression | OLS, Ridge, Lasso, VIF, GridSearchCV | R² = 0.6375 |
| 3 | [Customer Churn Classifier](#3-customer-churn-classifier-random-forest--xgboost) | Imbalanced binary classification | Random Forest, XGBoost, SMOTE | Test ROC-AUC 0.8404 |
| 4 | [Sentiment Classification](#4-nlp-sentiment-classification-tf-idf) | NLP / text classification | TF-IDF, Naive Bayes, Logistic Regression | 84.25% accuracy |

## Repository Structure



```
.
├── task1-iris-classification/
│   ├── iris_classification.ipynb
│   ├── iris.csv
│   ├── images/
│   └── README.md
├── task2-housing-regression/
│   ├── housing_regression.ipynb
│   ├── housing.csv
│   ├── images/
│   └── README.md
├── task3-churn-classifier/
│   ├── churn_classifier_task3.ipynb
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── README.md
├── task4-sentiment-tfidf/
│   ├── sentiment_tfidf.ipynb
│   ├── sentiment_reviews.csv
│   ├── images/
│   └── README.md
└── README.md          
```

---

## Project Summaries

### 1. Iris Multi-Class Classification

Classifies iris flowers into *setosa*, *versicolor* and *virginica* from four measurements (sepal and petal length/width).

- **Dataset:** seaborn-data `iris.csv`, 150 samples (50 per class), no missing values
- **Workflow:** EDA with a pairplot → stratified 80/20 split → `StandardScaler` (fit on train only) → Logistic Regression and Decision Tree → evaluation and decision-boundary plots
- **Results:**

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.93 | 0.93 | 0.93 |
| Decision Tree | 0.933 | 0.93 | 0.93 | 0.93 |

- **Key findings:** *Setosa* is perfectly separable. Errors occur only between *versicolor* and *virginica*. Petal length and width are the most informative features. With 30 test samples, one error moves accuracy by about 3.3%.

![Pairplot](task1-iris-classification/images/pairplot.png)
![Confusion Matrices](task1-iris-classification/images/confusion_matrix.png)
![Decision Boundaries](task1-iris-classification/images/decision_boundary.png)

---

### 2. Housing Price Prediction (Ridge & Lasso)

Predicts the median house value of California districts using OLS, Ridge (L2) and Lasso (L1) regression.

- **Dataset:** California Housing (`housing.csv`), about 20,640 districts. `total_bedrooms` has about 207 missing values (median-imputed), and `ocean_proximity` is one-hot encoded.
- **Workflow:** feature engineering (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`, `income_x_rooms`) → correlation heatmap and VIF multicollinearity analysis → split before imputing/scaling → `ColumnTransformer` pipeline → `GridSearchCV` (5-fold, negative RMSE) → residual analysis
- **Results:**

| Model | RMSE | MAE | R² |
|---|---|---|---|
| OLS | 68,917.32 | 49,709.54 | 0.6375 |
| Ridge | 68,925.96 | 49,715.84 | 0.6375 |
| Lasso | 68,918.68 | 49,710.27 | 0.6375 |

- **Key findings:** The three models perform almost identically because there are many rows relative to features. `median_income` is the strongest predictor. Residuals are right-skewed with a ceiling effect near the 500,001 value cap and show heteroscedasticity. Linear models cannot capture nonlinear geographic effects.

![Correlation Heatmap](task2-housing-regression/images/correlation_heatmap.png)
![Predicted vs Actual](task2-housing-regression/images/predicted_vs_actual.png)
![Residual Distributions](task2-housing-regression/images/residual_distributions.png)
![Coefficient Comparison](task2-housing-regression/images/coefficients.png)

---

### 3. Customer Churn Classifier (Random Forest & XGBoost)

Predicts which telecom customers will churn, with the main challenge being class imbalance (about 26.5% churn).

- **Dataset:** Telco Customer Churn (about 7,000 customers)
- **Workflow:** clean `TotalCharges` (blanks filled with 0 for `tenure = 0`) → drop `customerID`, encode target → stratified 80/20 split → `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) → **SMOTE inside an `imblearn` pipeline** (no leakage) or `scale_pos_weight` → stratified 5-fold CV on ROC-AUC → ROC curves, confusion matrices, top-10 feature importances
- **Results:**

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| Random Forest (SMOTE) | 0.8390 | 0.8351 |
| XGBoost (SMOTE) | 0.8431 | 0.8381 |
| XGBoost (`scale_pos_weight`) | 0.8442 | 0.8404 |

- **Key findings:** Class weighting slightly outperformed SMOTE for XGBoost. ROC-AUC was chosen over accuracy because of the roughly 73/27 imbalance. For retention campaigns, a lower decision threshold can raise recall.

---

### 4. NLP Sentiment Classification (TF-IDF)

Classifies customer/movie reviews as positive or negative using TF-IDF features.

- **Dataset:** `sentiment_reviews.csv` with `review` and `sentiment` columns
- **Workflow:** HTML removal → lowercasing → `n't` expansion → punctuation/digit removal → stopword removal (**negations kept**) → lemmatization → `TfidfVectorizer(max_features=5000)` fit on train only → Multinomial Naive Bayes and Logistic Regression → accuracy, F1, confusion matrices, top words
- **Results:**

| Model | Test Accuracy | CV Accuracy (5-fold) | F1 (weighted) |
|---|---|---|---|
| MultinomialNB | 0.8125 | 0.8231 | 0.81 |
| LogisticRegression | 0.8425 | 0.8394 | 0.84 |

- **Deliverable:** a `predict_sentiment()` helper plus an interactive `input()` loop for live custom phrases, returning a label and confidence from both models.

```python
predict_sentiment("This product is absolutely fantastic, I love it!")
predict_sentiment("The movie was not good at all.", model="lr")  
```

![Accuracy benchmark](task4-sentiment-tfidf/images/accuracy_benchmark.png)
![Confusion matrices](task4-sentiment-tfidf/images/confusion_matrices.png)
![Top words](task4-sentiment-tfidf/images/top_words.png)



**Troubleshooting**

| Problem | Fix |
|---|---|
| `FileNotFoundError` for a CSV | Place the file next to the notebook or update `DATA_PATH` |
| `ModuleNotFoundError: imblearn` | `pip install imbalanced-learn` |
| `ModuleNotFoundError: xgboost` | `pip install xgboost` |
| `sparse_output` error in `OneHotEncoder` | Upgrade scikit-learn to 1.2 or later, or use `sparse=False` on older versions |
| NLTK `LookupError` | Run `nltk.download('stopwords')` and `nltk.download('wordnet')` |

## Skills Demonstrated

| Area | Skills |
|---|---|
| **Data preparation** | Cleaning, imputation, encoding, scaling, feature engineering |
| **Modeling** | Logistic/Linear Regression, Ridge, Lasso, Decision Trees, Random Forest, XGBoost, Naive Bayes |
| **Imbalanced data** | SMOTE, class weighting, ROC-AUC-focused evaluation |
| **NLP** | Text cleaning, tokenization, lemmatization, TF-IDF |
| **Evaluation** | Accuracy, precision/recall/F1, ROC-AUC, RMSE/MAE/R², cross-validation, residual analysis |
| **Interpretation** | Confusion matrices, feature importances, regression coefficients, VIF |
| **Tooling** | Pandas, NumPy, Scikit-Learn, imbalanced-learn, XGBoost, NLTK, Statsmodels, Seaborn, Matplotlib |

## Common Practices Across Projects

- **No data leakage:** splitting happens before scaling, imputing, TF-IDF fitting or SMOTE, and transformers are fit on training data only.
- **Stratified splits** keep class balance identical in train and test sets.
- **Reproducibility:** fixed `random_state=42` everywhere.
- **Pipelines:** `ColumnTransformer` and `imblearn` pipelines keep preprocessing consistent between training and evaluation.
- **Metric choice matches the problem:** ROC-AUC for imbalanced churn, RMSE/MAE/R² for regression, accuracy/F1 for balanced classification.

## Future Work

- Hyperparameter search with `GridSearchCV`, `RandomizedSearchCV` or Optuna across all projects
- Iris: k-fold cross-validation and extra models (SVM, KNN, Random Forest)
- Housing: log-transform the target, add geographic features, try ElasticNet and tree-based models
- Churn: SHAP explanations, precision-recall curves, threshold optimization
- Sentiment: bigrams, Linear SVM, model export with `joblib` and a Streamlit demo

## Acknowledgements

Completed as part of the **Datheon Machine Learning & Data Science Internship**. Datasets belong to their original sources (seaborn-data, Kaggle California Housing, IBM Telco Customer Churn, and the provided sentiment reviews file).
