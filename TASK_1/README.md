# Multi-Class Classification Pipeline: Iris Dataset

An end-to-end supervised machine learning project that classifies iris flowers into three species (*setosa*, *versicolor*, *virginica*) using Logistic Regression and a Decision Tree, built with Scikit-Learn, Pandas, and Seaborn.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

## Overview

The goal is to predict a flower's species from four measurements: sepal length, sepal width, petal length, and petal width. The project covers data exploration, preprocessing, model training, benchmarking, and visualization of results.

## Dataset

- **Source:** [seaborn-data `iris.csv`](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv)
- **Samples:** 150 (50 per class)
- **Features:** `sepal_length`, `sepal_width`, `petal_length`, `petal_width`
- **Target:** `species` (3 classes)
- **Missing values:** none

## Workflow

1. **Load data** with Pandas.
2. **Explore** pairwise feature relationships with a Seaborn pairplot.
3. **Split** into train/test sets (80/20, stratified, `random_state=42`).
4. **Scale** features with `StandardScaler`, fitted on the training set only to avoid data leakage.
5. **Train** Logistic Regression and Decision Tree classifiers.
6. **Evaluate** with accuracy, precision, recall, and F1-score.
7. **Visualize** confusion matrix heatmaps and decision boundaries.

## Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.93 | 0.93 | 0.93 |
| Decision Tree | 0.933 | 0.93 | 0.93 | 0.93 |

### Key findings

- *Setosa* is perfectly separable from the other two classes.
- Misclassifications occur only between *versicolor* and *virginica*, which overlap in feature space.
- Petal length and petal width are the most informative features.
- Logistic Regression produces smooth, linear decision boundaries, while the Decision Tree produces blocky, axis-aligned regions.
- With only 30 test samples, one misclassified flower changes accuracy by about 3.3%, so small differences between models should be interpreted with care.

### Visualizations
 screenshots are here:

```markdown
![Pairplot](images/pairplot.png)
![Confusion Matrices](images/confusion_matrix.png)
![Decision Boundaries](images/decision_boundary.png)
```

## Tech Stack

- Python
- Scikit-Learn
- Pandas
- Seaborn / Matplotlib



## Project Structure

```
├── iris_classification.ipynb   # Main notebook
├── iris.csv                    # Dataset (optional local copy)
├── images/                     # Plots used in this README
└── README.md
```

## Future Improvements

- Use k-fold cross-validation for more reliable performance estimates.
- Tune hyperparameters (e.g. tree `max_depth`) with `GridSearchCV`.
- Compare additional models such as SVM, KNN, and Random Forest.
- Repeat the pipeline on the Wine dataset.

