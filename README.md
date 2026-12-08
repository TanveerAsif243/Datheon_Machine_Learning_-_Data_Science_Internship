# Real Estate Housing Price Prediction: Ridge & Lasso Regression

An end-to-end regression project that predicts median house values in California using Ordinary Least Squares (OLS), Ridge (L2), and Lasso (L1) regression, built with Scikit-Learn, Pandas, and Seaborn.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

## Overview

The goal is to predict the median house value of a California district from census features such as median income, house age, rooms, population, location, and proximity to the ocean. The project covers data exploration, feature engineering, missing-value imputation, multicollinearity analysis, hyperparameter tuning, model benchmarking, and residual error analysis.

## Dataset

- **Source:** California Housing dataset (`housing.csv`)
- **Samples:** about 20,640 districts
- **Features:** `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `ocean_proximity`
- **Target:** `median_house_value`
- **Missing values:** `total_bedrooms` (about 207 rows), imputed with the median
- **Categorical feature:** `ocean_proximity` (one-hot encoded)

## Workflow

1. **Load data** with Pandas.
2. **Engineer features:** `rooms_per_household`, `bedrooms_per_room`, `population_per_household`, and `income_x_rooms`.
3. **Explore** correlations with a heatmap and quantify multicollinearity with Variance Inflation Factors (VIF).
4. **Split** into train/test sets (80/20, `random_state=42`) before any imputing or scaling.
5. **Preprocess** with a `ColumnTransformer` pipeline: median imputation and `StandardScaler` for numeric columns, most-frequent imputation and `OneHotEncoder` for categorical columns. Fitted on the training set only to avoid data leakage.
6. **Train** OLS as the baseline, plus Ridge and Lasso tuned with `GridSearchCV` (5-fold CV, scored by negative RMSE).
7. **Evaluate** with RMSE, MAE, and R² on the test set.
8. **Visualize** predicted vs. actual values, residual distributions, residuals vs. fitted values, and coefficient comparisons.

## Results

| Model | Best Alpha | RMSE | MAE | R² |
|---|---|---|---|---|
| OLS | n/a | _ | _ | _ |
| Ridge | _ | _ | _ | _ |
| Lasso | _ | _ | _ | _ |

### Key findings

- OLS, Ridge, and Lasso perform very similarly, because the dataset has many rows relative to the number of features.
- VIF shows high multicollinearity among `total_rooms`, `total_bedrooms`, `population`, `households`, `latitude`, and `longitude`. Regularization stabilizes the coefficients of these correlated features.
- `median_income` is the most influential predictor.
- Lasso shrank _[list features]_ to zero, performing automatic feature selection.
- Residuals are right-skewed, with a ceiling effect near the 500,001 cap on house values and higher variance at larger predicted values (heteroscedasticity).
- Linear models cannot capture nonlinear geographic effects, which limits accuracy.

### Visualizations

![Correlation Heatmap](images/correlation_heatmap.png)
![Predicted vs Actual](images/predicted_vs_actual.png)
![Residual Distributions](images/residual_distributions.png)
![Coefficient Comparison](images/coefficients.png)

## Tech Stack

- Python
- Scikit-Learn
- Pandas / NumPy
- Statsmodels
- Seaborn / Matplotlib

## Project Structure

```
├── housing_regression.ipynb   # Main notebook
├── housing.csv                # Dataset
├── images/                    # Plots used in this README
└── README.md
```

## How to Run

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels jupyter
jupyter notebook housing_regression.ipynb
```

Running in Google Colab: upload `housing.csv` to the session first, then choose **Runtime → Run all**.

## Future Improvements

- Log-transform the target to reduce skew and heteroscedasticity.
- Add geographic features such as distance to major cities or location clusters.
- Try ElasticNet to combine L1 and L2 penalties.
- Compare tree-based models such as Random Forest and Gradient Boosting.
- Use cross-validated residual analysis for more reliable error estimates.
