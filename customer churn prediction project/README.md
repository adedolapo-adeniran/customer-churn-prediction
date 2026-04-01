# Customer Churn Prediction

Predicting customer churn for a telecom company using
supervised ML. Achieved 84.6% ROC-AUC on the test set.

## Problem Statement
A telecom company wants to identify customers likely
to cancel their subscription so retention campaigns
can be targeted effectively.

## Dataset
- Source: [Kaggle Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn/data)
- 7,043 rows × 21 features
- Target: Binary (churn / no churn)

## Approach
1. Exploratory data analysis
2. Feature engineering + handling class imbalance
3. Model comparison: Logistic Regression, LightGBM,
   XGBoost
4. Hyperparameter tuning with GridSearchCV
5. Final evaluation on held-out test set

## Results
| Model             | ROC-AUC | PR-AUC | Recall-score(weighted)    |
|-------------------|---------|----------|-------|
| Logistic Reg.     | 0.840    | 0.628    | 0.783  |
| LightGBM     | 0.846    | 0.664     | 0.802  |
| XGBoost   | 0.846   | 0.659     | 0.794  |



## Tech Stack
Python 3.11 · pandas · scikit-learn · XGBoost · LightGBM
matplotlib · seaborn · Jupyter

## Key Findings
- tenure is the strongest predictor of churn
- Month-to-month customers churn at 3× the rate of
  annual contract customers
- Customers with higher monthly charges are likely to churn
- The rate of churn decreases as total charges increases
- Customers with no dependents are more likely to churn
