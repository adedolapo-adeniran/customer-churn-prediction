# Customer Churn Prediction

Predicting customer churn for a telecom company using
supervised ML. Achieved 91% ROC-AUC on the test set.

## Problem Statement
A telecom company wants to identify customers likely
to cancel their subscription so retention campaigns
can be targeted effectively.

## Dataset
- Source: [Kaggle Telco Customer Churn](link)
- 7,043 rows × 21 features
- Target: Binary (churn / no churn)

## Approach
1. Exploratory data analysis
2. Feature engineering + handling class imbalance (SMOTE)
3. Model comparison: Logistic Regression, Random Forest,
   XGBoost
4. Hyperparameter tuning with GridSearchCV
5. Final evaluation on held-out test set

## Results
| Model             | ROC-AUC | Accuracy | F1    |
|-------------------|---------|----------|-------|
| Logistic Reg.     | 0.84    | 0.81     | 0.79  |
| Random Forest     | 0.88    | 0.85     | 0.83  |
| XGBoost (final)   | 0.91    | 0.88     | 0.87  |

## How to Run
```bash
git clone https://github.com/yourusername/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebooks/03_modelling.ipynb
```

## Tech Stack
Python 3.11 · pandas · scikit-learn · XGBoost ·
matplotlib · seaborn · Jupyter

## Key Findings
- Contract type is the strongest predictor of churn
- Month-to-month customers churn at 3× the rate of
  annual contract customers
- SMOTE improved minority class recall from 0.61 → 0.79