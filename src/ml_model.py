"""
M2: Productivity model (machine learning)

What it does:
    Train and compare Linear Regression, Random Forest and XGBoost to predict line
    efficiency (actual_productivity). Keep the best model and the out-of-fold residuals
    (the prediction errors), which later become the random noise in the scenarios.

Input:  the clean sewing DataFrame from M1
Output: models/productivity_model.joblib, models/residuals.npy, results/tables/ml_comparison.csv

Status: empty for now. We write the code in Milestone 3.
"""
