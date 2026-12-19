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

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_predict
import pandas as pd

# The inputs (features) the model can use. We only use things
# the planner knows or controls BEFORE the day starts.
FEATURES = [
    "team", "smv", "over_time", "no_of_workers", "incentive",
    "targeted_productivity", "wip", "no_of_style_change",
    "idle_time", "idle_men",
]
TARGET = "actual_productivity"  # the answer the model must guess


def load_training_data(path="data/processed/sewing_clean.csv"):
    """Load clean data and split it into X (inputs), y (answer), groups (dates)."""
    df = pd.read_csv(path)
    X = df[FEATURES]
    y = df[TARGET]
    groups = df["date"]  # used later so the same day is not in train and test
    return X, y, groups


if __name__ == "__main__":
    X, y, groups = load_training_data()
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Number of different days:", groups.nunique())





SEED = 11  # fixed seed, so results are the same every run
NUMERIC = [f for f in FEATURES if f != "team"]  # all features except team


def make_pipeline(model_name, features=FEATURES):
    """Build one pipeline: prepare the data, then the model."""
    numeric = [f for f in features if f != "team"]
    steps = []
    if "team" in features:
        # team is a label (1-12), so turn it into yes/no columns
        steps.append(("team", OneHotEncoder(handle_unknown="ignore"), ["team"]))
    # put all numbers on the same scale (helps Linear Regression)
    steps.append(("num", StandardScaler(), numeric))
    prep = ColumnTransformer(steps)

    if model_name == "linear":
        model = LinearRegression()
    elif model_name == "random_forest":
        model = RandomForestRegressor(n_estimators=300, random_state=SEED)
    elif model_name == "xgboost":
        model = XGBRegressor(n_estimators=300, learning_rate=0.05,
                             max_depth=4, random_state=SEED)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("prep", prep), ("model", model)])
def compare_models(X, y, groups, names=("linear", "random_forest", "xgboost")):
    """Test each model with 5-fold cross-validation grouped by date."""
    cv = GroupKFold(n_splits=5)
    rows = []
    for name in names:
        # each row is guessed by a model that never saw that day
        pred = cross_val_predict(make_pipeline(name), X, y, cv=cv, groups=groups)
        rows.append({
            "model": name,
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred),
        })
    return pd.DataFrame(rows)



def drop_feature_test(X, y, groups, model_name="xgboost"):
    """Remove one feature at a time and see how the error changes."""
    cv = GroupKFold(n_splits=5)
    rows = []
    for removed in [None] + FEATURES:  # None = keep all features
        feats = [f for f in FEATURES if f != removed]
        pred = cross_val_predict(make_pipeline(model_name, feats),
                                 X[feats], y, cv=cv, groups=groups)
        rows.append({
            "removed": removed or "(none)",
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred),
        })
    return pd.DataFrame(rows).sort_values("RMSE")






def tune_xgboost(X, y, groups, features=FEATURES, n_iter=30):
    """Try n_iter random settings for XGBoost and keep the best one."""
    param_space = {
        "model__n_estimators": randint(100, 600),     # number of trees
        "model__max_depth": randint(2, 7),            # how deep each tree is
        "model__learning_rate": uniform(0.01, 0.2),   # how big each fix step is
        "model__subsample": uniform(0.6, 0.4),        # % of rows each tree sees
        "model__colsample_bytree": uniform(0.6, 0.4), # % of features each tree sees
        "model__min_child_weight": randint(1, 10),    # stops very small leaves
    }
    search = RandomizedSearchCV(
        make_pipeline("xgboost", features), param_space,
        n_iter=n_iter, cv=GroupKFold(n_splits=5),
        scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=-1,
    )
    search.fit(X[features], y, groups=groups)
    print("Best RMSE:", -search.best_score_)
    print("Best settings:", search.best_params_)
    return search





def get_residuals(model, X, y, groups, n_splits=5):
    """Out-of-fold residuals: real - predicted."""
    cv = GroupKFold(n_splits=n_splits)
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    residuals = np.asarray(y) - y_pred
    return residuals, y_pred