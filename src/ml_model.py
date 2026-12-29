# M2: machine learning model that predicts the efficiency of a line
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
import pandas as pd

# inputs of the model
FEATURES = [
    "team", "smv", "over_time", "no_of_workers", "incentive",
    "targeted_productivity", "wip", "no_of_style_change",
    "idle_time", "idle_men",
]
# the value we want to predict
TARGET = "actual_productivity"


# X = inputs, y = answer, groups = date of each row
def load_training_data(path="data/processed/sewing_clean.csv"):
    df = pd.read_csv(path)
    X = df[FEATURES]
    y = df[TARGET]
    groups = df["date"]
    return X, y, groups


if __name__ == "__main__":
    X, y, groups = load_training_data()
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Number of different days:", groups.nunique())


# same seed, so we get the same result every time
SEED = 11


# prepare the data and add the model, all in one pipeline
def make_pipeline(model_name, features=FEATURES):
    numeric = [f for f in features if f != "team"]
    steps = []
    # team is only a name (1 to 12), so make one yes/no column for each team
    if "team" in features:
        steps.append(("team", OneHotEncoder(handle_unknown="ignore"), ["team"]))
    # put all the numbers on the same scale
    steps.append(("num", StandardScaler(), numeric))
    prep = ColumnTransformer(steps)

    # choose the model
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


# compare the 3 models with 5-fold cross-validation
def compare_models(X, y, groups, names=("linear", "random_forest", "xgboost")):
    # group by date, so the same day is never in both train and test
    cv = GroupKFold(n_splits=5)
    rows = []
    for name in names:
        pred = cross_val_predict(make_pipeline(name), X, y, cv=cv, groups=groups)
        rows.append({
            "model": name,
            "MAE": mean_absolute_error(y, pred),
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred),
        })
    return pd.DataFrame(rows)


# remove one feature at a time and see if the error goes up (notebook 02)
def drop_feature_test(X, y, groups, model_name="xgboost"):
    cv = GroupKFold(n_splits=5)
    rows = []
    # None = keep all the features
    for removed in [None] + FEATURES:
        feats = [f for f in FEATURES if f != removed]
        pred = cross_val_predict(make_pipeline(model_name, feats),
                                 X[feats], y, cv=cv, groups=groups)
        rows.append({
            "removed": removed or "(none)",
            "RMSE": np.sqrt(mean_squared_error(y, pred)),
            "R2": r2_score(y, pred),
        })
    return pd.DataFrame(rows).sort_values("RMSE")


# try 30 random settings for XGBoost and keep the best one (notebook 02)
def tune_xgboost(X, y, groups, features=FEATURES, n_iter=30):
    param_space = {
        # number of trees
        "model__n_estimators": randint(100, 600),
        # how deep one tree can go
        "model__max_depth": randint(2, 7),
        # how much each new tree can change the answer
        "model__learning_rate": uniform(0.01, 0.2),
        # part of the rows that each tree sees
        "model__subsample": uniform(0.6, 0.4),
        # part of the features that each tree sees
        "model__colsample_bytree": uniform(0.6, 0.4),
        # stops very small leaves
        "model__min_child_weight": randint(1, 10),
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


# residual = real value - predicted value
def get_residuals(model, X, y, groups, n_splits=5):
    cv = GroupKFold(n_splits=n_splits)
    # each row is predicted by a model that did not see that day
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=cv)
    residuals = np.asarray(y) - y_pred
    return residuals, y_pred
