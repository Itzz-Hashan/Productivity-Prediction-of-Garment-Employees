# first Monte Carlo test, only for notebook 03 (the GA uses scenarios.py)
import numpy as np
import pandas as pd
import joblib


# load the saved model and its errors
def load_mc_inputs(model_path="../models/productivity_model.joblib",
                   residuals_path="../models/residuals.npy"):
    model = joblib.load(model_path)
    residuals = np.load(residuals_path)
    return model, residuals


# one prediction + many random errors = many possible results
def simulate_plan(plan, model, residuals, n_sims=1000, seed=42):
    rng = np.random.default_rng(seed)
    X_plan = pd.DataFrame([plan])
    base = model.predict(X_plan)[0]
    noise = rng.choice(residuals, size=n_sims, replace=True)
    sims = base + noise
    # keep the values realistic
    return np.clip(sims, 0, 1.2)


# change the simulations into simple risk numbers
def risk_summary(sims, target):
    return {
        "mean": sims.mean(),
        "std": sims.std(),
        # bad day: only 5% of the days are worse than this
        "p5": np.percentile(sims, 5),
        # chance to miss the target
        "prob_miss": (sims < target).mean(),
    }
