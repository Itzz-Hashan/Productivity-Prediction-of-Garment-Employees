import numpy as np
import pandas as pd
import joblib

def load_mc_inputs(model_path="../models/productivity_model.joblib",
                   residuals_path="../models/residuals.npy"):
    """Load the saved model and the saved residuals."""
    model = joblib.load(model_path)
    residuals = np.load(residuals_path)
    return model, residuals


def simulate_plan(plan, model, residuals, n_sims=1000, seed=42):
    """Run Monte Carlo for one plan.
    plan: a dict with one value for each feature.
    Returns an array of n_sims simulated productivity values."""
    rng = np.random.default_rng(seed)
    X_plan = pd.DataFrame([plan])
    base = model.predict(X_plan)[0]                 # one prediction
    noise = rng.choice(residuals, size=n_sims, replace=True)  # pick real errors
    sims = base + noise
    return np.clip(sims, 0, 1.2)                    # keep values realistic



def risk_summary(sims, target):
    """Turn simulations into simple risk numbers for one plan."""
    return {
        "mean": sims.mean(),
        "std": sims.std(),
        "p5": np.percentile(sims, 5),             # 5% worst case
        "prob_miss": (sims < target).mean(),      # chance to miss the target
    }