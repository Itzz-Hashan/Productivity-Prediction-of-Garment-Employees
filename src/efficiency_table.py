"""
M4: Efficiency table builder

What it does:
    Ask the ML model ONCE for every (line, order, overtime level) and store the answers
    in a table. The GA then reads this table instead of calling the slow model.

Input:  the trained model (M2) + orders and lines (M3)
Output: models/eff_table.npy with shape [lines, orders, overtime levels]

Status: empty for now. We write the code in Milestone 5.
"""
import numpy as np
import pandas as pd
from src.ml_model import FEATURES


def ot_levels(cfg):
    """Overtime levels in hours: [0, 0.5, 1, 1.5, 2]."""
    s = cfg["simulation"]
    return np.arange(0, s["ot_max_hours"] + 1e-9, s["ot_step"])


def build_eff_table(model, lines, orders, cfg):
    """Predict efficiency for every (line, order, overtime level) (guide 11)."""
    levels = ot_levels(cfg)
    rows = []
    for _, ln in lines.iterrows():
        for _, od in orders.iterrows():
            for ot in levels:
                rows.append({
                    "team": ln["team"],
                    "smv": od["smv"],
                    "over_time": ot * 60 * ln["workers"],   # team minutes
                    "no_of_workers": ln["workers"],
                    "incentive": ln["incentive"],
                    "targeted_productivity": ln["target_eff"],
                    "wip": ln["wip"],
                    "no_of_style_change": 0,
                    "idle_time": 0,
                    "idle_men": 0,
                })
    X = pd.DataFrame(rows)[FEATURES]
    pred = model.predict(X)
    pred = np.clip(pred, 0.25, 1.1)
    return pred.reshape(len(lines), len(orders), len(levels))