# M4: efficiency table
import numpy as np
import pandas as pd
from src.ml_model import FEATURES


# overtime levels: 0, 0.5, 1, 1.5 and 2 hours
def ot_levels(cfg):
    s = cfg["simulation"]
    return np.arange(0, s["ot_max_hours"] + 1e-9, s["ot_step"])


# ask the ML model once for every line, order and overtime level (12 x 40 x 5 = 2400)
def build_eff_table(model, lines, orders, cfg):
    # the GA only reads this table, because calling the model every time is too slow
    levels = ot_levels(cfg)
    rows = []
    for _, ln in lines.iterrows():
        for _, od in orders.iterrows():
            for ot in levels:
                rows.append({
                    "team": ln["team"],
                    "smv": od["smv"],
                    # in the data, overtime is the total minutes of the whole team
                    "over_time": ot * 60 * ln["workers"],
                    "no_of_workers": ln["workers"],
                    "incentive": ln["incentive"],
                    "targeted_productivity": ln["target_eff"],
                    "wip": ln["wip"],
                    # style change is 0 here, because the simulator has the learning curve for it
                    "no_of_style_change": 0,
                    # we cannot know the idle time before the day starts, so use 0
                    "idle_time": 0,
                    "idle_men": 0,
                })
    X = pd.DataFrame(rows)[FEATURES]
    pred = model.predict(X)
    # keep the predictions in a realistic range
    pred = np.clip(pred, 0.25, 1.1)
    # table[line, order, overtime level]
    return pred.reshape(len(lines), len(orders), len(levels))
