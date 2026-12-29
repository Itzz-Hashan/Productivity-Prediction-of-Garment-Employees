# M3: make the 12 sewing lines and the 40 orders
import numpy as np
import pandas as pd


# the lines come from the real teams in the data
def make_lines(df, cfg):
    g = df.groupby("team")
    # use the median value of each team
    lines = pd.DataFrame({
        "team": g.size().index,
        "workers": g["no_of_workers"].median().round().astype(int).values,
        "incentive": g["incentive"].median().values,
        "target_eff": g["targeted_productivity"].median().values,
        "wip": g["wip"].median().values,
        "median_eff": g["actual_productivity"].median().values,
    })
    # line 0 = team 1, line 11 = team 12
    lines["line_id"] = lines["team"] - 1

    # teams with better efficiency get a higher skill level
    levels = sorted(cfg["instance"]["skill_levels"])
    rank = lines["median_eff"].rank(method="first").astype(int) - 1
    lines["skill_level"] = [levels[r] for r in rank]

    lines["ot_max_hours"] = cfg["simulation"]["ot_max_hours"]
    return lines.head(cfg["instance"]["n_lines"])


# the dataset has no orders, so we make them with random numbers
def make_orders(df, cfg, rng):
    ic = cfg["instance"]
    n_orders, n_styles = ic["n_orders"], ic["n_styles"]

    # each style has a complexity: 1 easy, 2 medium, 3 difficult
    complexity = rng.choice([1, 2, 3], size=n_styles, p=ic["complexity_probs"])
    # a difficult style gets a bigger SMV (minutes to sew one piece)
    q = df["smv"].quantile([0, 1/3, 2/3, 1]).values
    smv = [rng.uniform(q[c - 1], q[c]) for c in complexity]

    # each order gets one style
    style_id = rng.integers(0, n_styles, size=n_orders)
    orders = pd.DataFrame({
        "order_id": np.arange(n_orders),
        "style_id": style_id,
        "complexity": complexity[style_id],
        "smv": np.round(np.array(smv)[style_id], 2),
    })

    # priority 3 = most important order
    orders["priority"] = rng.choice([1, 2, 3], size=n_orders, p=ic["priority_probs"])

    # important orders get earlier due days
    lo, hi = ic["due_day_range"]
    orders["due_day"] = [rng.integers(lo, hi - (p - 1) * 3 + 1) for p in orders["priority"]]

    # about 30% of the orders get their fabric late (day 1 to 5)
    f_lo, f_hi = ic["fabric_ready_range"]
    late = rng.random(n_orders) < ic["fabric_late_prob"]
    orders["fabric_ready_day"] = np.where(late, rng.integers(f_lo, f_hi + 1, size=n_orders), 0)
    return orders


# choose the quantities so that the total work is 105% of the capacity
def add_quantities(orders, lines, cfg, rng):
    ic = cfg["instance"]
    shift = cfg["simulation"]["shift_minutes"]
    # capacity = workers x minutes in a day x days
    capacity = lines["workers"].sum() * shift * ic["horizon_days"]

    # start with random sizes, then scale all of them to the total we want
    raw = rng.uniform(0.5, 1.5, size=len(orders))
    work_per_piece = orders["smv"] / ic["expected_eff_for_calibration"]
    scale = ic["load_factor"] * capacity / (raw * work_per_piece).sum()

    # round to 50 pieces
    orders["quantity"] = (np.round(raw * scale / 50) * 50).astype(int)

    real_load = (orders["quantity"] * work_per_piece).sum() / capacity
    print(f"Capacity: {capacity:,} worker-min, final load factor: {real_load:.3f}")
    return orders


# every order needs at least one line with enough skill
def check_feasible(orders, lines):
    max_skill = lines["skill_level"].max()
    assert (orders["complexity"] <= max_skill).all(), "An order has no eligible line!"
    print("Feasibility check passed: every order has an eligible line.")


# save the tables (used in notebook 04)
def save_instance(orders, lines, folder="../data/processed"):
    orders.to_csv(f"{folder}/orders.csv", index=False)
    lines.to_csv(f"{folder}/lines.csv", index=False)
    print("Saved orders.csv and lines.csv")
