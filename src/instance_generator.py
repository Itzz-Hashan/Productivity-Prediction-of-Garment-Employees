"""
M3: Synthetic instance generator

What it does:
    The dataset has no orders, so we create a realistic order book (40 orders) and
    12 sewing lines, using numbers taken from the real data (SMV, team size, etc.).

Input:  data statistics from M1 + settings in config.yaml
Output: data/processed/orders.csv, data/processed/lines.csv

Status: empty for now. We write the code in Milestone 4.
"""
import numpy as np
import pandas as pd


def make_lines(df, cfg):
    """Make 12 sewing lines from the real team data (guide 8.1)."""
    g = df.groupby("team")
    lines = pd.DataFrame({
        "team": g.size().index,
        "workers": g["no_of_workers"].median().round().astype(int).values,
        "incentive": g["incentive"].median().values,
        "target_eff": g["targeted_productivity"].median().values,
        "wip": g["wip"].median().values,
        "median_eff": g["actual_productivity"].median().values,
    })
    lines["line_id"] = lines["team"] - 1          # line 0-11 = team 1-12

    # Skill: the teams with higher efficiency get higher skill levels
    levels = sorted(cfg["instance"]["skill_levels"])   # [1,1,1,1,2,2,2,2,3,3,3,3]
    rank = lines["median_eff"].rank(method="first").astype(int) - 1
    lines["skill_level"] = [levels[r] for r in rank]

    lines["ot_max_hours"] = cfg["simulation"]["ot_max_hours"]
    return lines.head(cfg["instance"]["n_lines"])      # use only the first n lines (max 12)



def make_orders(df, cfg, rng):
    """Make 40 orders (guide 8.2). Quantity is added in step 3."""
    ic = cfg["instance"]
    n_orders, n_styles = ic["n_orders"], ic["n_styles"]

    # 1. Styles: each style has a complexity and an SMV
    complexity = rng.choice([1, 2, 3], size=n_styles, p=ic["complexity_probs"])
    q = df["smv"].quantile([0, 1/3, 2/3, 1]).values   # real SMV bands
    smv = [rng.uniform(q[c - 1], q[c]) for c in complexity]

    # 2. Orders: each order picks one style
    style_id = rng.integers(0, n_styles, size=n_orders)
    orders = pd.DataFrame({
        "order_id": np.arange(n_orders),
        "style_id": style_id,
        "complexity": complexity[style_id],
        "smv": np.round(np.array(smv)[style_id], 2),
    })

    # 3. Priority 1, 2 or 3 (3 = most important)
    orders["priority"] = rng.choice([1, 2, 3], size=n_orders, p=ic["priority_probs"])

    # 4. Due day: higher priority = earlier due day
    lo, hi = ic["due_day_range"]
    orders["due_day"] = [rng.integers(lo, hi - (p - 1) * 3 + 1) for p in orders["priority"]]

    # 5. Fabric ready day: 0 for 70% of orders, else 1-5
    f_lo, f_hi = ic["fabric_ready_range"]
    late = rng.random(n_orders) < ic["fabric_late_prob"]
    orders["fabric_ready_day"] = np.where(late, rng.integers(f_lo, f_hi + 1, size=n_orders), 0)
    return orders




def add_quantities(orders, lines, cfg, rng):
    """Set quantities so total work = load_factor x normal capacity (guide 8.3)."""
    ic = cfg["instance"]
    shift = cfg["simulation"]["shift_minutes"]
    capacity = lines["workers"].sum() * shift * ic["horizon_days"]

    # random sizes first, then scale them to the right total
    raw = rng.uniform(0.5, 1.5, size=len(orders))
    work_per_piece = orders["smv"] / ic["expected_eff_for_calibration"]
    scale = ic["load_factor"] * capacity / (raw * work_per_piece).sum()

    orders["quantity"] = (np.round(raw * scale / 50) * 50).astype(int)

    real_load = (orders["quantity"] * work_per_piece).sum() / capacity
    print(f"Capacity: {capacity:,} worker-min, final load factor: {real_load:.3f}")
    return orders


def check_feasible(orders, lines):
    """Every order needs at least one line with enough skill (guide 8.2)."""
    max_skill = lines["skill_level"].max()
    assert (orders["complexity"] <= max_skill).all(), "An order has no eligible line!"
    print("Feasibility check passed: every order has an eligible line.")


def save_instance(orders, lines, folder="../data/processed"):
    orders.to_csv(f"{folder}/orders.csv", index=False)
    lines.to_csv(f"{folder}/lines.csv", index=False)
    print("Saved orders.csv and lines.csv")