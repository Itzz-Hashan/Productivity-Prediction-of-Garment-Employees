"""Tests for the simulator: a small hand-calculated case, overtime, fabric ready day, same style, numba = reference."""
import numpy as np

from src.encoding import Plan
from src.scenarios import Scenarios
from src.simulator import simulate_reference, evaluate, evaluate_fast


def tiny_case(style=(0, 1, 2), fabric=(0, 0, 0)):
    """2 lines, 3 orders, no noise, full attendance, no learning curve."""
    inst = {
        "workers": np.array([10.0, 10.0]),
        "smv": np.array([24.0, 24.0, 48.0]),
        "qty": np.array([100.0, 200.0, 50.0]),
        "due": np.array([1.0, 1.0, 1.0]),
        "weight": np.array([1.0, 2.0, 3.0]),
        "style": np.array(style),
        "fabric": np.array(fabric),
        "shift": 480,
        "lc": np.array([1.0, 1.0, 1.0]),      # no learning curve
        "eff_clip": [0.2, 1.2],
        "ot_step": 0.5,
        "ot_cost": 1.5,
        "co_cost": 30,
    }
    eff_table = np.full((2, 3, 5), 0.8)       # efficiency 0.8 everywhere
    D = 10
    scen = Scenarios(np.zeros((1, 2, D)), np.ones((1, 2, D)))   # no noise, all present
    plan = Plan(assign=np.array([0, 0, 1]), priority=np.array([0, 1, 2]),
                ot_hours=np.array([0.0, 0.0]))
    return inst, eff_table, scen, plan


def run(plan, inst, eff_table, scen):
    return simulate_reference(plan, inst, eff_table, scen.noise[0], scen.present[0])


def test_hand_calculation():
    # Line 0 capacity per day = 10 workers x 480 min = 4800 worker-min.
    # Order 0: 100 x 24 / 0.8 = 3000 worker-min -> finish 3000/4800 = 0.625
    # Order 1: 200 x 24 / 0.8 = 6000. Day 0 has 1800 left -> 1800 x 0.8 / 24 = 60 pieces.
    #          140 pieces left = 4200 worker-min on day 1 -> finish 1 + 4200/4800 = 1.875
    # Order 2 (line 1): 50 x 48 / 0.8 = 3000 -> finish 0.625
    # Tardiness: only order 1 is late, 0.875 days x weight 2 = 1.75
    # Cost: no overtime, 1 style change on line 0 -> 30
    inst, eff, scen, plan = tiny_case()
    r = run(plan, inst, eff, scen)
    assert np.allclose(r["finish"], [0.625, 1.875, 0.625])
    assert np.isclose(r["weighted_tardiness"], 1.75)
    assert np.isclose(r["total_cost"], 30)


def test_more_overtime_not_later():
    inst, eff, scen, plan = tiny_case()
    base = run(plan, inst, eff, scen)["finish"]
    plan.ot_hours = np.array([2.0, 2.0])
    more = run(plan, inst, eff, scen)["finish"]
    assert np.all(more <= base + 1e-9)


def test_fabric_ready_day_respected():
    inst, eff, scen, plan = tiny_case(fabric=(3, 0, 0))   # order 0 fabric on day 3
    r = run(plan, inst, eff, scen)
    assert r["finish"][0] >= 3


def test_same_style_no_changeover():
    inst, eff, scen, plan = tiny_case(style=(5, 5, 2))   # orders 0 and 1 same style
    r = run(plan, inst, eff, scen)
    assert r["n_changeovers"] == 0
    assert np.isclose(r["total_cost"], 0)


def test_fast_equals_reference():
    rng = np.random.default_rng(0)
    inst, eff, _, _ = tiny_case()
    scen = Scenarios(rng.normal(0, 0.06, (20, 2, 10)), rng.uniform(0.9, 1, (20, 2, 10)))
    for _ in range(20):
        plan = Plan(rng.integers(0, 2, 3), rng.permutation(3), rng.choice([0, 0.5, 1, 2], 2))
        assert np.allclose(evaluate(plan, inst, eff, scen, n_obj=3),
                           evaluate_fast(plan, inst, eff, scen, n_obj=3))





def test_imbalance_hand_calculation():
    # Line 0 works 1.875 days, line 1 works 0.625 days. Mean 1.25, std 0.625.
    inst, eff, scen, plan = tiny_case()
    r = run(plan, inst, eff, scen)
    assert np.isclose(r["imbalance"], 0.625)        