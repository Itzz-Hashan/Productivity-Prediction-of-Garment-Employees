# tests for simulator.py
import numpy as np

from src.encoding import Plan
from src.scenarios import Scenarios
from src.simulator import simulate_reference, evaluate, evaluate_fast


# very small example: 2 lines and 3 orders, easy to calculate by hand
def tiny_case(style=(0, 1, 2), fabric=(0, 0, 0)):
    inst = {
        "workers": np.array([10.0, 10.0]),
        "smv": np.array([24.0, 24.0, 48.0]),
        "qty": np.array([100.0, 200.0, 50.0]),
        "due": np.array([1.0, 1.0, 1.0]),
        "weight": np.array([1.0, 2.0, 3.0]),
        "style": np.array(style),
        "fabric": np.array(fabric),
        "shift": 480,
        "lc": np.array([1.0, 1.0, 1.0]),
        "eff_clip": [0.2, 1.2],
        "ot_step": 0.5,
        "ot_cost": 1.5,
        "co_cost": 30,
    }
    # efficiency is 0.8 everywhere, no random errors and nobody is absent
    eff_table = np.full((2, 3, 5), 0.8)
    D = 10
    scen = Scenarios(np.zeros((1, 2, D)), np.ones((1, 2, D)))
    plan = Plan(assign=np.array([0, 0, 1]), priority=np.array([0, 1, 2]),
                ot_hours=np.array([0.0, 0.0]))
    return inst, eff_table, scen, plan


def run(plan, inst, eff_table, scen):
    return simulate_reference(plan, inst, eff_table, scen.noise[0], scen.present[0])


# line 0 has 10 workers x 480 = 4800 minutes in a day
# order 0 needs 100 x 24 / 0.8 = 3000 minutes, so it finishes at 3000 / 4800 = 0.625
# order 1 needs 6000 minutes: 1800 on day 0 and 4200 on day 1, so 1 + 4200 / 4800 = 1.875
# order 2 is on line 1: 50 x 48 / 0.8 = 3000 minutes, so 0.625
# only order 1 is late: 0.875 days x weight 2 = 1.75
def test_hand_calculation():
    inst, eff, scen, plan = tiny_case()
    r = run(plan, inst, eff, scen)
    assert np.allclose(r["finish"], [0.625, 1.875, 0.625])
    assert np.isclose(r["weighted_tardiness"], 1.75)
    assert np.isclose(r["total_cost"], 30)


# more overtime must not make an order later
def test_more_overtime_not_later():
    inst, eff, scen, plan = tiny_case()
    base = run(plan, inst, eff, scen)["finish"]
    plan.ot_hours = np.array([2.0, 2.0])
    more = run(plan, inst, eff, scen)["finish"]
    assert np.all(more <= base + 1e-9)


# fabric comes on day 3, so the order cannot finish before day 3
def test_fabric_ready_day_respected():
    inst, eff, scen, plan = tiny_case(fabric=(3, 0, 0))
    r = run(plan, inst, eff, scen)
    assert r["finish"][0] >= 3


# same style on the same line = no style change cost
def test_same_style_no_changeover():
    inst, eff, scen, plan = tiny_case(style=(5, 5, 2))
    r = run(plan, inst, eff, scen)
    assert r["n_changeovers"] == 0
    assert np.isclose(r["total_cost"], 0)


# the fast simulator must give the same answer as the simple one
def test_fast_equals_reference():
    rng = np.random.default_rng(0)
    inst, eff, _, _ = tiny_case()
    scen = Scenarios(rng.normal(0, 0.06, (20, 2, 10)), rng.uniform(0.9, 1, (20, 2, 10)))
    for _ in range(20):
        plan = Plan(rng.integers(0, 2, 3), rng.permutation(3), rng.choice([0, 0.5, 1, 2], 2))
        assert np.allclose(evaluate(plan, inst, eff, scen, n_obj=3),
                           evaluate_fast(plan, inst, eff, scen, n_obj=3))


# line 0 works 1.875 days and line 1 works 0.625 days, so std = 0.625
def test_imbalance_hand_calculation():
    inst, eff, scen, plan = tiny_case()
    r = run(plan, inst, eff, scen)
    assert np.isclose(r["imbalance"], 0.625)
