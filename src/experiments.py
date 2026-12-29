# M10: test a plan on the 500 new weeks
import numpy as np
from src.simulator import simulate_reference


# run the plan on every test week and return the averages
def test_plan(plan, inst, eff_table, scen):
    wt, cost, imb, late = [], [], [], []
    # one test week each time
    for s in range(scen.noise.shape[0]):
        r = simulate_reference(plan, inst, eff_table, scen.noise[s], scen.present[s])
        wt.append(r["weighted_tardiness"]); cost.append(r["total_cost"]); late.append(r["n_late"])
        imb.append(r["imbalance"])
    N = len(inst["qty"])

    # on time % = orders that are not late
    return {"f1_mean": np.mean(wt), "f1_std": np.std(wt),
            "f2_mean": np.mean(cost), "f2_std": np.std(cost),
            "f3_mean": np.mean(imb), "f3_std": np.std(imb),
            "on_time_%": 100 * (1 - np.mean(late) / N),
            "ot_hours": plan.ot_hours.sum(), "wt_all": np.array(wt)}
