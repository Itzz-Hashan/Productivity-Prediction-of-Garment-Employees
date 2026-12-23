"""
M10: Experiments E1-E6

What it does:
    Run the experiments that give the report its results (ML comparison, tuning,
    main NSGA-II run, baseline comparison, deterministic vs stochastic, S sensitivity).

Input:  plans + the 500 test scenarios
Output: tables in results/tables/ and saved runs in results/runs/

Status: empty for now. We write the code in Milestone 8.
"""
import numpy as np
from src.simulator import simulate_reference

def test_plan(plan, inst, eff_table, scen):
    """Run one plan on every test scenario and give summary numbers."""
    wt, cost, imb, late = [], [], [], []
    for s in range(scen.noise.shape[0]):
        r = simulate_reference(plan, inst, eff_table, scen.noise[s], scen.present[s])
        wt.append(r["weighted_tardiness"]); cost.append(r["total_cost"]); late.append(r["n_late"])
        imb.append(r["imbalance"])
    N = len(inst["qty"])
    
    return {"f1_mean": np.mean(wt), "f1_std": np.std(wt),
            "f2_mean": np.mean(cost), "f2_std": np.std(cost),
            "f3_mean": np.mean(imb), "f3_std": np.std(imb),
            "on_time_%": 100 * (1 - np.mean(late) / N),
            "ot_hours": plan.ot_hours.sum(), "wt_all": np.array(wt)}