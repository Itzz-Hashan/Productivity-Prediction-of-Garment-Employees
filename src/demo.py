"""
M12: Terminal demo (for the viva)

What it does:
    Shows the whole project in the terminal in 8 short steps, with a live GA run.
    Press Enter to go to the next step.

Input:  config.yaml, clean data and the saved ML results
Output: text in the terminal, and the Gantt chart of the live run (results/runs/demo/gantt.png)

Run:    python -m src.demo                              (same settings as the report)
        python -m src.demo --load 1.2 --absent 0.2      (what if: more work, more absence)
        add --no-pause to show everything without waiting
"""
import argparse
import time
import warnings
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import edd_plan
from src.encoding import decode, eligible_lines, encode
from src.experiments import test_plan
from src.instance_generator import add_quantities, check_feasible, make_lines, make_orders
from src.main import start_plans
from src.metrics import balanced_plan
from src.optimiser import PlanningProblem, run_nsga2
from src.plots import gantt_chart
from src.scenarios import make_scenarios, mean_scenario
from src.simulator import make_instance, simulate_detail

warnings.filterwarnings("ignore", message=".*non-interactive.*")   # the chart opens as a picture file
FULL = Path("results/runs/full")                 # results saved by src/main.py
GANTT = Path("results/runs/demo/gantt.png")
              



# Saved results of the full experiments (made by the notebooks)
RESULT_FILES = {
    "reports/figures/fig_pareto_main.png": "Pareto front and the baselines",
    "reports/figures/fig_gantt_balanced.png": "Gantt chart of the balanced plan",
    "reports/figures/fig_robustness_boxplot.png": "Lateness on the 500 test weeks",
    "reports/figures/fig_convergence_hv.png": "Convergence of the GA, 10 seeds",
    "results/tables/e4_test_500.csv": "All plans on the 500 test weeks",
    "results/tables/e3_seeds_hv.csv": "HV of the 10 seeds",
    "results/tables/two_vs_three_objectives.csv": "2 objectives vs 3 objectives",
}


def title(text, pause):
    """Wait for Enter, then print a step title."""
    if pause:
        input("\nPress Enter to continue...")
    print("\n" + "=" * 78 + "\n" + text + "\n" + "=" * 78)


def line_tables(records, due, ot_hours):
    """The plan as tables, one for each line (same as notebook 08)."""
    table = pd.DataFrame(records, columns=["Line", "Order", "Start day", "Finish day"])
    table["Due day"] = due[table["Order"]].astype(int)
    table["Result"] = np.where(table["Finish day"] > table["Due day"], "LATE", "On time")
    table = table.round(1)
    for l in range(len(ot_hours)):
        print(f"\nLine {l} (overtime: {ot_hours[l]} h per day)")
        print(table[table["Line"] == l].drop(columns="Line").to_string(index=False))


def main(load=None, absent=None, pause=True):
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if load is not None:
        cfg["instance"]["load_factor"] = load
    if absent is not None:
        cfg["uncertainty"]["abs_max"] = absent
    u, sim, ga = cfg["uncertainty"], cfg["simulation"], cfg["ga"]
    ot_max, ot_step = sim["ot_max_hours"], sim["ot_step"]

    title("STEP 1: THE PROBLEM", pause=False)
    df = pd.read_csv("data/processed/sewing_clean.csv")
    rng = np.random.default_rng(cfg["instance"]["seed"])
    lines = make_lines(df, cfg)
    orders = add_quantities(make_orders(df, cfg, rng), lines, cfg, rng)
    check_feasible(orders, lines)
    print(f"{len(orders)} orders, {len(lines)} sewing lines, {orders['quantity'].sum():,} pieces")
    print("Decide: the line of each order, the sequence, and the overtime of each line")
    print("Goals : f1 = less lateness, f2 = less cost, f3 = fair workload between lines")
    print("\nFirst 5 orders:")
    print(orders.head().to_string(index=False))

    title("STEP 2: MACHINE LEARNING (predicts the efficiency of a line)", pause)
    print(pd.read_csv("results/tables/ml_comparison.csv").round(4).to_string(index=False))
    print("Lower RMSE is better, so we use XGBoost.")

    title("STEP 3: MONTE CARLO (random future weeks)", pause)
    L = len(lines)
    D_max = sim["dmax_factor"] * cfg["instance"]["horizon_days"]
    eff_table, residuals = np.load("models/eff_table.npy"), np.load("models/residuals.npy")
    sc_search = make_scenarios(u["S_search"], L, D_max, residuals, cfg, u["seed_search"])
    sc_test = make_scenarios(u["S_test"], L, D_max, residuals, cfg, u["seed_test"])
    print(f"{u['S_search']} random weeks for the search, {u['S_test']} NEW random weeks for the final test")
    print(f"Random parts: efficiency errors of the ML model, and 0-{u['abs_max']:.0%} absent workers")

    title("STEP 4: NSGA-II (live run)", pause)
    inst = make_instance(lines, orders, cfg)
    eligible = eligible_lines(orders, lines)
    edd = edd_plan(orders, lines, eff_table, eligible, ot_hours=0.0)
    edd_ot = edd_plan(orders, lines, eff_table, eligible, ot_hours=ot_max)
    problem = PlanningProblem(inst, eff_table, sc_search, eligible, ot_max, ot_step, ga["n_obj"])
    print(f"Chromosome: {problem.n_var} numbers | population {ga['pop_size']} | {ga['n_gen']} generations")
    print("Running, please wait...")
    t0 = time.time()
    seeds_x = [encode(edd, eligible, ot_max), encode(edd_ot, eligible, ot_max)]
    res, hist = run_nsga2(problem, cfg, 1, start_plans(1, cfg, problem.n_var, seeds_x))
    print(f"Finished in {time.time() - t0:.1f} s. Plans on the Pareto front: {len(res.F)}")
    print("\nBest value of each goal:")
    print("generation   lateness       cost  imbalance")
    for g in [1, 50, 100, 150, 200]:
        if g <= len(hist.fronts):
            f = hist.fronts[g - 1].min(axis=0)
            print(f"{g:>10} {f[0]:>10.1f} {f[1]:>10,.0f} {f[2]:>10.2f}")

    title(f"STEP 5: COMPARE THE PLANS ON {u['S_test']} NEW WEEKS", pause)
    F = res.F
    picks = {"NSGA-II min lateness": F[:, 0].argmin(), "NSGA-II min cost": F[:, 1].argmin(),
             "NSGA-II fairest": F[:, 2].argmin(), "NSGA-II balanced": balanced_plan(F)}
    plans = {"EDD": edd, "EDD + 2h OT": edd_ot}
    for name, i in picks.items():
        plans[name] = decode(res.X[i], eligible, ot_max, ot_step)
    print(f"{'Plan':<22}{'Lateness':>10}{'Cost':>10}{'Imbalance':>11}{'On time %':>11}")
    for name, plan in plans.items():
        r = test_plan(plan, inst, eff_table, sc_test)
        print(f"{name:<22}{r['f1_mean']:>10.1f}{r['f2_mean']:>10,.0f}{r['f3_mean']:>11.2f}{r['on_time_%']:>11.1f}")
    print("EDD = simple rule: the order with the earliest due day goes first")

    title("STEP 6: THE BALANCED PLAN (one average week)", pause)
    plan = plans["NSGA-II balanced"]
    detail = simulate_detail(plan, inst, eff_table, mean_scenario(L, D_max, cfg))
    line_tables(detail["gantt"], inst["due"], plan.ot_hours)
    print(f"Late orders: {detail['n_late']} of {len(orders)} | style changes: {detail['n_changeovers']}")
    GANTT.parent.mkdir(parents=True, exist_ok=True)
    gantt_chart(detail["gantt"], inst["due"], L, "Balanced plan (average week)", GANTT)
    print("Opening the Gantt chart:", GANTT)
    webbrowser.open(GANTT.resolve().as_uri())

    
    title("STEP 7: FINAL RESULTS OF THE FULL RUN (python -m src.main)", pause)
    if (FULL / "e4_test.csv").exists():
        e4 = pd.read_csv(FULL / "e4_test.csv")
        print(e4[["Plan", "Lateness (average)", "Cost (average)", "Imbalance (average)", "On time %"]].to_string(index=False))
        hv = pd.read_csv(FULL / "e3_seeds_hv.csv")["hv"]
        print(f"\nNSGA-II with {len(hv)} seeds: HV mean {hv.mean():.4f}, std {hv.std(ddof=0):.4f}")
    else:
        print("No saved full run. First run: python -m src.main")

    title("STEP 8: SAVED RESULTS (Ctrl + click a file to open it)", pause)
    for path, text in RESULT_FILES.items():
        print(f"{path:<46}{text}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Terminal demo of the project")
    parser.add_argument("--load", type=float, help="work / capacity, for example 1.2")
    parser.add_argument("--absent", type=float, help="highest absence per day, for example 0.2")
    parser.add_argument("--no-pause", action="store_true", help="do not wait for Enter")
    args = parser.parse_args()
    main(args.load, args.absent, pause=not args.no_pause)
