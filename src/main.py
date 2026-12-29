# runs the main pipeline: python -m src.main (add --quick for a small test)
import argparse
import time
from pathlib import Path

import joblib
import matplotlib
# save the graphs without opening windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from pymoo.indicators.hv import HV
from scipy.stats import ttest_rel

from src.baselines import edd_plan
from src.data_loader import clean, load_raw
from src.efficiency_table import build_eff_table
from src.encoding import decode, eligible_lines, encode
from src.experiments import test_plan
from src.instance_generator import add_quantities, check_feasible, make_lines, make_orders
from src.metrics import balanced_plan
from src.ml_model import compare_models, get_residuals, load_training_data, make_pipeline
from src.optimiser import PlanningProblem, SingleObjectiveProblem, run_ga_single, run_nsga2
from src.plots import gantt_chart
from src.scenarios import make_scenarios, mean_scenario
from src.simulator import evaluate_fast, make_instance, simulate_detail

# best XGBoost settings, found in notebook 02
BEST_PARAMS = {
    "model__colsample_bytree": 0.7352,
    "model__learning_rate": 0.0580,
    "model__max_depth": 2,
    "model__min_child_weight": 4,
    "model__n_estimators": 509,
    "model__subsample": 0.7458,
}


# small settings, only to check that everything works
def quick_settings(cfg):
    cfg["ga"].update(pop_size=30, n_gen=30, seeds=[1, 2])
    cfg["uncertainty"].update(S_search=10, S_test=100)
    return cfg


# first population: 98 random plans + 2 EDD plans
def start_plans(seed, cfg, n_var, seeds_x):
    rng = np.random.default_rng(seed)
    n_random = cfg["ga"]["pop_size"] - len(seeds_x)
    return np.vstack([rng.random((n_random, n_var))] + seeds_x)


# hypervolume (HV): one number for the quality of a Pareto front, bigger is better
def scaled_hv(fronts):
    # scale all the fronts in the same way, so we can compare them
    all_F = np.vstack(fronts)
    lo, hi = all_F.min(axis=0), all_F.max(axis=0)
    hv = HV(ref_point=np.full(len(lo), 1.1))
    return [hv((F - lo) / (hi - lo)) for F in fronts]


def main(config_path="config.yaml", quick=False, retrain=False):
    t0 = time.time()
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if quick:
        cfg = quick_settings(cfg)
    out = Path("results/runs") / ("quick" if quick else "full")
    out.mkdir(parents=True, exist_ok=True)

    # step 1: clean the data
    print("\n[1/7] Data")
    clean_path = out / "sewing_clean.csv"
    df = clean(load_raw(cfg["data"]["raw_path"]), clean_path, cfg["data"]["target_clip"])

    # step 2: compare the ML models
    print("\n[2/7] ML model (E1)")
    X, y, groups = load_training_data(clean_path)
    ml_table = compare_models(X, y, groups).round(4)
    ml_table.to_csv(out / "e1_ml_comparison.csv", index=False)
    print(ml_table.to_string(index=False))
    # normally we use the saved model, so the results stay the same
    if retrain:
        model = make_pipeline("xgboost").set_params(**BEST_PARAMS)
        residuals, _ = get_residuals(model, X, y, groups)
        model.fit(X, y)
        joblib.dump(model, out / "productivity_model.joblib")
        np.save(out / "residuals.npy", residuals)
        print("Trained a new model")
    else:
        model = joblib.load("models/productivity_model.joblib")
        residuals = np.load("models/residuals.npy")
        print("Using the saved model from notebook 02")

    # step 3: make the lines, the orders and the efficiency table
    print("\n[3/7] Lines, orders and efficiency table")
    rng = np.random.default_rng(cfg["instance"]["seed"])
    lines = make_lines(df, cfg)
    orders = add_quantities(make_orders(df, cfg, rng), lines, cfg, rng)
    check_feasible(orders, lines)
    lines.to_csv(out / "lines.csv", index=False)
    orders.to_csv(out / "orders.csv", index=False)
    eff_table = build_eff_table(model, lines, orders, cfg)

    # step 4: make the random weeks and the EDD plans
    print("\n[4/7] Scenarios and baselines")
    u, sim = cfg["uncertainty"], cfg["simulation"]
    L = len(lines)
    D_max = sim["dmax_factor"] * cfg["instance"]["horizon_days"]
    ot_max, ot_step = sim["ot_max_hours"], sim["ot_step"]
    # 30 weeks for the GA and 500 different weeks for the final test
    sc_search = make_scenarios(u["S_search"], L, D_max, residuals, cfg, u["seed_search"])
    sc_test = make_scenarios(u["S_test"], L, D_max, residuals, cfg, u["seed_test"])
    sc_mean = mean_scenario(L, D_max, cfg)
    inst = make_instance(lines, orders, cfg)
    eligible = eligible_lines(orders, lines)
    edd = edd_plan(orders, lines, eff_table, eligible, ot_hours=0.0)
    edd_ot = edd_plan(orders, lines, eff_table, eligible, ot_hours=ot_max)
    # the 2 EDD plans go into the first population
    seeds_x = [encode(edd, eligible, ot_max), encode(edd_ot, eligible, ot_max)]

    # step 5: run NSGA-II with 10 seeds, to see if the results are stable
    print("\n[5/7] NSGA-II with several seeds (E3)")
    n_obj = cfg["ga"]["n_obj"]
    problem = PlanningProblem(inst, eff_table, sc_search, eligible, ot_max, ot_step, n_obj)
    results = []
    for seed in cfg["ga"]["seeds"]:
        res, _ = run_nsga2(problem, cfg, seed, start_plans(seed, cfg, problem.n_var, seeds_x))
        results.append(res)
        print("seed", seed, "| best tardiness", res.F[:, 0].min().round(1))
    e3 = pd.DataFrame({"seed": cfg["ga"]["seeds"],
                       "hv": np.round(scaled_hv([r.F for r in results]), 4)})
    e3.to_csv(out / "e3_seeds_hv.csv", index=False)
    print("HV mean", e3["hv"].mean().round(4), "| std", e3["hv"].std(ddof=0).round(4))


    # step 6: compare all the methods on the 500 new weeks
    print("\n[6/7] Compare all methods on new weeks (E4, E5)")
    # use seed 1, F = the 3 goals, X = the chromosomes
    F, X_best = results[0].F, results[0].X
    np.savez(out / "pareto_seed1.npz", F=F, X=X_best)
    # choose 4 plans from the Pareto front
    picks = {"NSGA-II min lateness": F[:, 0].argmin(),
             "NSGA-II min cost": F[:, 1].argmin(),
             "NSGA-II fairest": F[:, 2].argmin(),
             "NSGA-II balanced": balanced_plan(F)}

    # random search checks 20,000 plans, the same as the GA, so it is fair
    n_random = cfg["ga"]["pop_size"] * cfg["ga"]["n_gen"]
    rng = np.random.default_rng(0)
    best_rand, best_f1 = None, np.inf
    for _ in range(n_random):
        p = decode(rng.random(problem.n_var), eligible, ot_max, ot_step)
        f1 = evaluate_fast(p, inst, eff_table, sc_search)[0]
        if f1 < best_f1:
            best_rand, best_f1 = p, f1
    # GA with only one goal
    sp = SingleObjectiveProblem(inst, eff_table, sc_search, eligible, ot_max, ot_step)
    single = run_ga_single(sp, cfg, 1, start_plans(1, cfg, problem.n_var, seeds_x))

    # test every plan on the 500 weeks
    plans = {"EDD": edd, "EDD + 2h OT": edd_ot, "Best random": best_rand,
             "Single-obj GA": decode(single.X, eligible, ot_max, ot_step)}
    for name, i in picks.items():
        plans[name] = decode(X_best[i], eligible, ot_max, ot_step)
    rows = {name: test_plan(p, inst, eff_table, sc_test) for name, p in plans.items()}
    e4 = pd.DataFrame(rows).T.drop(columns="wt_all").astype(float).round(2)
    e4 = e4.rename(columns={"f1_mean": "Lateness (average)", "f1_std": "Lateness (std)",
                            "f2_mean": "Cost (average)", "f2_std": "Cost (std)",
                            "f3_mean": "Imbalance (average)", "f3_std": "Imbalance (std)",
                            "on_time_%": "On time %", "ot_hours": "Overtime hours (all lines)"})
    e4.to_csv(out / "e4_test.csv", index_label="Plan")
    print(e4.to_string())

    # real scores of the plans on the 500 test weeks
    def real_F(X):
        return np.array([evaluate_fast(decode(x, eligible, ot_max, ot_step), inst, eff_table, sc_test, n_obj)
                         for x in X])

    # deterministic GA: it sees only one average week
    problem_det = PlanningProblem(inst, eff_table, sc_mean, eligible, ot_max, ot_step, n_obj)
    det, sto = [], []
    for seed, res in zip(cfg["ga"]["seeds"], results):
        res_det, _ = run_nsga2(problem_det, cfg, seed, start_plans(seed, cfg, problem.n_var, seeds_x))
        det.append(real_F(res_det.X))
        sto.append(real_F(res.X))
    hvs = scaled_hv(det + sto)
    e5 = pd.DataFrame({"seed": cfg["ga"]["seeds"], "HV deterministic": hvs[:len(det)],
                       "HV stochastic": hvs[len(det):]}).round(4)
    e5.to_csv(out / "e5_normal.csv", index=False)
    print(e5.to_string(index=False))
    # paired t-test: p below 0.05 = probably a real difference
    p_value = ttest_rel(e5["HV deterministic"], e5["HV stochastic"]).pvalue
    print("HV means:", e5["HV deterministic"].mean().round(4), "vs", e5["HV stochastic"].mean().round(4),
          "| paired t-test p =", round(p_value, 4))

    # step 7: draw the graphs and save the balanced plan
    print("\n[7/7] Figures")
    plt.figure(figsize=(10, 6))
    dots = plt.scatter(F[:, 1], F[:, 0], c=F[:, 2], cmap="viridis", s=25, label="NSGA-II front")
    plt.colorbar(dots, label="f3: workload imbalance (days)")
    for name, mark in {"EDD": "s", "EDD + 2h OT": "D", "Single-obj GA": "^"}.items():
        f1, f2 = evaluate_fast(plans[name], inst, eff_table, sc_search)
        plt.scatter(f2, f1, s=90, marker=mark, edgecolor="black", label=name)
    for name, i in picks.items():
        plt.scatter(F[i, 1], F[i, 0], s=220, marker="*", edgecolor="black", label=name)
    plt.xlabel("f2: mean cost"); plt.ylabel("f1: mean weighted tardiness")
    plt.title("Pareto front (3 objectives), baselines and the 4 chosen plans")
    plt.legend()
    plt.savefig(out / "fig_pareto_main.png", dpi=150)
    balanced = simulate_detail(plans["NSGA-II balanced"], inst, eff_table, sc_mean)
    gantt_chart(balanced["gantt"], inst["due"], L, "Balanced plan (average week)",
                out / "fig_gantt_balanced.png")
    plt.close("all")

    # the plan as a table for the manager
    table = pd.DataFrame(balanced["gantt"], columns=["line", "order", "start_day", "end_day"])
    table["due_day"] = inst["due"][table["order"]].astype(int)
    table["late"] = table["end_day"] > table["due_day"]
    table["overtime_hours"] = plans["NSGA-II balanced"].ot_hours[table["line"]]
    table.round(1).to_csv(out / "balanced_plan.csv", index=False)

    print(f"\nFinished in {time.time() - t0:.0f} s. Results are in {out}")
    return e4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the whole project")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--quick", action="store_true", help="small settings for a fast check")
    parser.add_argument("--retrain", action="store_true", help="train the ML model again")
    args = parser.parse_args()
    main(args.config, args.quick, args.retrain)
