"""
M12: Demo app (Streamlit)

What it does:
    Shows the project in 4 tabs: the problem, the live NSGA-II run,
    the chosen plan, and the test on 500 new weeks.
    It only calls the functions in src/, so the logic is the same as in the report.

Input:  config.yaml, clean data and the saved ML results
Output: an interactive page in the browser

Run:    streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.baselines import edd_plan
from src.encoding import decode, eligible_lines, encode
from src.experiments import test_plan
from src.instance_generator import add_quantities, make_lines, make_orders
from src.main import start_plans
from src.metrics import balanced_plan
from src.optimiser import PlanningProblem, run_nsga2
from src.scenarios import make_scenarios, mean_scenario
from src.simulator import evaluate_fast, make_instance, simulate_detail

BLUE, ORANGE, RED, GREY, GREEN = "#257de0", "#f47230", "#dc3c3d", "#8a94a0", "#00a888"
RULE, RULE_OT = "EDD rule", "EDD rule + 2 h overtime"      # EDD = earliest due date first
GOALS = ["Lateness", "Cost", "Imbalance (days)"]           # f1, f2, f3

STYLE = """<style>
.block-container {max-width: 1150px; padding-top: 4.5rem;}
.banner {background: #12355b; color: white; padding: 22px 28px; border-radius: 12px; margin-bottom: 10px;}
.banner b {font-size: 28px;}
.banner div {color: #d5e3f3; font-size: 16px; margin-top: 4px;}
[data-testid="stMetric"] {background: rgba(37, 125, 224, 0.12); border-radius: 10px; padding: 14px 18px;}
</style>"""
BANNER = """<div class="banner"><b>Garment Sewing-Line Planner</b>
<div>Machine learning predicts, Monte Carlo adds risk, NSGA-II finds the best plans</div></div>"""


# ---------- Calculations ----------

def solve(load, absent, status):
    """Run the whole pipeline for one situation and return everything the tabs need."""
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["instance"]["load_factor"] = load
    cfg["uncertainty"]["abs_max"] = absent
    u, sim, ga = cfg["uncertainty"], cfg["simulation"], cfg["ga"]
    ot_max, ot_step = sim["ot_max_hours"], sim["ot_step"]

    status.write("1. Load the orders, the lines and the ML predictions")
    data = pd.read_csv("data/processed/sewing_clean.csv")
    rng = np.random.default_rng(cfg["instance"]["seed"])
    lines = make_lines(data, cfg)
    orders = add_quantities(make_orders(data, cfg, rng), lines, cfg, rng)
    eff_table, residuals = np.load("models/eff_table.npy"), np.load("models/residuals.npy")
    inst, eligible = make_instance(lines, orders, cfg), eligible_lines(orders, lines)

    status.write(f"2. Monte Carlo: make {u['S_search']} random weeks for the search")
    L, D_max = len(lines), sim["dmax_factor"] * cfg["instance"]["horizon_days"]
    sc_search = make_scenarios(u["S_search"], L, D_max, residuals, cfg, u["seed_search"])
    sc_test = make_scenarios(u["S_test"], L, D_max, residuals, cfg, u["seed_test"])

    status.write(f"3. NSGA-II: {ga['pop_size']} plans, {ga['n_gen']} generations")
    plans = {RULE: edd_plan(orders, lines, eff_table, eligible, ot_hours=0.0),
             RULE_OT: edd_plan(orders, lines, eff_table, eligible, ot_hours=ot_max)}
    problem = PlanningProblem(inst, eff_table, sc_search, eligible, ot_max, ot_step, ga["n_obj"])
    seeds_x = [encode(p, eligible, ot_max) for p in plans.values()]
    res, hist = run_nsga2(problem, cfg, 1, start_plans(1, cfg, problem.n_var, seeds_x))

    status.write(f"4. Test the plans on {u['S_test']} new random weeks")
    F = res.F
    picks = {"Balanced": balanced_plan(F), "Lowest lateness": F[:, 0].argmin(),
             "Lowest cost": F[:, 1].argmin(), "Fairest workload": F[:, 2].argmin()}
    for name, i in picks.items():
        plans[name] = decode(res.X[i], eligible, ot_max, ot_step)
    average_week = mean_scenario(L, D_max, cfg)
    return {
        "load": load, "absent": absent, "cfg": cfg, "orders": orders, "lines": lines,
        "due": inst["due"], "F": F, "plans": plans, "picks": list(picks),
        "best": np.array([front.min(axis=0) for front in hist.fronts]),       # best goals, each generation
        "score": {n: evaluate_fast(p, inst, eff_table, sc_search, n_obj=3) for n, p in plans.items()},
        "test": {n: test_plan(p, inst, eff_table, sc_test) for n, p in plans.items()},
        "week": {n: simulate_detail(p, inst, eff_table, average_week) for n, p in plans.items()},
    }


# ---------- Charts ----------

def line_chart(values, title):
    """Best value of one goal in each generation."""
    fig = go.Figure(go.Scatter(x=np.arange(1, len(values) + 1), y=values, line=dict(color=BLUE, width=2),
                               hovertemplate="Generation %{x}<br>Best value %{y:,.2f}<extra></extra>"))
    fig.update_layout(title=title, height=270, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Generation")
    return fig


def pareto_chart(run, choice):
    """All plans on the Pareto front, the two EDD plans and the chosen plan."""
    F = run["F"]
    hover = "Cost %{x:,.0f}<br>Lateness %{y:.1f}<br>Imbalance %{customdata:.2f} days<extra>%{fullData.name}</extra>"
    fig = go.Figure(go.Scatter(
        x=F[:, 1], y=F[:, 0], customdata=F[:, 2], mode="markers", name="NSGA-II plans", hovertemplate=hover,
        marker=dict(size=10, color=F[:, 2], colorscale=[[0, "#1757ac"], [1, "#84b9f3"]],
                    line=dict(color="white", width=1), colorbar=dict(title="Imbalance<br>(days)"))))
    for name, symbol, color, size in [(RULE, "square", GREY, 13), (RULE_OT, "diamond", GREEN, 13),
                                      (choice, "star", ORANGE, 22)]:
        f = run["score"][name]
        fig.add_scatter(x=[f[1]], y=[f[0]], customdata=[f[2]], mode="markers", name=name, hovertemplate=hover,
                        marker=dict(size=size, symbol=symbol, color=color, line=dict(color="white", width=1)))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Cost (lower is better)",
                      yaxis_title="Lateness (lower is better)", legend=dict(orientation="h", y=1.12))
    return fig


def plan_table(run, name):
    """The plan as a table: one row for each order."""
    table = pd.DataFrame(run["week"][name]["gantt"], columns=["Line", "Order", "Start day", "Finish day"])
    table["Due day"] = run["due"][table["Order"]].astype(int)
    table["Result"] = np.where(table["Finish day"] > table["Due day"], "Late", "On time")
    return table


def gantt(table, n_lines):
    """One bar for each order. The number on the bar is the order number."""
    fig = go.Figure()
    for result, color in [("On time", BLUE), ("Late", RED)]:
        t = table[table["Result"] == result]
        fig.add_bar(y=t["Line"], x=t["Finish day"] - t["Start day"], base=t["Start day"], orientation="h",
                    name=result, marker=dict(color=color, line=dict(color="white", width=2)),
                    text=t["Order"], textposition="inside", insidetextanchor="middle", textangle=0,
                    textfont=dict(color="white"), customdata=t[["Order", "Start day", "Finish day", "Due day"]],
                    hovertemplate="Order %{customdata[0]}<br>Start day %{customdata[1]:.1f}<br>"
                                  "Finish day %{customdata[2]:.1f}<br>Due day %{customdata[3]}<extra></extra>")
    fig.update_layout(barmode="overlay", height=460, margin=dict(l=10, r=10, t=10, b=10), bargap=0.25,
                      xaxis_title="Day", legend=dict(orientation="h", y=1.1),
                      yaxis=dict(tickvals=list(range(n_lines)), ticktext=[f"Line {l}" for l in range(n_lines)],
                                 autorange="reversed"))
    return fig


def box_chart(run, names):
    """Lateness of each plan in the 500 test weeks."""
    fig = go.Figure()
    for name, color in zip(names, [ORANGE, GREY, GREEN]):
        fig.add_box(x=run["test"][name]["wt_all"], name=name, marker_color=color)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      xaxis_title="Lateness in one week (lower is better)", yaxis=dict(autorange="reversed"))
    return fig


# ---------- Page ----------

st.set_page_config(page_title="Garment Sewing-Line Planner", page_icon="🧵", layout="wide")
st.markdown(STYLE + BANNER, unsafe_allow_html=True)

if "run" not in st.session_state:                          # first time: use the settings of the report
    with st.status("Starting: first run with the report settings...", expanded=True) as status:
        st.session_state.run = solve(1.05, 0.10, status)
    st.rerun()

tab1, tab2, tab3, tab4 = st.tabs(["1 · The problem", "2 · Run the GA", "3 · Choose a plan", "4 · Test the plan"])

with tab2:                                                 # first in the code, because it can change the results
    st.subheader("What if the factory has more work, or more absent workers?")
    a, b = st.columns(2)
    load = a.slider("Work compared to normal capacity (%)", 80, 130, 105, 5) / 100
    absent = b.slider("Highest absence per day (%)", 0, 30, 10, 5) / 100
    if st.button("Run NSGA-II", type="primary"):
        with st.status("Running...", expanded=True) as status:
            st.session_state.run = solve(load, absent, status)
            status.update(label="Finished", state="complete", expanded=False)
    run = st.session_state.run
    if (load, absent) != (run["load"], run["absent"]):
        st.warning("You moved a slider. Press Run NSGA-II to update the results.")
    st.markdown(f"**Results for {run['load']:.0%} work and up to {run['absent']:.0%} absence.** "
                f"NSGA-II found {len(run['F'])} good plans. The charts show how the best value "
                "of each goal gets lower.")
    for k, col in enumerate(st.columns(3)):
        col.plotly_chart(line_chart(run["best"][:, k], "Best " + GOALS[k].lower()), key=f"goal{k}")

with tab1:
    st.subheader("Which line sews which order, in what sequence, with how much overtime?")
    orders, lines = run["orders"], run["lines"]
    c = st.columns(4)
    c[0].metric("Orders", len(orders))
    c[1].metric("Sewing lines", len(lines))
    c[2].metric("Styles", orders["style_id"].nunique())
    c[3].metric("Pieces to sew", f"{orders['quantity'].sum():,}")
    st.markdown("#### Three goals")
    c = st.columns(3)
    c[0].info("**1. Less lateness**\n\nFinish orders before the due day. Important orders count more.")
    c[1].info("**2. Less cost**\n\nPay less for overtime. Change the style on a line less often.")
    c[2].info("**3. Fair workload**\n\nGive all lines a similar number of work days.")
    st.markdown("#### How it works")
    c = st.columns(3)
    c[0].markdown("**Machine learning**\n\nXGBoost predicts the efficiency of each line.")
    c[1].markdown("**Monte Carlo**\n\nMakes random weeks with prediction errors and absent workers.")
    c[2].markdown("**NSGA-II**\n\nSearches for plans that are good in all three goals.")
    with st.expander("See the orders and the lines"):
        st.caption("The lines come from the real UCI data. The orders are synthetic.")
        st.dataframe(orders, hide_index=True)
        st.dataframe(lines, hide_index=True)
    with st.expander("See the ML model comparison"):
        st.caption("Lower RMSE is better, so we use XGBoost.")
        st.dataframe(pd.read_csv("results/tables/ml_comparison.csv").round(4), hide_index=True)

with tab3:
    choice = st.radio("Which plan does the manager want?", run["picks"], horizontal=True)
    new, old = run["test"][choice], run["test"][RULE]
    c = st.columns(4)
    for col, name, key, form, good in [(c[0], "On-time orders (%)", "on_time_%", ".1f", "normal"),
                                       (c[1], GOALS[0], "f1_mean", ",.1f", "inverse"),
                                       (c[2], GOALS[1], "f2_mean", ",.0f", "inverse"),
                                       (c[3], GOALS[2], "f3_mean", ".2f", "inverse")]:
        diff = new[key] - old[key]
        col.metric(name, format(new[key], form), format(diff, "+" + form) + " vs EDD", delta_color=good)
    st.caption("Average of 500 new weeks. EDD is a simple rule: the order with the earliest due day goes first. "
               "Green = better than EDD, red = worse.")

    st.markdown("#### The plan in one average week")
    table = plan_table(run, choice)
    st.plotly_chart(gantt(table, len(run["lines"])), key="gantt")
    st.caption("Line numbers start from 0: Line 0 = Team 1 in the dataset, Line 11 = Team 12.")
    st.caption(f"The number on a bar is the order number. Late orders: {run['week'][choice]['n_late']} of "
               f"{len(run['orders'])}. Style changes: {run['week'][choice]['n_changeovers']}.")
    with st.expander("See the plan as a table"):
        table["Overtime (h/day)"] = run["plans"][choice].ot_hours[table["Line"]]
        st.dataframe(table.round(1), hide_index=True)

    st.markdown("#### All good plans (Pareto front)")
    st.plotly_chart(pareto_chart(run, choice), key="pareto")
    st.caption("Each dot is one plan. To get less lateness, we must pay more. Darker dots have a fairer workload. "
               f"Values are averages of the {run['cfg']['uncertainty']['S_search']} search weeks.")

with tab4:
    st.subheader("Does the plan still work in 500 new random weeks?")
    st.markdown(f"The GA never saw these weeks. Chosen plan: **{choice}** (change it in tab 3).")
    st.plotly_chart(box_chart(run, [choice, RULE, RULE_OT]), key="box")
    st.markdown("#### All plans, average of the 500 weeks")
    rows = {n: [t["on_time_%"], t["f1_mean"], t["f1_std"], t["wt_all"].max(), t["f2_mean"], t["f3_mean"]]
            for n, t in run["test"].items()}
    result = pd.DataFrame(rows, index=["On time (%)", "Lateness", "Lateness (std)", "Lateness (worst week)",
                                       "Cost", "Imbalance (days)"]).T
    st.dataframe(result.style.format("{:,.1f}").format("{:,.0f}", subset=["Cost"])
                 .format("{:.2f}", subset=["Imbalance (days)"]))
