# Implementation Guide: Robust Garment Production Planning with ML + NSGA-II

> **For Claude Code:** This file is the full specification for the coursework software.
> Read the whole file before writing code. Build in the milestone order in **Section 20**.
> After each milestone, run the tests and print a short summary of what works.
> Do not change the core design decisions in **Section 3** without asking the student first.
> Write the code clearly and with comments: the student must explain every part in a **viva**.

---

## 0. Quick summary

| Item | Value |
|---|---|
| Module | CM4607 Computational Intelligence (RGU), Part A coursework |
| Student | Hashan |
| Topic | Robust production planning for garment sewing lines using ML-predicted productivity, Monte Carlo simulation and NSGA-II |
| Language | Python 3.11 |
| Main libraries | pandas, numpy, scikit-learn, xgboost, pymoo, numba, matplotlib, plotly, streamlit, pyyaml, pytest |
| Dataset | UCI "Productivity Prediction of Garment Employees" (id 597) + a synthetic order book |
| Deliverables | 1) Software (zip), 2) Report PDF (max 4000 words), 3) Demo + viva |
| Deadline | Last week of December 2026 (exact date announced by the module team) |

**The pipeline in one line:**
`Orders + Lines → ML predicts line efficiency → Monte Carlo makes many future weeks → Simulator scores each plan → NSGA-II finds the best plans → Compare with baselines → Show results`

---

## 1. What the coursework is marked on (design every part for these)

The brief has 5 tasks:
1. Identify an industry application where evolutionary algorithms are useful.
2. Justify why an EA is needed (not a normal IT solution or numerical optimisation).
3. Draw a holistic view and a **modular diagram** of the AI solution.
4. Define the **chromosome, fitness function and constraints**.
5. Implement with an appropriate API framework and **demonstrate the findings**.

The marking grid needs these for an **A grade**:

| Criterion | What gets an A | What this means for the code |
|---|---|---|
| Problem identification | Real industry problem, a huge number of permutations, **needs ML support** | Realistic scale (40 orders, 12 lines), and a real ML model inside the loop |
| Justification for GA | **Simulate the future under risk and uncertainty**, then optimise the objective on the simulated scenarios | A Monte Carlo scenario module, with fitness = statistics over the scenarios. Also run the **deterministic vs stochastic** experiment (E5) to prove it matters |
| Modular diagram | Every module with its **inputs and outputs**, all integrated | Code modules map 1-to-1 to the diagram boxes (Section 4) |
| Implementation (3 subgrades, the biggest weight) | **An end-to-end prototype** that simulates the whole method | `python -m src.main` runs everything, plus a Streamlit demo app |

The viva also counts: the student must defend every design choice. Keep the code readable.
The part-A brief allows **full GenAI use**, but it must be acknowledged in the report.

---

## 2. The problem (domain explanation)

A garment factory receives **orders** from buyers. Each order has:
- a **style** (for example T-shirt, polo, leggings or bra), with a **complexity** level
- a **quantity** in pieces
- an **SMV** (Standard Minute Value): the minutes needed to sew one piece
- a **due date** (the ship date)
- a **buyer priority** (weight)
- a **fabric ready day** (the order can't start before this)

The factory has **12 sewing lines** (teams). Each line has a number of workers and a skill level.

Every planning period, the planner decides:
1. **Assignment:** which line makes each order
2. **Sequence:** the order in which each line makes its orders
3. **Overtime:** how many overtime hours each line works per day

**What makes it hard:**
- **Style changeover:** when a line starts a new style, efficiency drops for a few days (learning curve).
- **Uncertain productivity:** efficiency changes with style difficulty, overtime, incentive and team, and it also changes randomly from day to day.
- **Absenteeism:** some workers are absent each day (random).
- **Conflicting goals:** fewer late orders needs more overtime, and more overtime costs more money.
- **Size:** 12^40 assignments × the possible sequences × the overtime levels. Exhaustive search is impossible.

---

## 3. Core design decisions (fixed, do not change without asking)

1. **The optimiser is NSGA-II** (pymoo). It is a multi-objective genetic algorithm.
2. **Encoding: random keys.** All genes are real numbers in [0, 1]. This keeps standard SBX crossover and polynomial mutation valid, and it makes the skill constraint **always satisfied** by the decoder (see Section 9).
3. **The ML model predicts line efficiency** (`actual_productivity` in the dataset) from plan features. During optimisation the predictions come from a **precomputed table** (not live model calls), so the search stays fast.
4. **Uncertainty comes from Monte Carlo scenarios:** (a) ML residual noise added to efficiency, and (b) random absenteeism. Every chromosome in a run is scored on the **same** scenario set (common random numbers).
5. **Two scenario sets:** `S_search = 30` scenarios during the search, and `S_test = 500` **new** scenarios (a different seed) for the final evaluation.
6. **Objectives:** (1) minimise the expected weighted tardiness, and (2) minimise the expected total cost. The optional 3rd objective is risk: CVaR90 of weighted tardiness.
7. **Baselines produce plans in the same "decoded plan" format**, so every method is judged by the same simulator.
8. **Everything is reproducible:** all randomness uses seeds from `config.yaml`.
9. **Only public data + synthetic data.** No company data of any kind.

---

## 4. System architecture (modules = diagram boxes)

| # | Module | File | Input | Output |
|---|---|---|---|---|
| M1 | Data loader & cleaner | `src/data_loader.py` | Raw UCI CSV | Clean sewing dataframe |
| M2 | Productivity model (ML) | `src/ml_model.py` | Clean data | Trained model, metrics, out-of-fold residuals |
| M3 | Instance generator (synthetic) | `src/instance_generator.py` | Data statistics + config | `orders.csv`, `lines.csv` |
| M4 | Efficiency table builder | `src/efficiency_table.py` | Model + orders + lines | `eff_table[line, order, ot_level]` |
| M5 | Uncertainty / scenario generator | `src/scenarios.py` | Residuals + absenteeism settings + seed | `noise[S, L, D]`, `present_frac[S, L, D]` |
| M6 | Schedule simulator (decoder + evaluator) | `src/simulator.py` | Decoded plan + instance + eff_table + scenarios | Finish times, tardiness, cost, KPIs per scenario |
| M7 | Encoding / decoding | `src/encoding.py` | Chromosome vector x | Decoded plan (assign, sequence, overtime) |
| M8 | Optimiser (NSGA-II) | `src/optimiser.py` | Problem definition + GA settings | Pareto set (X) and front (F), history |
| M9 | Baselines | `src/baselines.py` | Instance + eff_table | Decoded plans (EDD, EDD+OT, random, single-objective GA) |
| M10 | Experiments & evaluation | `src/experiments.py`, `src/metrics.py` | Plans + test scenarios | Tables + figures in `results/` |
| M11 | Visualisation | `src/plots.py` | Results | Pareto, convergence, Gantt, box plots |
| M12 | Demo app | `app.py` (Streamlit) | Everything above | Interactive end-to-end demo |
| — | Pipeline runner | `src/main.py` | `config.yaml` | Runs M1→M11 end to end |

**Data flow:**
```
UCI CSV → M1 → M2 → (model, residuals)
                         │
data stats → M3 → orders, lines
                         │
model + orders + lines → M4 → eff_table
residuals + config → M5 → scenarios
                         │
NSGA-II (M8) ⇄ M7 decode ⇄ M6 simulate (eff_table, scenarios) → objectives
                         │
M9 baselines → M6 on test scenarios → M10 metrics → M11 plots → M12 app
```

---

## 5. Folder structure

```
garment-planning-ga/
├── README.md                 # how to install and run, short project description
├── requirements.txt
├── config.yaml               # ALL parameters and seeds (Section 17)
├── data/
│   ├── raw/                  # garments_worker_productivity.csv (UCI)
│   ├── processed/            # clean data, orders.csv, lines.csv
├── models/                   # saved ML model (.joblib), residuals (.npy), eff_table (.npy)
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── ml_model.py
│   ├── instance_generator.py
│   ├── efficiency_table.py
│   ├── scenarios.py
│   ├── encoding.py
│   ├── simulator.py
│   ├── optimiser.py
│   ├── baselines.py
│   ├── metrics.py
│   ├── experiments.py
│   ├── plots.py
│   └── main.py
├── app.py                    # Streamlit demo
├── notebooks/
│   └── 01_data_exploration.ipynb   # exploratory data analysis (NOT the EDA algorithm)
├── tests/
│   ├── test_encoding.py
│   ├── test_simulator.py
│   └── test_pipeline_smoke.py
└── results/
    ├── figures/
    ├── tables/
    └── runs/                 # saved Pareto sets, histories per seed
```

---

## 6. Dataset (M1)

### 6.1 Source
- **UCI Machine Learning Repository: "Productivity Prediction of Garment Employees"**, id 597, CC BY 4.0
- Page: https://archive.ics.uci.edu/dataset/597/productivity+prediction+of+garment+employees
- DOI: 10.24432/C51S6D
- Download options:
  - Manual: download the zip from the UCI page and put the CSV in `data/raw/` (the file is usually named `garments_worker_productivity.csv`; check the name).
  - Code: `pip install ucimlrepo`, then
    ```python
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=597)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    ```
  - `data_loader.py` should try the local CSV first, then fall back to `ucimlrepo`.

### 6.2 Known facts
- 1,197 rows, 15 columns. One row = one team on one day.
- 506 missing values, all in `wip` (these are the finishing-department rows).
- 12 teams. The data is from a garment factory (the incentive is in BDT, Bangladeshi taka).

| Column | Meaning | Notes |
|---|---|---|
| date | date (M/D/YYYY) | not used as a model feature |
| quarter | week of the month: Quarter1–Quarter5 | not used in the planning model |
| department | sewing / finishing | **keep sewing only** |
| day | weekday | not used in the planning model |
| team | team number 1–12 | = sewing line id |
| targeted_productivity | target set by management | feature |
| smv | standard minute value of the style | **key feature** |
| wip | unfinished items on the line | feature (sewing rows have values) |
| over_time | overtime **minutes for the whole team** that day | **key feature**, see 6.4 |
| incentive | bonus paid to the team (BDT) | feature |
| idle_time | minutes production stopped | feature |
| idle_men | workers idle | feature |
| no_of_style_change | style changes | feature |
| no_of_workers | workers in the team | feature |
| actual_productivity | achieved efficiency (about 0–1, some values > 1) | **target** |

### 6.3 Cleaning steps (print the result of every check)
1. Strip spaces and lowercase all text columns. **Print `df.department.unique()` first.** The raw data is known to have spelling problems (for example `"sweing"` for sewing, and `"finishing "` with a trailing space). Map every variant to `sewing` / `finishing`.
2. Keep only `department == "sewing"` (expected to be about 690 rows; print the real number).
3. Check for missing values in the sewing rows (expected to be 0 for `wip`). If there are any, fill them with the team median.
4. Target: keep `actual_productivity` as it is, but **clip it to [0, 1.2]** for training, and print how many values are above 1.0 (an outperforming team is a real event, so don't delete those rows).
5. Check for duplicates and print the basic statistics (`describe()`) for the report.
6. Save to `data/processed/sewing_clean.csv`.

### 6.4 Overtime unit check (important)
`over_time` is believed to be the **total team minutes** (for example 7080 = 59 workers × 120 min). Verify it:
- compute `over_time / no_of_workers` and print its distribution (it should look like 0–240 minutes per worker).
- If that is true: `over_time_feature = ot_hours_per_worker × 60 × no_of_workers`.
- If it is not true, stop and report this to the student before continuing.

### 6.5 Exploration notebook (`notebooks/01_data_exploration.ipynb`)
Make the plots for the report: the target distribution, efficiency by team, SMV vs efficiency, overtime vs efficiency, style change vs efficiency, and a correlation heatmap. Save the PNGs to `results/figures/`.

---

## 7. ML productivity model (M2)

### 7.1 Features for the **planning model** (the one the simulator uses)
Use only the features that are known or controllable when planning:
- `team` (categorical: one-hot, or native categorical in XGBoost)
- `smv`
- `over_time` (team minutes, see 6.4)
- `no_of_workers`
- `incentive`
- `targeted_productivity`
- `wip`
- `no_of_style_change`
- `idle_time`, `idle_men` (set to 0 when planning; they can stay in training)

Do **not** use `date`, `day` or `quarter` in the planning model (the planner cannot set them, and they would add a mismatch with the simulation). As an extra, train a "full features" model too and report whether those columns add much (this is a good discussion point).

### 7.2 Models to compare
- Linear Regression (baseline)
- Random Forest Regressor
- XGBoost Regressor
- (optional) Gradient Boosting from scikit-learn

### 7.3 Validation
- **5-fold cross-validation, grouped by date** (`GroupKFold` with groups = date), so the same day doesn't leak between the folds. If that is hard, use KFold with shuffle and a fixed seed, and say so in the report.
- Metrics: MAE, RMSE, R². Save a table to `results/tables/ml_comparison.csv`.
- A small hyperparameter search for the best model (`RandomizedSearchCV`, about 30 iterations, seed fixed).
- Plots: predicted vs actual, residual histogram, feature importance (or SHAP if quick).

### 7.4 Residuals for uncertainty (very important)
- Compute **out-of-fold residuals**: `r = actual − predicted` from the cross-validation predictions (not training-set residuals, because those are too small).
- Save them to `models/residuals.npy`. M5 uses them to make realistic noise.
- Print the mean and std of the residuals (the mean should be close to 0).

### 7.5 Save
- The final model trained on all the sewing data: `models/productivity_model.joblib`
- The feature list and preprocessing in the same pipeline object (use a scikit-learn `Pipeline`).

---

## 8. Synthetic instance generator (M3)

The dataset has **no orders, no skills and no costs**, so we generate a realistic instance. All values are drawn from the config with a fixed seed. The report must explain that the instance is synthetic but calibrated to the real data.

### 8.1 Lines (`lines.csv`, 12 rows)
| Column | How to generate |
|---|---|
| line_id | 0–11 (maps to team 1–12) |
| workers | median `no_of_workers` of that team in the sewing data (rounded) |
| skill_level | 1, 2 or 3 (the max complexity the line can sew). Default: 4 lines with level 1, 4 lines with level 2, 4 lines with level 3. Assign higher levels to the teams with higher median efficiency |
| incentive | median incentive of that team in the data |
| target_eff | median `targeted_productivity` of that team |
| wip | median `wip` of that team |
| ot_max_hours | 2.0 (from config) |

### 8.2 Orders (`orders.csv`, 40 rows)
| Column | How to generate |
|---|---|
| order_id | 0–39 |
| style_id | 15 different styles; several orders can share a style (then no changeover between them) |
| complexity | 1 (simple) 40%, 2 (medium) 40%, 3 (complex) 20% |
| smv | from the complexity band, using the **real SMV quantiles of the sewing data**: the low third → complexity 1, the middle third → 2, the top third → 3. Sample uniformly inside the band |
| quantity | calibrated (see 8.3) |
| due_day | integer between `due_min` and `due_max` (default 4–14), with tighter due dates for higher priority |
| priority | 1, 2 or 3 (the weight in tardiness) |
| fabric_ready_day | 0 for 70% of the orders, otherwise 1–5 |

**Feasibility rule:** every order must have at least 1 eligible line (`line.skill_level >= order.complexity`). Assert this.

### 8.3 Quantity calibration (so the problem is interesting)
- Normal capacity (worker-minutes) = Σ_lines workers × 480 × horizon_days.
- Required worker-minutes of an order = quantity × smv / expected_efficiency (use about 0.7).
- Scale the quantities so the **total required ≈ load_factor × normal capacity**, with `load_factor = 1.05` (slightly overloaded). Then overtime and good sequencing really matter, and it is not trivial or impossible.
- Round the quantities to the nearest 50. Print the final load factor.

### 8.4 Costs (in "cost units"; currency is not important)
- `ot_cost_per_worker_hour = 1.5` (the base wage = 1.0, overtime is paid at 1.5×)
- `changeover_cost = 30` per style change on a line (the setup activity)
- These are used only in objective 2. Lateness is objective 1, so tardiness needs no money value.

Save the instance to `data/processed/` and also as a JSON snapshot in `results/runs/instance.json`.

---

## 9. Chromosome, encoding and decoding (M7)

### 9.1 Chromosome (random keys, all genes in [0, 1])
Let N = number of orders (40) and L = number of lines (12).

| Part | Genes | Meaning | Decoding |
|---|---|---|---|
| A: assignment | N | line for each order | `eligible = lines with skill >= complexity[j]`; `line[j] = eligible[min(int(x * len(eligible)), len(eligible) - 1)]` |
| B: sequence keys | N | priority of each order | `sequence = argsort(keys)` (a smaller key = earlier). Each line takes its orders in this global order |
| C: overtime | L | overtime hours/worker/day for each line | `ot = round_to_step(x * ot_max, step = 0.5)` → levels {0, 0.5, 1, 1.5, 2} |

Total `n_var = 2N + L = 92`.

**Why random keys (for the viva):**
- Any crossover or mutation result is still a valid plan, so there is no repair step for assignment or sequence.
- The skill constraint is satisfied **by construction** (the decoder only chooses eligible lines).
- The standard real-coded operators (SBX, polynomial mutation) can be used for all three parts.
- This is a well-known method for sequencing problems (Bean, 1994).

### 9.2 Decoded plan format (shared by every method)
```python
@dataclass
class Plan:
    assign: np.ndarray    # shape (N,), int, line index of each order
    priority: np.ndarray  # shape (N,), int, the rank of each order (0 = first)
    ot_hours: np.ndarray  # shape (L,), float, overtime hours per worker per day
```
`encoding.decode(x, instance) -> Plan`.
Write `encoding.encode(plan, instance) -> x` too (an approximate inverse) so baseline plans can be put into the initial population.

### 9.3 Constraints (all of them, and how each is handled)
| Constraint | Type | How it is handled |
|---|---|---|
| A line can sew only orders with complexity ≤ its skill | hard | the decoder chooses only eligible lines (always satisfied) |
| Each order goes to exactly one line | hard | the encoding (one gene per order) |
| Overtime ≤ ot_max per worker per day | hard | the decoder maps genes to [0, ot_max] |
| An order cannot start before its fabric_ready_day | hard | the simulator (a line skips to the next ready order, or idles) |
| Finish before the due date | soft | the tardiness objective |
| (optional) Total overtime budget per week | soft | a pymoo inequality constraint `G = total_ot − budget ≤ 0` |

---

## 10. Scenario generator (M5)

Make arrays for S scenarios, L lines and D_MAX days:
- `noise[s, l, d]`: an additive efficiency error, **sampled with replacement from the out-of-fold residuals** (bootstrap). Optional: add a day-level shared shock (a factory-wide bad day) with a small std, from config.
- `present_frac[s, l, d]`: the fraction of workers present = `1 − absent`, with `absent ~ Uniform(0, abs_max)`, `abs_max = 0.10` by default. (Optional: Beta distribution.)
- `D_MAX = 3 × horizon_days` (so late orders can still finish and their tardiness can be measured).

Functions:
```python
make_scenarios(S: int, L: int, D_max: int, residuals: np.ndarray, cfg, seed: int) -> Scenarios
# Scenarios = dataclass(noise: float32[S, L, D], present: float32[S, L, D])
```
- The search set uses `seed_search` and `S_search = 30`.
- The test set uses `seed_test` (different) and `S_test = 500`.
- For the deterministic experiment (E5): a "mean scenario", S = 1, noise = 0, present = 1 − abs_max/2.

---

## 11. Efficiency table (M4)

Calling the ML model inside the GA would be far too slow, so we **precompute** all the predictions once:

`eff_table[l, j, k]` = predicted efficiency when line `l` sews order `j` with overtime level `k`.
- L × N × K = 12 × 40 × 5 = 2,400 predictions (instant).
- Features for each entry: team = l+1, smv = smv[j], over_time = ot_level[k] × 60 × workers[l], no_of_workers = workers[l], incentive = line incentive, targeted_productivity = line target, wip = line wip, no_of_style_change = 0, idle_time = 0, idle_men = 0.
- `no_of_style_change = 0` because the changeover effect is modelled **explicitly** by the learning curve in the simulator (this avoids counting it twice). Say this in the report.
- Clip the predictions to [0.25, 1.1].
- Save to `models/eff_table.npy`.

---

## 12. Schedule simulator (M6), the most important module

### 12.1 Rules
- Day length: `SHIFT = 480` minutes. Overtime adds `ot_hours[l] × 60` minutes per worker, every working day.
- Daily capacity of line l on day d in scenario s (in **worker-minutes**):
  `cap = workers[l] × present[s, l, d] × (480 + 60 × ot_hours[l])`
- Efficiency of order j on line l on day d in scenario s:
  `eff = clip(eff_table[l, j, k(l)] + noise[s, l, d], 0.2, 1.2) × LC[day_on_order]`
- **Learning curve** after a style change: `LC = [0.60, 0.80, 0.90]` for the 1st, 2nd and 3rd day of a new style, then 1.0. If the next order has the **same style_id** as the previous one, there is no changeover (LC continues at 1.0, no changeover cost).
- Worker-minutes needed to finish the remaining quantity: `need = remaining[j] × smv[j] / eff`.
- The orders on each line are processed in `priority` order, **but** if the next order is not ready (fabric_ready_day > d), take the first ready order in the list. If none is ready, the line is idle for the rest of the day.
- An order may finish in the middle of a day; the next order starts on the same day with the remaining minutes.
- The finish time is fractional: `finish = d + used_fraction_of_day`. An order is on time if `finish <= due_day`.
- If an order is still not finished at D_MAX: `finish = D_MAX + remaining × smv / (eff_mean × workers × 480)` (an estimate), and log a warning count.

### 12.2 Outputs per scenario
- `finish[j]`, `tardiness[j] = max(0, finish[j] − due_day[j])`
- `weighted_tardiness = Σ priority[j] × tardiness[j]`
- `ot_cost = Σ_l Σ_days_worked workers[l] × present × ot_hours[l] × ot_cost_per_worker_hour` (overtime is paid only on the days the line actually works)
- `changeover_cost = n_changeovers × changeover_cost`
- `total_cost = ot_cost + changeover_cost`
- KPIs: on-time rate, number of late orders, makespan, total overtime hours, idle minutes
- For the Gantt chart: a record list `(line, order, start, end)` (only needed for one chosen scenario or the mean scenario)

### 12.3 Objectives (over the S scenarios)
- `f1 = mean(weighted_tardiness)`
- `f2 = mean(total_cost)`
- `f3 (optional) = CVaR_0.9(weighted_tardiness)` = the mean of the worst 10% of scenarios

### 12.4 Speed
- Write a **pure Python reference version** (`simulate_reference`) for testing and clarity.
- Write a **numba `@njit` version** (`simulate_fast`) that loops over the scenarios. It must give the same results as the reference (test this with `np.allclose`).
- Target: one plan × 30 scenarios in about 1 ms or less. Print a timing benchmark.
- Use plain numpy arrays (no objects) inside the numba function.

### 12.5 Interface
```python
evaluate(plan: Plan, inst: Instance, eff_table, scen: Scenarios, n_obj=2) -> np.ndarray  # objectives
simulate_detail(plan, inst, eff_table, scen, s_index) -> dict  # finish times, KPIs, gantt records
```

---

## 13. Optimiser (M8): NSGA-II in pymoo

### 13.1 Problem class
```python
class PlanningProblem(ElementwiseProblem):   # or a vectorised Problem
    n_var = 2*N + L, xl = 0, xu = 1, n_obj = 2 (or 3)
    def _evaluate(self, x, out):
        plan = decode(x, inst)
        out["F"] = evaluate(plan, inst, eff_table, scen_search)
```
Use pymoo's parallelisation (`StarmapParallelization` with multiprocessing) only if it gives a speed-up; numba may already be fast enough.

### 13.2 Default settings (in `config.yaml`)
| Setting | Default |
|---|---|
| Algorithm | NSGA-II |
| Population size | 100 |
| Generations | 200 (about 20,000 evaluations) |
| Sampling | random (FloatRandomSampling) + optionally inject the EDD plans (seeding, as an extra experiment) |
| Crossover | SBX, prob 0.9, eta 15 |
| Mutation | Polynomial, prob 1/n_var, eta 20 |
| Duplicate elimination | on |
| Seeds | 10 runs: seeds 1–10 |

Save `res.history` (or a callback) so the **convergence** can be plotted: hypervolume per generation and the best f1 / best f2 per generation.

### 13.3 Hypervolume
- Normalise the objectives with the ideal and nadir points taken from the **union of all fronts** in that experiment.
- Reference point = [1.1, 1.1] in the normalised space.
- Use `pymoo.indicators.hv.HV`.

### 13.4 (Optional, if time) Custom operators
Use a mixed chromosome with separate operators: uniform crossover + random-reset mutation for part A, order crossover (OX) + swap mutation for part B, and SBX + polynomial mutation for part C. Compare it with the random-key version. Only do this after all the required milestones are done.

---

## 14. Baselines (M9)

All baselines return a `Plan` and are evaluated by the **same simulator on the same test scenarios**.

1. **EDD (Earliest Due Date), no overtime:** sort the orders by due date. Give each order to the **eligible line that is expected to become free earliest** (list scheduling with expected efficiency, eff_table at OT = 0, no noise). Sequence = EDD. OT = 0.
2. **EDD + max overtime:** the same, with OT = ot_max for all lines.
3. **Random plans:** 1,000 random chromosomes. Report their mean, and plot their non-dominated subset.
4. **Single-objective GA:** pymoo `GA` on f1 only (or a weighted sum `f1 + λ·f2`), with the same budget. This shows the value of multi-objective search.

---

## 15. Experiments (M10). These give the report its results.

| ID | Experiment | What to produce |
|---|---|---|
| E1 | ML model comparison | `ml_comparison.csv` (MAE, RMSE, R² for each model), predicted vs actual plot, feature importance |
| E2 | Parameter tuning (lecture week 5) | grid: pop {50, 100, 150} × crossover prob {0.8, 0.9} × mutation eta {10, 20}, 5 seeds each, same evaluation budget. Table of the mean ± std hypervolume. Choose the best setting |
| E3 | Main NSGA-II run | 10 seeds with the best settings. Pareto front (all seeds), convergence plot (mean ± std hypervolume), final hypervolume table |
| E4 | Baseline comparison on 500 **test** scenarios | a table (mean / std of f1 and f2, on-time %, overtime hours) for EDD, EDD+OT, random, single-objective GA, and 3 chosen NSGA-II plans (min-tardiness end, knee point, min-cost end). The Pareto plot with the baselines as markers |
| E5 | **Deterministic vs stochastic optimisation (key for the A grade)** | run NSGA-II on the mean scenario only (S = 1, no noise), then evaluate its front on the 500 test scenarios. Compare with the stochastic front. Show that the stochastic plans are more robust: box plots of tardiness, and the gap between "promised" and "real" performance |
| E6 | Sensitivity to S_search | S_search ∈ {5, 15, 30, 60}: test performance vs run time. Justifies the choice of 30 |
| E7 (optional) | Scalability | 20 / 40 / 80 orders: run time and HV |
| E8 (optional) | Seeding with EDD | the initial population with EDD plans vs random: convergence speed |

**Choosing plans from the front:** the knee point = the point with the maximum distance to the line between the two extreme points (in the normalised space). Also show the two extremes.

---

## 16. Figures and tables for the report (save in `results/`)

Figures (PNG, 300 dpi, clear labels, also used in the app):
1. `fig_data_target_dist.png`: distribution of actual productivity
2. `fig_data_smv_vs_eff.png`, `fig_data_ot_vs_eff.png`
3. `fig_ml_pred_vs_actual.png`, `fig_ml_feature_importance.png`, `fig_ml_residuals.png`
4. `fig_tuning_hv.png`: E2 results
5. `fig_convergence_hv.png`: E3 mean ± std over generations
6. `fig_pareto_main.png`: Pareto front + baselines + chosen plans
7. `fig_gantt_knee.png`: Gantt chart of the knee plan (lines on the y-axis, days on the x-axis, colour = order, due-date markers, red border for late orders)
8. `fig_robustness_boxplot.png`: E4/E5 tardiness over the 500 test scenarios
9. `fig_det_vs_stoch.png`: E5 comparison
10. `fig_s_sensitivity.png`: E6

Tables (CSV + a markdown copy): `ml_comparison`, `tuning`, `hv_by_seed`, `baseline_comparison`, `det_vs_stoch`.

Note: in the report, tables of mostly numbers **don't count** toward the 4,000 words, but tables with lots of text do. Keep the tables numeric.

---

## 17. Configuration file (`config.yaml`)

```yaml
seed_master: 42
data:
  raw_path: data/raw/garments_worker_productivity.csv
  target_clip: [0.0, 1.2]
instance:
  n_orders: 40
  n_lines: 12
  n_styles: 15
  horizon_days: 12
  load_factor: 1.05
  expected_eff_for_calibration: 0.70
  complexity_probs: [0.4, 0.4, 0.2]
  skill_levels: [1,1,1,1,2,2,2,2,3,3,3,3]
  due_day_range: [4, 14]
  priority_probs: [0.5, 0.3, 0.2]   # priority 1, 2, 3
  fabric_late_prob: 0.3
  fabric_ready_range: [1, 5]
  seed: 7
costs:
  ot_cost_per_worker_hour: 1.5
  changeover_cost: 30
simulation:
  shift_minutes: 480
  ot_max_hours: 2.0
  ot_step: 0.5
  learning_curve: [0.60, 0.80, 0.90]
  eff_clip: [0.2, 1.2]
  dmax_factor: 3
uncertainty:
  abs_max: 0.10
  day_shock_std: 0.0      # optional factory-wide shock
  S_search: 30
  S_test: 500
  seed_search: 101
  seed_test: 202
ml:
  models: [linear, random_forest, xgboost]
  cv_folds: 5
  group_by_date: true
  search_iters: 30
  seed: 11
ga:
  pop_size: 100
  n_gen: 200
  crossover_prob: 0.9
  crossover_eta: 15
  mutation_eta: 20
  n_obj: 2
  seeds: [1,2,3,4,5,6,7,8,9,10]
experiments:
  run: [E1, E2, E3, E4, E5, E6]
```

Run the pipeline: `python -m src.main --config config.yaml [--quick]`.
`--quick` = small settings (pop 30, gen 30, S_search 10, S_test 100, 2 seeds) for a fast check and for the live demo.

---

## 18. Streamlit demo app (M12): `app.py`

This is for the **demo in the viva**. Keep it simple and reliable. Use precomputed results by default, with a button to run a quick optimisation live.

Pages / tabs:
1. **Problem & data:** the instance (orders and lines tables), dataset summary, ML metrics.
2. **Optimise:** sliders (pop size, generations, S_search, abs_max, load factor). A "Run" button (quick mode, about 30 s), with a progress bar.
3. **Pareto front:** an interactive plotly scatter (f1 vs f2) with the baselines. Click or select a plan.
4. **Plan details:** a Gantt chart of the selected plan, a KPI cards row (on-time %, expected tardiness, cost, overtime hours), the overtime per line.
5. **Robustness:** a histogram or box plot of tardiness over the 500 test scenarios: the selected plan vs EDD.

The app imports the functions from `src/`. It must not duplicate the logic.

---

## 19. Tests (`tests/`)

- `test_encoding.py`
  - decode always gives eligible lines (random x, 1,000 trials)
  - the priority is a valid permutation
  - overtime is inside [0, ot_max] and on the 0.5 steps
- `test_simulator.py`
  - **hand-made tiny case** (2 lines, 3 orders, no noise, full attendance, no learning curve): the finish times equal a hand calculation. Write the hand calculation in the test as a comment (it is good for the viva)
  - more overtime → finish times are not later (no noise)
  - fabric_ready_day is respected (no start before it)
  - same style in a row → no changeover cost
  - the numba version equals the reference version
- `test_pipeline_smoke.py`
  - `main --quick` runs end to end without errors and creates the main figures

Run with `pytest -q`.

---

## 20. Milestones (build in this order; time is short, so the core comes first)

**Must have (core, needed for a good grade):**
1. **M-setup:** folders, `requirements.txt`, `config.yaml`, README skeleton.
2. **M-data:** loader + cleaning + exploration plots (Section 6).
3. **M-ml:** model comparison, final model, out-of-fold residuals (Section 7). Experiment E1.
4. **M-instance:** lines + orders generator with calibration (Section 8).
5. **M-sim:** efficiency table + scenarios + simulator reference version + tests (Sections 10–12, 19).
6. **M-ga:** encoding + NSGA-II + numba simulator + quick run (Sections 9, 13).
7. **M-baselines:** EDD, EDD+OT, random (Section 14).
8. **M-results:** E3, E4 and **E5**, plus the main figures (Pareto, convergence, Gantt, robustness).
9. **M-main:** `python -m src.main` runs everything end to end.

**Should have:**
10. E2 parameter tuning, E6 S-sensitivity.
11. Streamlit app (Section 18).
12. Single-objective GA baseline.

**Nice to have (only if time is left):**
13. 3rd objective (CVaR), custom mixed operators, E7 scalability, E8 seeding.

After each milestone: run the tests, update the README, and print a summary.

---

## 21. Mapping code to the report (so the student can write the report quickly)

| Report section (about words) | Brief task | Content from the code |
|---|---|---|
| 1. Introduction & problem definition (600) | Task 1 | Section 2 of this guide, problem size, the instance description |
| 2. Justification for EC (600) | Task 2 | Why not LP / rules (Section 22), uncertainty → the simulation-optimisation idea, E5 result as proof |
| 3. Solution overview & diagrams (400) | Task 3 | Holistic view + modular diagram (Section 4 table: inputs and outputs) |
| 4. Methodology (1,200) | Task 4 | Data + ML (6, 7), instance (8), chromosome and decoding (9), scenarios (10), simulator (12), objectives and constraints, NSGA-II settings (13) |
| 5. Implementation & results (700) | Task 5 | E1–E6 tables and figures, the Gantt chart, the app screenshot |
| 6. Discussion, limitations, conclusion (300) | – | Synthetic orders, one factory, a simple learning curve, the efficiency proxy, future work |
| GenAI acknowledgement | – | The brief allows full AI use for Part A, but it must be acknowledged with the RGU template |

Keep the report at about 3,800 words (going over by more than 10% drops the grade by one level).

---

## 22. Justification notes (for the report and the viva)

**Why not a normal IT solution or a simple rule?**
- A rule like EDD gives one plan, ignores the overtime/cost trade-off, and ignores how productivity changes. E4 shows it is worse.

**Why not numerical optimisation (LP/MILP)?**
- The efficiency comes from an ML model: it is nonlinear and a black box, with no closed-form formula for the solver.
- The changeover loss depends on the sequence (the learning curve), which is combinatorial and nonlinear.
- The objective is an **expectation over random scenarios** produced by a simulator, so it is not an analytic function.
- There are two conflicting objectives. We want the **whole Pareto front**, not one weighted answer.
- The search space is about 12^40 × 40! × 5^12: huge, discrete and mixed.

**Why simulate the future (the A-grade point)?**
- A plan that looks perfect on average data can fail in a bad week (absenteeism, low efficiency). Optimising over many simulated weeks finds plans that are **robust**. E5 proves this with numbers.

**Why NSGA-II (and not PSO, ACO or EDA)?**
- The decisions are mixed (assignment + sequence + overtime). A GA with random keys handles all of them in one chromosome.
- PSO is designed mainly for continuous problems, and ACO mainly for path/sequence construction.
- NSGA-II is a standard, strong multi-objective EA: fast non-dominated sorting, crowding distance and elitism.

**Why random keys?** Every child is valid, there is no repair needed, and the skill constraint holds by construction.

---

## 23. Likely viva questions (keep the answers ready)

1. How does a chromosome become a schedule? (Show `decode` + `simulate`.)
2. How did you handle the constraints?
3. Why 30 scenarios in the search and 500 in the test? (E6)
4. Why out-of-fold residuals for the noise?
5. Why is `no_of_style_change = 0` in the efficiency table? (To avoid double counting with the learning curve.)
6. How did you choose the GA parameters? (E2)
7. What do crowding distance and non-dominated sorting do?
8. What is hypervolume, and why do you need a reference point?
9. What happens if all lines are overloaded? (load_factor, tardiness)
10. What would change in a real factory? (Real order data, line-specific learning curves, more lines, re-planning every day.)
11. Limitations: one factory dataset, synthetic orders, efficiency used as a proxy for output, constant overtime per line.

---

## 24. Limitations (write them honestly)

- The order book is synthetic (the dataset has no orders). It is calibrated to the real SMV, team sizes and capacity.
- The data comes from one factory over a short period (about 3 months), so the model may not transfer to other factories.
- The learning curve values are assumptions (configurable), not learned from data.
- `actual_productivity` is used as an efficiency proxy in the output formula.
- Overtime is constant per line over the horizon (simpler than per-day decisions).

---

## 25. References

⚠️ **The student has not read these yet. Read them before citing them.**

1. K. Deb, A. Pratap, S. Agarwal and T. Meyarivan, "A fast and elitist multiobjective genetic algorithm: NSGA-II," *IEEE Transactions on Evolutionary Computation*, vol. 6, no. 2, pp. 182–197, 2002. IEEE Xplore: https://ieeexplore.ieee.org/document/996017
2. J. Blank and K. Deb, "pymoo: Multi-Objective Optimization in Python," *IEEE Access*, vol. 8, pp. 89497–89509, 2020. DOI: 10.1109/ACCESS.2020.2990567 (open on IEEE Xplore via the DOI)
3. A. A. Imran, M. N. Amin, M. R. I. Rifat and S. Mehreen, "Deep Neural Network Approach for Predicting the Productivity of Garment Employees," *6th Int. Conf. on Control, Decision and Information Technologies (CoDIT)*, IEEE, 2019, pp. 1402–1407. (IEEE paper: search the title on IEEE Xplore; the exact link has not been checked yet.)
4. A. A. Imran, M. S. Rahim and T. Ahmed, "Mining the productivity data of the garment industry," *International Journal of Business Intelligence and Data Mining*, 2021 (the official dataset paper, not IEEE): https://dl.acm.org/doi/abs/10.1504/ijbidm.2021.118183
5. J. C. Bean, "Genetic Algorithms and Random Keys for Sequencing and Optimization," *ORSA Journal on Computing*, vol. 6, no. 2, pp. 154–160, 1994 (not IEEE). DOI: 10.1287/ijoc.6.2.154
6. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *Proc. KDD*, ACM, 2016 (not IEEE). DOI: 10.1145/2939672.2939785
7. UCI dataset: "Productivity Prediction of Garment Employees," UCI Machine Learning Repository, 2020. DOI: 10.24432/C51S6D

For the literature section, also look on IEEE Xplore for: "genetic algorithm garment sewing line scheduling", "apparel production planning optimization", and "simulation-based optimization under uncertainty scheduling".

---

## 26. Rules for the coding agent

- Use only the public UCI data and the synthetic data. Never ask for or use company data.
- Keep every random number behind a seed from `config.yaml`.
- Keep the functions small, with docstrings, and with comments that explain **why**, not only what.
- Don't call the ML model inside the GA loop. Use the efficiency table.
- Check that the numba and reference simulators agree before running long experiments.
- Save every run (Pareto X/F, history, config copy) in `results/runs/<experiment>/<seed>/`.
- When a check in Section 6 shows something unexpected (for example the over_time unit), stop and tell the student.
- Finish with a README that explains how to install, how to run the quick and full modes, how to run the app, and what each module does.
