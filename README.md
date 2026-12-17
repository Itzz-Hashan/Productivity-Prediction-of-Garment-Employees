# Robust Garment Production Planning with ML + NSGA-II

CM4607 Computational Intelligence, Part A coursework.

A garment factory must decide **which sewing line makes each order**, **in which order**,
and **how much overtime** each line works. Productivity is uncertain (absent workers,
good and bad days), so we:

1. train a **machine learning model** on real factory data to predict line efficiency,
2. use **Monte Carlo simulation** to create many possible future weeks,
3. use **NSGA-II** (a multi-objective genetic algorithm) to find plans that are good in
   both goals: **low lateness** and **low cost**, over all those future weeks.

```
Orders + Lines -> ML predicts efficiency -> Monte Carlo makes many future weeks
-> Simulator scores each plan -> NSGA-II finds the best plans -> compare with baselines -> show results
```

## Project structure

```
config.yaml          all settings and random seeds
requirements.txt     Python libraries
app.py               M12  Streamlit demo app
data/raw/            the UCI dataset (CSV)
data/processed/      clean data, orders.csv, lines.csv
models/              saved ML model, residuals, efficiency table
notebooks/           data exploration notebook
src/                 the code, one file per module (see the table below)
tests/               pytest tests
results/figures/     PNG figures for the report
results/tables/      CSV result tables
results/runs/        saved runs (not uploaded to GitHub)
```

## Modules (one box in the diagram = one file)

| # | Module | File | Input | Output |
|---|---|---|---|---|
| M1 | Data loader & cleaner | `src/data_loader.py` | raw UCI CSV | clean sewing data |
| M2 | Productivity model (ML) | `src/ml_model.py` | clean data | model, metrics, residuals |
| M3 | Instance generator | `src/instance_generator.py` | data stats + config | `orders.csv`, `lines.csv` |
| M4 | Efficiency table | `src/efficiency_table.py` | model + orders + lines | `eff_table[line, order, ot]` |
| M5 | Scenario generator | `src/scenarios.py` | residuals + absenteeism + seed | noise and attendance arrays |
| M6 | Simulator | `src/simulator.py` | plan + instance + table + scenarios | lateness, cost, KPIs |
| M7 | Encoding / decoding | `src/encoding.py` | chromosome | plan |
| M8 | Optimiser (NSGA-II) | `src/optimiser.py` | problem + GA settings | Pareto set and front |
| M9 | Baselines | `src/baselines.py` | instance + table | EDD, EDD+OT, random plans |
| M10 | Experiments & metrics | `src/experiments.py`, `src/metrics.py` | plans + test scenarios | tables |
| M11 | Plots | `src/plots.py` | results | figures |
| M12 | Demo app | `app.py` | everything | interactive demo |
| -- | Pipeline runner | `src/main.py` | `config.yaml` | runs M1 to M11 |

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python -m src.data_loader                         # clean the data (Milestone 2)
python -m src.main --config config.yaml --quick   # fast check (small settings)
python -m src.main --config config.yaml           # full run
streamlit run app.py                              # demo app
pytest -q                                         # tests
```

## Progress

- [x] Milestone 1: setup (folders, config, requirements, README)
- [x] Milestone 2: data loading and cleaning
- [ ] Milestone 3: ML model (E1)
- [ ] Milestone 4: synthetic orders and lines
- [ ] Milestone 5: efficiency table, scenarios, simulator, tests
- [ ] Milestone 6: encoding, NSGA-II, fast simulator
- [ ] Milestone 7: baselines
- [ ] Milestone 8: experiments E3, E4, E5 and main figures
- [ ] Milestone 9: full pipeline with one command

## Data

UCI Machine Learning Repository, "Productivity Prediction of Garment Employees" (id 597),
CC BY 4.0, DOI 10.24432/C51S6D. The order book is synthetic (made by `src/instance_generator.py`).
