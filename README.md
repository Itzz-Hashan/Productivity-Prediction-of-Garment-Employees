# Robust Garment Production Planning with ML + NSGA-II

CM4607 Computational Intelligence, Part A coursework.

A garment factory must decide **which sewing line makes each order**, **in which sequence**,
and **how much overtime** each line works. Productivity is uncertain, so we:

1. train a **machine learning model** on real factory data to predict line efficiency,
2. use **Monte Carlo simulation** to create many possible future weeks,
3. use **NSGA-II** (a multi-objective genetic algorithm) to find plans that are good in
   3 goals: **low lateness**, **low cost** and a **fair workload** between the lines.

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python -m src.main                            # full run, all experiments (about 1-2 minutes)
streamlit run app.py                          # demo app in the browser (used in the viva)
python -m src.demo                            # demo in the terminal, step by step
python -m src.demo --load 1.2 --absent 0.2    # what if: more work, more absent workers
python -m src.main --quick                    # fast check with small settings
python -m pytest -q                           # tests
```

The full run saves its tables and figures in `results/runs/full`.

## Modules

| # | Module | File | Input | Output |
|---|---|---|---|---|
| M1 | Data loader and cleaner | `src/data_loader.py` | raw UCI CSV | clean sewing data |
| M2 | Productivity model (ML) | `src/ml_model.py` | clean data | model, residuals |
| M3 | Instance generator | `src/instance_generator.py` | clean data + config | 40 orders, 12 lines |
| M4 | Efficiency table | `src/efficiency_table.py` | model + orders + lines | efficiency of each line, order and overtime level |
| M5 | Scenario generator | `src/scenarios.py` | residuals + absence + seed | random future weeks |
| M6 | Simulator | `src/simulator.py` | plan + M3 + M4 + M5 | lateness, cost, workload imbalance |
| M7 | Encoding / decoding | `src/encoding.py` | chromosome (92 numbers) | plan |
| M8 | Optimiser (NSGA-II) | `src/optimiser.py` | scores from M6 + GA settings | Pareto front |
| M9 | Baselines | `src/baselines.py` | M3 + M4 | EDD plans |
| M10 | Experiments and metrics | `src/experiments.py`, `src/metrics.py` | plans + 500 test weeks | result tables |
| M11 | Plots | `src/plots.py` | results | figures |
| M12 | Demo app (Streamlit) | `app.py` | everything | live demo in the browser |
| -- | Pipeline runner | `src/main.py` | `config.yaml` | runs everything |

## Notebooks

| Notebook | Content |
|---|---|
| 01 to 05 | data, ML model, Monte Carlo and simulator |
| 06, 07 | first GA run, comparison with simple methods |
| 08 | **final results** |
| 09, 10 | GA settings test, number of scenarios |
| 11 | 2 objectives vs 3 objectives |

## Other folders

- `config.yaml`: all settings and random seeds
- `models/`: saved ML model, residuals and efficiency table
- `results/tables/`, `reports/figures/`: tables and figures from the notebooks

## Data

UCI Machine Learning Repository, "Productivity Prediction of Garment Employees" (id 597),
CC BY 4.0, DOI 10.24432/C51S6D. The order book is synthetic (made by `src/instance_generator.py`).