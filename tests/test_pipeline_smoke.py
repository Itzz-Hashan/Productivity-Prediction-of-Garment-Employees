# run the whole pipeline with small settings and check the output files
from pathlib import Path

from src.main import main


def test_quick_pipeline():
    e4 = main(quick=True)
    out = Path("results/runs/quick")
    for name in ["e3_seeds_hv.csv", "e4_test.csv", "e5_normal.csv", "balanced_plan.csv",
                 "fig_pareto_main.png", "fig_gantt_balanced.png"]:
        assert (out / name).exists(), f"{name} is missing"
    # 4 simple methods + 4 NSGA-II plans
    assert len(e4) == 8
