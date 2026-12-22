"""Smoke test: the quick pipeline runs from start to end and makes the main files."""
from pathlib import Path

from src.main import main


def test_quick_pipeline():
    e4 = main(quick=True)
    out = Path("results/runs/quick")
    for name in ["e3_seeds_hv.csv", "e4_test.csv", "e5_normal.csv", "knee_plan.csv",
                 "fig_pareto_main.png", "fig_gantt_knee.png"]:
        assert (out / name).exists(), f"{name} is missing"
    assert len(e4) == 7        # 4 baselines + 3 NSGA-II plans