"""
M5: Uncertainty / scenario generator (Monte Carlo)

What it does:
    Make many possible 'future weeks'. Each scenario has random efficiency noise
    (taken from the ML residuals) and random absenteeism for every line and day.

Input:  residuals (M2) + absenteeism settings + a seed from config.yaml
Output: a Scenarios object with noise[S, L, D] and present[S, L, D]

Status: empty for now. We write the code in Milestone 5.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Scenarios:
    noise: np.ndarray     # [S, L, D] efficiency error added to the table value
    present: np.ndarray   # [S, L, D] fraction of workers present (0.9 to 1.0)


def make_scenarios(S, L, D_max, residuals, cfg, seed):
    """Make S random future weeks (guide 10)."""
    rng = np.random.default_rng(seed)
    u = cfg["uncertainty"]

    noise = rng.choice(residuals, size=(S, L, D_max), replace=True)
    if u["day_shock_std"] > 0:      # optional factory-wide bad day
        noise += rng.normal(0, u["day_shock_std"], size=(S, 1, D_max))

    absent = rng.uniform(0, u["abs_max"], size=(S, L, D_max))
    present = 1 - absent
    return Scenarios(noise.astype(np.float32), present.astype(np.float32))


def mean_scenario(L, D_max, cfg):
    """One 'average' future with no noise (for experiment E5)."""
    abs_max = cfg["uncertainty"]["abs_max"]
    noise = np.zeros((1, L, D_max), dtype=np.float32)
    present = np.full((1, L, D_max), 1 - abs_max / 2, dtype=np.float32)
    return Scenarios(noise, present)