# M5: Monte Carlo, make many random future weeks
from dataclasses import dataclass
import numpy as np


# noise = error in efficiency, present = part of the workers who came
@dataclass
class Scenarios:
    noise: np.ndarray
    present: np.ndarray


# S = number of weeks, L = lines, D_max = days
def make_scenarios(S, L, D_max, residuals, cfg, seed):
    # same seed = same random weeks, so all plans get a fair test
    rng = np.random.default_rng(seed)
    u = cfg["uncertainty"]

    # take random errors from the real errors of the ML model
    noise = rng.choice(residuals, size=(S, L, D_max), replace=True)
    # bad day for the whole factory (only used in the hard weeks test)
    if u["day_shock_std"] > 0:
        noise += rng.normal(0, u["day_shock_std"], size=(S, 1, D_max))

    # each line has 0 to 10% absent workers every day
    absent = rng.uniform(0, u["abs_max"], size=(S, L, D_max))
    present = 1 - absent
    return Scenarios(noise.astype(np.float32), present.astype(np.float32))


# one average week without random errors, to compare with Monte Carlo
def mean_scenario(L, D_max, cfg):
    abs_max = cfg["uncertainty"]["abs_max"]
    noise = np.zeros((1, L, D_max), dtype=np.float32)
    present = np.full((1, L, D_max), 1 - abs_max / 2, dtype=np.float32)
    return Scenarios(noise, present)
