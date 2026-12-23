"""
M8: Optimiser (NSGA-II with pymoo)

What it does:
    The multi-objective genetic algorithm. It searches for plans that are good in
    both goals: low expected lateness AND low expected cost.

Input:  the planning problem (M6 + M7) + GA settings from config.yaml
Output: the Pareto set (best plans X), Pareto front (their scores F), and history

Status: empty for now. We write the code in Milestone 6.
"""


import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from src.encoding import decode
from src.simulator import evaluate_fast


class PlanningProblem(ElementwiseProblem):
    """The planning problem for pymoo: 92 numbers in, 2 objectives out."""

    def __init__(self, inst, eff_table, scen, eligible, ot_max, ot_step, n_obj=2):
        N, L = len(eligible), len(inst["workers"])
        super().__init__(n_var=2 * N + L, n_obj=n_obj, xl=0.0, xu=1.0)
        self.inst, self.eff_table, self.scen = inst, eff_table, scen
        self.eligible, self.ot_max, self.ot_step = eligible, ot_max, ot_step

    def _evaluate(self, x, out, *args, **kwargs):
        plan = decode(x, self.eligible, self.ot_max, self.ot_step)
        out["F"] = evaluate_fast(plan, self.inst, self.eff_table, self.scen, self.n_obj)


class History(Callback):
    """Save the front of every generation (for the convergence plot)."""

    def __init__(self):
        super().__init__()
        self.fronts = []

    def notify(self, algorithm):
        self.fronts.append(algorithm.opt.get("F").copy())


def run_nsga2(problem, cfg, seed, X0=None):
    """Run NSGA-II once (guide 13.2). X0: optional starting plans."""
    g = cfg["ga"]
    sampling = FloatRandomSampling() if X0 is None else X0
    algorithm = NSGA2(
        pop_size=g["pop_size"],
        sampling=sampling,
        crossover=SBX(prob=g["crossover_prob"], eta=g["crossover_eta"]),
        mutation=PM(eta=g["mutation_eta"]),        # prob = 1 / n_var by default
        eliminate_duplicates=True,
    )
    hist = History()
    res = minimize(problem, algorithm, ("n_gen", g["n_gen"]),
                   seed=seed, callback=hist, verbose=False)
    return res, hist





class SingleObjectiveProblem(PlanningProblem):
    """Same problem, but only f1 (tardiness) is minimised."""

    def __init__(self, *args):
        super().__init__(*args)
        self.n_obj = 1

    def _evaluate(self, x, out, *args, **kwargs):
        plan = decode(x, self.eligible, self.ot_max, self.ot_step)
        out["F"] = evaluate_fast(plan, self.inst, self.eff_table, self.scen)[0]


def run_ga_single(problem, cfg, seed, X0=None):
    """Single-objective GA with the same settings and budget as NSGA-II."""
    from pymoo.algorithms.soo.nonconvex.ga import GA
    g = cfg["ga"]
    algorithm = GA(
        pop_size=g["pop_size"],
        sampling=FloatRandomSampling() if X0 is None else X0,
        crossover=SBX(prob=g["crossover_prob"], eta=g["crossover_eta"]),
        mutation=PM(eta=g["mutation_eta"]),
        eliminate_duplicates=True,
    )
    return minimize(problem, algorithm, ("n_gen", g["n_gen"]), seed=seed, verbose=False)