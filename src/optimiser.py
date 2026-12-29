# M8: NSGA-II, the genetic algorithm (pymoo library)
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.callback import Callback
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from src.encoding import decode
from src.simulator import evaluate_fast


# tell pymoo what our problem is
class PlanningProblem(ElementwiseProblem):
    def __init__(self, inst, eff_table, scen, eligible, ot_max, ot_step, n_obj=2):
        N, L = len(eligible), len(inst["workers"])
        # 40 + 40 + 12 = 92 variables, all between 0 and 1
        super().__init__(n_var=2 * N + L, n_obj=n_obj, xl=0.0, xu=1.0)
        self.inst, self.eff_table, self.scen = inst, eff_table, scen
        self.eligible, self.ot_max, self.ot_step = eligible, ot_max, ot_step

    # pymoo calls this for every new plan
    def _evaluate(self, x, out, *args, **kwargs):
        # change the 92 numbers into a plan, then test it on the random weeks
        plan = decode(x, self.eligible, self.ot_max, self.ot_step)
        out["F"] = evaluate_fast(plan, self.inst, self.eff_table, self.scen, self.n_obj)


# save the best plans of every generation, for the convergence graph
class History(Callback):
    def __init__(self):
        super().__init__()
        self.fronts = []

    def notify(self, algorithm):
        self.fronts.append(algorithm.opt.get("F").copy())


# run NSGA-II one time, X0 = start plans
def run_nsga2(problem, cfg, seed, X0=None):
    g = cfg["ga"]
    sampling = FloatRandomSampling() if X0 is None else X0
    # the settings come from config.yaml
    algorithm = NSGA2(
        pop_size=g["pop_size"],
        sampling=sampling,
        # crossover: mix 2 parent plans
        crossover=SBX(prob=g["crossover_prob"], eta=g["crossover_eta"]),
        # mutation: small random change in 90% of the new plans, 1/92 chance for each gene
        mutation=PM(eta=g["mutation_eta"]),
        eliminate_duplicates=True,
    )
    hist = History()
    # stop after 200 generations
    res = minimize(problem, algorithm, ("n_gen", g["n_gen"]),
                   seed=seed, callback=hist, verbose=False)
    return res, hist


# same problem but with only lateness (f1), to compare with NSGA-II
class SingleObjectiveProblem(PlanningProblem):
    def __init__(self, *args):
        super().__init__(*args)
        self.n_obj = 1

    def _evaluate(self, x, out, *args, **kwargs):
        plan = decode(x, self.eligible, self.ot_max, self.ot_step)
        out["F"] = evaluate_fast(plan, self.inst, self.eff_table, self.scen)[0]


# normal GA with one goal and the same settings
def run_ga_single(problem, cfg, seed, X0=None):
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
