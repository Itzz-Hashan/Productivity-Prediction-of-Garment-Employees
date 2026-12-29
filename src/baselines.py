# M9: EDD, a simple rule to compare with the GA
import numpy as np
from src.encoding import Plan


# EDD = earliest due date first
def edd_plan(orders, lines, eff_table, eligible, ot_hours=0.0, ot_step=0.5, shift=480):
    N, L = len(orders), len(lines)
    due = orders["due_day"].values
    qty = orders["quantity"].values
    smv = orders["smv"].values
    workers = lines["workers"].values
    k = int(round(ot_hours / ot_step))
    day_minutes = shift + 60 * ot_hours

    # sort the orders by due day
    seq = np.argsort(due, kind="stable")
    # the day when each line becomes free
    free_day = np.zeros(L)
    assign = np.empty(N, dtype=int)
    # give each order to the line that can finish it first
    for j in seq:
        el = eligible[j]
        # days this order needs on each suitable line
        days = qty[j] * smv[j] / (eff_table[el, j, k] * workers[el] * day_minutes)
        best = el[np.argmin(free_day[el] + days)]
        assign[j] = best
        free_day[best] += days[list(el).index(best)]

    # position of each order in the EDD sequence
    priority = np.argsort(seq)
    return Plan(assign, priority, np.full(L, float(ot_hours)))
