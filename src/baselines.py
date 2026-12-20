"""
M9: Baselines (simple methods to compare with)

What it does:
    Simple planning rules a factory might use: EDD (earliest due date) without
    overtime, EDD with max overtime, random plans, and a single-objective GA.

Input:  instance (M3) + eff_table (M4)
Output: Plans in the same format as the GA, so the same simulator can judge them

Status: empty for now. We write the code in Milestone 7.
"""
import numpy as np
from src.encoding import Plan


def edd_plan(orders, lines, eff_table, eligible, ot_hours=0.0, ot_step=0.5, shift=480):
    """EDD baseline (guide 14): earliest due date first, each order to the
    eligible line that is expected to finish it earliest."""
    N, L = len(orders), len(lines)
    due = orders["due_day"].values
    qty = orders["quantity"].values
    smv = orders["smv"].values
    workers = lines["workers"].values
    k = int(round(ot_hours / ot_step))                  # OT level index
    day_minutes = shift + 60 * ot_hours

    seq = np.argsort(due, kind="stable")                # EDD order
    free_day = np.zeros(L)                              # when each line is expected free
    assign = np.empty(N, dtype=int)
    for j in seq:
        el = eligible[j]
        # expected days this order needs on each eligible line (no noise)
        days = qty[j] * smv[j] / (eff_table[el, j, k] * workers[el] * day_minutes)
        best = el[np.argmin(free_day[el] + days)]       # line that finishes it earliest
        assign[j] = best
        free_day[best] += days[list(el).index(best)]

    priority = np.argsort(seq)                          # rank: EDD position
    return Plan(assign, priority, np.full(L, float(ot_hours)))