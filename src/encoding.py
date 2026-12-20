"""
M7: Chromosome encoding / decoding

What it does:
    Turn a chromosome (a list of numbers between 0 and 1) into a real plan:
    which line makes each order, in which order, and how much overtime each line works.

Input:  chromosome x (length 2*N + L = 92)
Output: a Plan object (assign, priority, ot_hours)

Status: empty for now. We write the code in Milestone 6.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Plan:
    assign: np.ndarray    # (N,) line index of each order
    priority: np.ndarray  # (N,) rank of each order (0 = first)
    ot_hours: np.ndarray  # (L,) overtime hours per worker per day


def eligible_lines(orders, lines):
    """For each order, the lines with enough skill (skill >= complexity)."""
    skill = lines["skill_level"].values
    return [np.where(skill >= c)[0] for c in orders["complexity"].values]


def decode(x, eligible, ot_max, ot_step):
    """Turn 92 numbers in [0, 1] into a Plan (guide 9.1)."""
    N = len(eligible)
    a, keys, o = x[:N], x[N:2 * N], x[2 * N:]

    # Part A: line for each order (only eligible lines)
    assign = np.empty(N, dtype=int)
    for j in range(N):
        el = eligible[j]
        assign[j] = el[min(int(a[j] * len(el)), len(el) - 1)]

    # Part B: smaller key = earlier. priority = rank of each order
    priority = np.argsort(np.argsort(keys))

    # Part C: overtime, rounded to 0.5 steps
    ot_hours = np.round(o * ot_max / ot_step) * ot_step
    return Plan(assign, priority, ot_hours)


def encode(plan, eligible, ot_max):
    """Turn a Plan back into numbers (to put baseline plans into the GA)."""
    N = len(eligible)
    a = np.array([(list(eligible[j]).index(plan.assign[j]) + 0.5) / len(eligible[j])
                  for j in range(N)])
    keys = (plan.priority + 0.5) / N
    o = plan.ot_hours / ot_max
    return np.concatenate([a, keys, o])    