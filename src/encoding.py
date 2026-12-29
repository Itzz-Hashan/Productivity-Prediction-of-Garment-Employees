# M7: change a chromosome (92 numbers) into a plan
from dataclasses import dataclass
import numpy as np


# a plan has 3 parts
@dataclass
class Plan:
    # line of each order
    assign: np.ndarray
    # position of each order, 0 = first
    priority: np.ndarray
    # overtime hours of each line
    ot_hours: np.ndarray


# for each order, find the lines that have enough skill
def eligible_lines(orders, lines):
    skill = lines["skill_level"].values
    return [np.where(skill >= c)[0] for c in orders["complexity"].values]


# chromosome -> plan
def decode(x, eligible, ot_max, ot_step):
    N = len(eligible)
    # 40 genes for the line, 40 for the sequence, 12 for the overtime
    a, keys, o = x[:N], x[N:2 * N], x[2 * N:]

    # part A: the gene picks one line from the suitable lines only
    assign = np.empty(N, dtype=int)
    # example: gene 0.30 and 8 suitable lines, 0.30 x 8 = 2.4, so take position 2
    for j in range(N):
        el = eligible[j]
        assign[j] = el[min(int(a[j] * len(el)), len(el) - 1)]

    # part B (random keys): sort the numbers, the smallest key goes first
    priority = np.argsort(np.argsort(keys))

    # part C: change 0-1 into 0-2 hours, in steps of 0.5
    ot_hours = np.round(o * ot_max / ot_step) * ot_step
    return Plan(assign, priority, ot_hours)


# plan -> chromosome, we need this to put the EDD plans into the GA
def encode(plan, eligible, ot_max):
    N = len(eligible)
    # + 0.5 gives the middle of the range, so decode gives the same line again
    a = np.array([(list(eligible[j]).index(plan.assign[j]) + 0.5) / len(eligible[j])
                  for j in range(N)])
    keys = (plan.priority + 0.5) / N
    o = plan.ot_hours / ot_max
    return np.concatenate([a, keys, o])
