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