"""
M10: Metrics

What it does:
    Helper measures for the results: hypervolume, knee point of the Pareto front,
    CVaR (average of the worst 10% of scenarios).

Input:  objective values (F) and scenario results
Output: numbers used in the result tables

Status: empty for now. We write the code in Milestone 8.
"""
import numpy as np

def knee_point(F):
    """Index of the plan with the largest distance to the line between the two end points (scaled 0-1)."""
    Fn = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
    a, b = Fn[Fn[:, 0].argmin()], Fn[Fn[:, 0].argmax()]
    ab, ap = b - a, Fn - a
    d = np.abs(ab[0] * ap[:, 1] - ab[1] * ap[:, 0]) / np.linalg.norm(ab)
    return int(d.argmax())





def balanced_plan(F):
    """Index of the plan closest to the ideal point (0 in every objective, after scaling to 0-1).
    Works with any number of objectives."""
    Fn = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
    return int(np.sqrt((Fn ** 2).sum(axis=1)).argmin())