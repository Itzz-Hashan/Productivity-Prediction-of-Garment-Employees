# M10: choose the balanced plan
import numpy as np


# scale the 3 goals to 0-1, then take the plan nearest to the ideal point (0, 0, 0)
def balanced_plan(F):
    Fn = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0))
    return int(np.sqrt((Fn ** 2).sum(axis=1)).argmin())
