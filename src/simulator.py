"""
M6: Schedule simulator (the most important module)

What it does:
    Run a plan day by day on each scenario: daily capacity, efficiency, learning curve
    after a style change, fabric ready days. Then measure lateness and cost.

Input:  a Plan (M7) + instance (M3) + eff_table (M4) + scenarios (M5)
Output: finish times, weighted tardiness, cost and KPIs per scenario; the objectives f1, f2

Status: empty for now. We write the code in Milestones 5 and 6.
"""
import numpy as np


def make_instance(lines, orders, cfg):
    """Put all data the simulator needs into plain numpy arrays."""
    return {
        "workers": lines["workers"].values.astype(float),
        "smv": orders["smv"].values.astype(float),
        "qty": orders["quantity"].values.astype(float),
        "due": orders["due_day"].values.astype(float),
        "weight": orders["priority"].values.astype(float),
        "style": orders["style_id"].values,
        "fabric": orders["fabric_ready_day"].values,
        "shift": cfg["simulation"]["shift_minutes"],
        "lc": np.array(cfg["simulation"]["learning_curve"]),
        "eff_clip": cfg["simulation"]["eff_clip"],
        "ot_step": cfg["simulation"]["ot_step"],
        "ot_cost": cfg["costs"]["ot_cost_per_worker_hour"],
        "co_cost": cfg["costs"]["changeover_cost"],
    }



def simulate_reference(plan, inst, eff_table, noise, present, records=None):   # NEW: records
    """Run one plan in ONE scenario. noise, present: [L, D_max].
    If records is a list, (line, order, start, end) is added for each order (for the Gantt chart)."""
    L, D_max = noise.shape
    N = len(inst["qty"])
    finish = np.zeros(N)
    start = np.zeros(N)                                   # NEW: start time of each order
    ot_cost, n_changeovers = 0.0, 0
    work_days = np.zeros(L)                               # days of work on each line

    for l in range(L):
        # orders of this line, in plan priority order
        queue = [j for j in np.argsort(plan.priority) if plan.assign[j] == l]
        rem = {j: inst["qty"][j] for j in queue}       # pieces left
        k = int(round(plan.ot_hours[l] / inst["ot_step"]))   # OT level index
        day_minutes = inst["shift"] + 60 * plan.ot_hours[l]
        prev_style, style_start = -1, 0
        current = -1

        for d in range(D_max):
            if not queue:
                break
            cap_full = inst["workers"][l] * present[l, d] * day_minutes
            cap = cap_full
            worked = False
            while cap > 1e-9 and queue:
                # first ready order (fabric must be ready)
                ready = [j for j in queue if inst["fabric"][j] <= d]
                if not ready:
                    break                                 # line idle today
                j = ready[0]
                if j != current:                          # start a new order
                    start[j] = d + (cap_full - cap) / cap_full   # NEW
                    current = j
                    if inst["style"][j] != prev_style:    # style change
                        if prev_style != -1:
                            n_changeovers += 1
                        style_start = d
                        prev_style = inst["style"][j]
                # learning curve: slower on first days of a new style
                t = d - style_start
                lc = inst["lc"][t] if t < len(inst["lc"]) else 1.0
                lo, hi = inst["eff_clip"]
                eff = np.clip(eff_table[l, j, k] + noise[l, d], lo, hi) * lc

                need = rem[j] * inst["smv"][j] / eff     # worker-minutes needed
                worked = True
                if need <= cap:                          # order finishes today
                    cap -= need
                    finish[j] = d + (cap_full - cap) / cap_full
                    queue.remove(j)
                    if records is not None:                          # NEW
                        records.append((l, j, start[j], finish[j]))  # NEW
                else:                                    # work all day on it
                    rem[j] -= cap * eff / inst["smv"][j]
                    cap = 0
            if worked:                                   # pay OT only on work days
                ot_cost += inst["workers"][l] * present[l, d] * plan.ot_hours[l] * inst["ot_cost"]
                work_days[l] += (cap_full - cap) / cap_full      # part of the day that was used

        for j in queue:                                  # not finished by D_max
            e = eff_table[l, j, k]
            finish[j] = D_max + rem[j] * inst["smv"][j] / (e * inst["workers"][l] * inst["shift"])
            work_days[l] += finish[j] - D_max
            if records is not None:                                  # NEW
                records.append((l, j, start[j], finish[j]))          # NEW

    tardiness = np.maximum(0, finish - inst["due"])
    return {
        "finish": finish,
        "weighted_tardiness": (inst["weight"] * tardiness).sum(),
        "total_cost": ot_cost + n_changeovers * inst["co_cost"],
        "n_late": int((tardiness > 0).sum()),
        "n_changeovers": n_changeovers,
        "imbalance": work_days.std(),
    }


def simulate_detail(plan, inst, eff_table, scen, s_index=0):        # NEW function
    """One scenario with full details: KPIs + Gantt records (line, order, start, end)."""
    records = []
    r = simulate_reference(plan, inst, eff_table, scen.noise[s_index], scen.present[s_index], records)
    r["gantt"] = records
    return r



def evaluate(plan, inst, eff_table, scen, n_obj=2):
    """Objectives over all scenarios: f1 = mean weighted tardiness, f2 = mean cost,
    f3 = mean workload imbalance (only if n_obj=3)."""
    wt, cost, imb = [], [], []
    for s in range(scen.noise.shape[0]):
        r = simulate_reference(plan, inst, eff_table, scen.noise[s], scen.present[s])
        wt.append(r["weighted_tardiness"])
        cost.append(r["total_cost"])
        imb.append(r["imbalance"])
    return np.array([np.mean(wt), np.mean(cost), np.mean(imb)])[:n_obj]
from numba import njit


@njit(cache=True)
def _simulate_fast(assign, order_rank, ot_hours, workers, smv, qty, due, weight,
                   style, fabric, eff_table, noise, present,
                   shift, lc, eff_lo, eff_hi, ot_step, ot_cost_rate, co_cost):
    """Numba version: same rules as simulate_reference, arrays only.
    noise, present: [S, L, D]. Returns wt[S], cost[S]."""
    S, L, D_max = noise.shape
    N = qty.shape[0]
    n_lc = lc.shape[0]
    wt = np.zeros(S)
    cost = np.zeros(S)
    imb = np.zeros(S)
    order_list = np.argsort(order_rank)          # orders sorted by plan priority

    for s in range(S):
        finish = np.zeros(N)
        ot_cost = 0.0
        n_co = 0
        work_days = np.zeros(L)
        for l in range(L):
            # queue of this line's orders, in priority order
            queue = np.empty(N, dtype=np.int64)
            n_q = 0
            for i in range(N):
                j = order_list[i]
                if assign[j] == l:
                    queue[n_q] = j
                    n_q += 1
            done = np.zeros(n_q, dtype=np.bool_)
            rem = np.zeros(N)
            for i in range(n_q):
                rem[queue[i]] = qty[queue[i]]
            n_left = n_q
            k = int(round(ot_hours[l] / ot_step))
            day_minutes = shift + 60.0 * ot_hours[l]
            prev_style = -1
            style_start = 0
            current = -1

            for d in range(D_max):
                if n_left == 0:
                    break
                cap_full = workers[l] * present[s, l, d] * day_minutes
                cap = cap_full
                worked = False
                while cap > 1e-9 and n_left > 0:
                    # first ready order
                    pos = -1
                    for i in range(n_q):
                        if not done[i] and fabric[queue[i]] <= d:
                            pos = i
                            break
                    if pos == -1:
                        break
                    j = queue[pos]
                    if j != current:
                        current = j
                        if style[j] != prev_style:
                            if prev_style != -1:
                                n_co += 1
                            style_start = d
                            prev_style = style[j]
                    t = d - style_start
                    f = lc[t] if t < n_lc else 1.0
                    e = eff_table[l, j, k] + noise[s, l, d]
                    e = min(max(e, eff_lo), eff_hi) * f
                    need = rem[j] * smv[j] / e
                    worked = True
                    if need <= cap:
                        cap -= need
                        finish[j] = d + (cap_full - cap) / cap_full
                        done[pos] = True
                        n_left -= 1
                    else:
                        rem[j] -= cap * e / smv[j]
                        cap = 0.0
                if worked:
                    ot_cost += workers[l] * present[s, l, d] * ot_hours[l] * ot_cost_rate
                    work_days[l] += (cap_full - cap) / cap_full
            for i in range(n_q):
                if not done[i]:
                    j = queue[i]
                    finish[j] = D_max + rem[j] * smv[j] / (eff_table[l, j, k] * workers[l] * shift)
                    work_days[l] += finish[j] - D_max
        total = 0.0
        for j in range(N):
            total += weight[j] * max(0.0, finish[j] - due[j])
        wt[s] = total
        cost[s] = ot_cost + n_co * co_cost
        imb[s] = work_days.std()
    return wt, cost, imb


def evaluate_fast(plan, inst, eff_table, scen, n_obj=2):
    """Fast version of evaluate (same objectives)."""
    wt, cost, imb = _simulate_fast(
        plan.assign.astype(np.int64), plan.priority.astype(np.int64),
        plan.ot_hours.astype(np.float64),
        inst["workers"], inst["smv"], inst["qty"], inst["due"], inst["weight"],
        inst["style"].astype(np.int64), inst["fabric"].astype(np.int64),
        eff_table.astype(np.float64), scen.noise, scen.present,
        float(inst["shift"]), inst["lc"].astype(np.float64),
        float(inst["eff_clip"][0]), float(inst["eff_clip"][1]),
        float(inst["ot_step"]), float(inst["ot_cost"]), float(inst["co_cost"]))
    return np.array([wt.mean(), cost.mean(), imb.mean()])[:n_obj]