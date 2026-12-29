# M6: simulator, runs a plan day by day and gives lateness, cost and imbalance
import numpy as np


# put the orders, lines and settings in one dictionary
def make_instance(lines, orders, cfg):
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


# simple version: one plan in one random week
def simulate_reference(plan, inst, eff_table, noise, present, records=None):
    # L = number of lines, D_max = number of days
    L, D_max = noise.shape
    N = len(inst["qty"])
    finish = np.zeros(N)
    start = np.zeros(N)
    ot_cost, n_changeovers = 0.0, 0
    # work days of each line, we need this for f3
    work_days = np.zeros(L)

    # the lines do not affect each other, so do them one by one
    for l in range(L):
        # orders of this line, in the sequence of the plan
        queue = [j for j in np.argsort(plan.priority) if plan.assign[j] == l]
        # pieces that are not finished yet
        rem = {j: inst["qty"][j] for j in queue}
        # overtime level, used to read the efficiency table
        k = int(round(plan.ot_hours[l] / inst["ot_step"]))
        day_minutes = inst["shift"] + 60 * plan.ot_hours[l]
        prev_style, style_start = -1, 0
        current = -1

        # go day by day until all the orders are finished
        for d in range(D_max):
            if not queue:
                break
            # capacity today = workers who came x working minutes
            cap_full = inst["workers"][l] * present[l, d] * day_minutes
            cap = cap_full
            worked = False
            # keep working until the minutes of today are finished
            while cap > 1e-9 and queue:
                # take the first order that has its fabric
                ready = [j for j in queue if inst["fabric"][j] <= d]
                # no fabric for any order, so the line waits today
                if not ready:
                    break
                j = ready[0]
                # the line starts a new order
                if j != current:
                    start[j] = d + (cap_full - cap) / cap_full
                    current = j
                    # a new style needs a style change, but the first style is free
                    if inst["style"][j] != prev_style:
                        if prev_style != -1:
                            n_changeovers += 1
                        style_start = d
                        prev_style = inst["style"][j]
                # learning curve: 60%, 80%, 90% on the first 3 days of a new style
                t = d - style_start
                lc = inst["lc"][t] if t < len(inst["lc"]) else 1.0
                # efficiency today = (table value + random error) x learning curve
                lo, hi = inst["eff_clip"]
                eff = np.clip(eff_table[l, j, k] + noise[l, d], lo, hi) * lc

                # minutes needed to finish this order
                need = rem[j] * inst["smv"][j] / eff
                worked = True
                # the order finishes today, so the next order can start on the same day
                if need <= cap:
                    cap -= need
                    finish[j] = d + (cap_full - cap) / cap_full
                    queue.remove(j)
                    if records is not None:
                        records.append((l, j, start[j], finish[j]))
                # not enough time today, so continue tomorrow
                else:
                    rem[j] -= cap * eff / inst["smv"][j]
                    cap = 0
            # pay overtime only on the days that the line works
            if worked:
                ot_cost += inst["workers"][l] * present[l, d] * plan.ot_hours[l] * inst["ot_cost"]
                work_days[l] += (cap_full - cap) / cap_full

        # orders not finished after the last day: estimate the finish day
        for j in queue:
            e = eff_table[l, j, k]
            finish[j] = D_max + rem[j] * inst["smv"][j] / (e * inst["workers"][l] * inst["shift"])
            work_days[l] += finish[j] - D_max
            if records is not None:
                records.append((l, j, start[j], finish[j]))

    # late days, an early order gets 0
    tardiness = np.maximum(0, finish - inst["due"])
    return {
        "finish": finish,
        # f1: important orders count more
        "weighted_tardiness": (inst["weight"] * tardiness).sum(),
        # f2: overtime cost + style change cost
        "total_cost": ot_cost + n_changeovers * inst["co_cost"],
        "n_late": int((tardiness > 0).sum()),
        "n_changeovers": n_changeovers,
        # f3: spread of the work days between the lines, low = fair
        "imbalance": work_days.std(),
    }


# one week with the start and end of each order, for the Gantt chart
def simulate_detail(plan, inst, eff_table, scen, s_index=0):
    records = []
    r = simulate_reference(plan, inst, eff_table, scen.noise[s_index], scen.present[s_index], records)
    r["gantt"] = records
    return r


# average of the 3 goals over all the random weeks
def evaluate(plan, inst, eff_table, scen, n_obj=2):
    wt, cost, imb = [], [], []
    for s in range(scen.noise.shape[0]):
        r = simulate_reference(plan, inst, eff_table, scen.noise[s], scen.present[s])
        wt.append(r["weighted_tardiness"])
        cost.append(r["total_cost"])
        imb.append(r["imbalance"])
    return np.array([np.mean(wt), np.mean(cost), np.mean(imb)])[:n_obj]


from numba import njit


# fast version with the same rules, numba compiles it, the GA uses this one
@njit(cache=True)
def _simulate_fast(assign, order_rank, ot_hours, workers, smv, qty, due, weight,
                   style, fabric, eff_table, noise, present,
                   shift, lc, eff_lo, eff_hi, ot_step, ot_cost_rate, co_cost):
    S, L, D_max = noise.shape
    N = qty.shape[0]
    n_lc = lc.shape[0]
    wt = np.zeros(S)
    cost = np.zeros(S)
    imb = np.zeros(S)
    order_list = np.argsort(order_rank)

    # one loop for each random week
    for s in range(S):
        finish = np.zeros(N)
        ot_cost = 0.0
        n_co = 0
        work_days = np.zeros(L)
        # then the same steps as simulate_reference
        for l in range(L):
            # numba needs simple arrays, so the queue is an array and not a list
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

            # day by day
            for d in range(D_max):
                if n_left == 0:
                    break
                cap_full = workers[l] * present[s, l, d] * day_minutes
                cap = cap_full
                worked = False
                while cap > 1e-9 and n_left > 0:
                    # find the first order that is not done and has its fabric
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
                    # efficiency today, with the learning curve
                    f = lc[t] if t < n_lc else 1.0
                    e = eff_table[l, j, k] + noise[s, l, d]
                    e = min(max(e, eff_lo), eff_hi) * f
                    need = rem[j] * smv[j] / e
                    worked = True
                    # finished today, or continue tomorrow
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
            # orders not finished after the last day
            for i in range(n_q):
                if not done[i]:
                    j = queue[i]
                    finish[j] = D_max + rem[j] * smv[j] / (eff_table[l, j, k] * workers[l] * shift)
                    work_days[l] += finish[j] - D_max
        # the 3 goals of this week
        total = 0.0
        for j in range(N):
            total += weight[j] * max(0.0, finish[j] - due[j])
        wt[s] = total
        cost[s] = ot_cost + n_co * co_cost
        imb[s] = work_days.std()
    return wt, cost, imb


# run the fast version and return the average f1, f2, f3
def evaluate_fast(plan, inst, eff_table, scen, n_obj=2):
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
