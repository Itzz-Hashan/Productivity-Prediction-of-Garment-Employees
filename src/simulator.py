"""
M6: Schedule simulator (the most important module)

What it does:
    Run a plan day by day on each scenario: daily capacity, efficiency, learning curve
    after a style change, fabric ready days. Then measure lateness and cost.

Input:  a Plan (M7) + instance (M3) + eff_table (M4) + scenarios (M5)
Output: finish times, weighted tardiness, cost and KPIs per scenario; the objectives f1, f2

Status: empty for now. We write the code in Milestones 5 and 6.
"""
