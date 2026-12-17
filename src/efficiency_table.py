"""
M4: Efficiency table builder

What it does:
    Ask the ML model ONCE for every (line, order, overtime level) and store the answers
    in a table. The GA then reads this table instead of calling the slow model.

Input:  the trained model (M2) + orders and lines (M3)
Output: models/eff_table.npy with shape [lines, orders, overtime levels]

Status: empty for now. We write the code in Milestone 5.
"""
