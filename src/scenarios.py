"""
M5: Uncertainty / scenario generator (Monte Carlo)

What it does:
    Make many possible 'future weeks'. Each scenario has random efficiency noise
    (taken from the ML residuals) and random absenteeism for every line and day.

Input:  residuals (M2) + absenteeism settings + a seed from config.yaml
Output: a Scenarios object with noise[S, L, D] and present[S, L, D]

Status: empty for now. We write the code in Milestone 5.
"""
