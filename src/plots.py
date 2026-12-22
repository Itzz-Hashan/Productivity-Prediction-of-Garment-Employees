"""
M11: Visualisation

What it does:
    Make all the figures for the report and the app: Pareto front, convergence,
    Gantt chart, box plots.

Input:  results from M10
Output: PNG files in results/figures/

Status: empty for now. We write the code in Milestone 8.
"""
import matplotlib.pyplot as plt

def gantt_chart(records, due, n_lines, title, path):
    """Lines on y-axis, days on x-axis. Red border = late order."""
    fig, ax = plt.subplots(figsize=(12, 5))
    cmap = plt.get_cmap("tab20")
    for l, j, s, e in records:
        late = e > due[j]
        ax.barh(l, e - s, left=s, color=cmap(j % 20),
                edgecolor="red" if late else "black", linewidth=2 if late else 0.5)
        ax.plot([due[j], due[j]], [l - 0.4, l + 0.4], color="black", lw=1, ls=":")
        ax.text((s + e) / 2, l, str(j), ha="center", va="center", fontsize=9)
    ax.set_yticks(range(n_lines)); ax.set_yticklabels([f"Line {l}" for l in range(n_lines)])
    ax.set_xlabel("day"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()