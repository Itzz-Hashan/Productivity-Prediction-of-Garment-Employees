# M11: Gantt chart
import matplotlib.pyplot as plt


# draw the plan: one row for each line
def gantt_chart(records, due, n_lines, title, path):
    fig, ax = plt.subplots(figsize=(12, 5))
    cmap = plt.get_cmap("tab20")
    for l, j, s, e in records:
        late = e > due[j]
        # bar from the start day to the finish day, red border = late
        ax.barh(l, e - s, left=s, color=cmap(j % 20),
                edgecolor="red" if late else "black", linewidth=2 if late else 0.5)
        # dotted line = due day
        ax.plot([due[j], due[j]], [l - 0.4, l + 0.4], color="black", lw=1, ls=":")
        # order number on the bar
        ax.text((s + e) / 2, l, str(j), ha="center", va="center", fontsize=9)
    ax.set_yticks(range(n_lines)); ax.set_yticklabels([f"Line {l}" for l in range(n_lines)])
    ax.set_xlabel("day"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.show()
