"""Plot trade-offs from participant-balanced study summaries."""
import matplotlib.pyplot as plt
import pandas as pd


def plot_study(folder):
    frontier = pd.read_csv(folder / "pareto.csv")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    points = frontier[frontier.pareto.eq(True)].sort_values("retained_pct")
    ax.plot(points.retained_pct, points.jump_coverage_pct, color="0.65", linewidth=1, zorder=1)
    for i, row in enumerate(frontier.itertuples()):
        ax.scatter(row.retained_pct, row.jump_coverage_pct, marker=("o" if row.pareto else "x"),
                   label=row.method.removeprefix("mask_"), color=plt.get_cmap("tab10")(i))
    ax.set(xlabel="Originally finite observations retained (%)",
           ylabel="Suspected raw jump episodes covered (%)", title="Fixed-threshold trade-off")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(folder / "pareto.png", dpi=160)
    plt.close(fig)
