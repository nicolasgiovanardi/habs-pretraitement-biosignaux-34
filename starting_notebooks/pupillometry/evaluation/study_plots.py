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

    budgets = pd.read_csv(folder / "bdi_budget_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, (scope, frame) in zip(axes, budgets.groupby("scope", sort=True), strict=True):
        for method, series in frame.groupby("method"):
            ax.plot(series.target, series.participant_mean_coverage_pct, marker="o", label=method)
        ax.set(title=scope.replace("_", " "), xlabel="Observed retention (%)", xticks=[97, 98, 99])
    axes[0].set_ylabel("Suspected jump episodes covered (%)")
    axes[1].legend()
    fig.savefig(folder / "bdi_matched_retention.png", dpi=160)
    plt.close(fig)
