"""Render the two-panel fixed-batch QoS comparison."""

import csv
from pathlib import Path


FIG13_MODELS = {
    "qwen-3-32b": ("Qwen-3-32B", (0, 10, 20, 30, 40)),
    "qwen-3-30b-a3b-instruct-2507": ("Qwen-3-30B-A3B", (0, 2, 4, 6, 8, 10, 12)),
}
FIG13_SYSTEMS = {
    "pimlet": ("PIMLET", "#f28e2b", "D"),
    "attacc": ("AttAcc", "#4e79a7", "s"),
    "papi": ("PAPI", "#b07aa1", "v"),
    "h100_2x": ("H100x4", "#111111", "P"),
    "duplex": ("Duplex", "#59a14f", "^"),
}


def plot_figure13(cases_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """Draw normalized user and system throughput with true capacity endpoints."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    with cases_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fig = Figure(figsize=(13.3, 5.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, (model, (title, y_ticks)) in zip(axes, FIG13_MODELS.items(), strict=True):
        show_peak = False
        for name, (label, color, marker) in FIG13_SYSTEMS.items():
            cases = sorted((row for row in rows if row["model"] == model and row["system"] == name),
                           key=lambda row: int(row["batch_size"]))
            if not cases:
                raise ValueError(f"No Figure 13 samples for {model}/{name}")
            x = [float(row["normalized_user_throughput"]) for row in cases]
            y = [float(row["normalized_system_throughput"]) for row in cases]
            ax.plot(x, y, color=color, marker=marker, markersize=4, linewidth=1.3, label=label)
            batch = cases[-1]["batch_size"]
            if batch != cases[-1]["capacity_max_batch_size"]:
                raise ValueError(f"Missing Figure 13 capacity endpoint for {model}/{name}")
            ax.scatter(x[-1], y[-1], color=color, marker="*", s=65, zorder=5)
            ax.annotate(f"BS={batch}", (x[-1], y[-1]), xytext=(4, 6), textcoords="offset points",
                        fontsize=10, color=color)
            for index, row in enumerate(cases[:-1]):
                if row["sampled_system_throughput_peak"] == "True":
                    show_peak = True
                    ax.scatter(x[index], y[index], marker="X", s=45, facecolors="white",
                               edgecolors=color, zorder=5)
                    ax.annotate(f'Peak BS={row["batch_size"]}', (x[index], y[index]), xytext=(4, 6),
                                textcoords="offset points", fontsize=9, color=color)

        ax.set_title(title, fontsize=15)
        ax.set_xlabel("Normalized User Throughput (1/E2E Request Latency)", fontsize=11)
        ax.set_xlim(left=0)
        ax.set_yticks(y_ticks)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.axvline(1, linestyle=":", color="0.55", linewidth=0.8, zorder=0)
        ax.axhline(1, linestyle=":", color="0.55", linewidth=0.8, zorder=0)
        handles, _ = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], marker="*", linestyle="none", markerfacecolor="none",
                              markeredgecolor="0.55", label="Maximum Batch Size"))
        if show_peak:
            handles.append(Line2D([], [], marker="X", linestyle="none", markerfacecolor="none",
                                  markeredgecolor="0.55", label="Sampled system-throughput peak"))
        ax.legend(handles=handles, loc="upper right", fontsize=10)
    axes[0].set_ylabel("Normalized System Throughput", fontsize=11)

    pdf, png = output_dir / "fig13.pdf", output_dir / "fig13.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    return pdf, png
