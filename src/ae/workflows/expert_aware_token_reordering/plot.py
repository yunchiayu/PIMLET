"""Render Figure 15's pointwise latency and energy ratios."""

from itertools import product
from pathlib import Path

from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator


ENERGY_COLOR = "#1600ff"


def plot_figure15(rows: list[dict], output_dir: Path) -> tuple[Path, Path]:
    """Draw one panel per workload with shared latency and energy scales."""
    workloads = tuple(dict.fromkeys(row["workload"] for row in rows))
    batches = tuple(dict.fromkeys(row["batch_size"] for row in rows))
    widths = tuple(dict.fromkeys(row["verification_length"] for row in rows))
    indexed = {(row["workload"], row["batch_size"], row["verification_length"]): row for row in rows}
    if len(indexed) != len(rows) or indexed.keys() != set(product(workloads, batches, widths)):
        raise ValueError("Figure 15 requires one result for every workload, batch size, and verification length")

    figure = Figure(figsize=(10.5, 4.25))
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(workloads), sharey=True, squeeze=False)[0]
    greys = colormaps["Greys"]
    colors = [greys(0.30 + index * 0.52 / max(1, len(widths) - 1)) for index in range(len(widths))]
    bar_width = 0.76 / len(widths)
    latency_limit = max(2.2, 1.12 * max(row["latency_speedup"] for row in rows))
    energy_limit = max(4.2, 1.12 * max(row["energy_efficiency_gain"] for row in rows))

    for index, (workload, axis) in enumerate(zip(workloads, axes, strict=True)):
        energy_axis = axis.twinx()
        for center, batch in enumerate(batches):
            points = [indexed[workload, batch, width] for width in widths]
            xs = [center + (i - (len(widths) - 1) / 2) * bar_width for i in range(len(widths))]
            axis.bar(xs, [row["latency_speedup"] for row in points], width=bar_width * 0.92,
                     color=colors, edgecolor="black", linewidth=0.6, zorder=2)
            energy_axis.plot(xs, [row["energy_efficiency_gain"] for row in points], color=ENERGY_COLOR,
                             marker="^", markersize=4.5, linewidth=1.5, zorder=3)
        axis.set_ylim(0, latency_limit)
        energy_axis.set_ylim(0, energy_limit)
        axis.yaxis.set_major_locator(MultipleLocator(0.5))
        energy_axis.yaxis.set_major_locator(MultipleLocator(1))
        axis.set_xticks(range(len(batches)), [f"BS={batch}" for batch in batches])
        axis.set_xlabel(f"({chr(ord('a') + index)}) {workload}", fontsize=13)
        axis.tick_params(axis="both", labelsize=12)
        energy_axis.tick_params(axis="y", labelsize=12, labelright=index == len(workloads) - 1)
        axis.axhline(1.0, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
        axis.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)
        if index == 0:
            axis.set_ylabel("E2E Latency Speedup", fontsize=13)
        if index == len(workloads) - 1:
            energy_axis.set_ylabel("E2E Energy-Efficiency Gain", fontsize=13)

    legend = [
        Line2D([], [], linestyle="none", color="none", label=f"Verification length {list(widths)}"),
        *(Patch(facecolor=color, edgecolor="black", linewidth=0.6, label="") for color in colors),
        Line2D([], [], color=ENERGY_COLOR, marker="^", markersize=4.5, linewidth=1.5,
               label="Energy-efficiency gain"),
    ]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=len(legend),
                  frameon=True, handlelength=0.52, handleheight=0.9,
                  columnspacing=0.4, handletextpad=0.3, fontsize=12)
    figure.subplots_adjust(left=0.12, right=0.91, bottom=0.19, top=0.83, wspace=0.09)
    pdf, png = output_dir / "fig15.pdf", output_dir / "fig15.png"
    figure.savefig(pdf)
    figure.savefig(png, dpi=300)
    figure.clear()
    return pdf, png
