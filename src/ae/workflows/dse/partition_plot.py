"""Plot all-batch throughput and cost efficiency for the partition designs."""

import csv
from math import isfinite
from pathlib import Path

from .calc import NORMALIZED_METRICS
from .config import DseAxis


def draw_partition_axis(ax, summary_path: Path, *, axis: DseAxis):
    """Color partition points by layout and return handles for the thermal legend."""
    from matplotlib.lines import Line2D

    with summary_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["design_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != {design.id for design in axis.designs}:
        raise ValueError("Partition plot requires one summary row for every design")

    partitions = dict.fromkeys(design.value for design in axis.designs)
    colors = dict(zip(partitions, axis.palette, strict=True))
    thermal_styles = {
        "pass": ("o", "Thermally valid"),
        "fail": ("o", "Thermally invalid"),
        "unknown": ("x", "Thermal status unknown"),
    }
    statuses = set()
    for design in axis.designs:
        row = by_id[design.id]
        throughput = float(row[NORMALIZED_METRICS[0]])
        cost_efficiency = float(row[NORMALIZED_METRICS[2]])
        status = row["thermal_status"]
        if (status not in thermal_styles
                or any(not isfinite(value) or value <= 0 for value in (throughput, cost_efficiency))):
            raise ValueError(f"Invalid partition plot data for {design.id}")
        statuses.add(status)
        color = colors[design.value]
        marker, _ = thermal_styles[status]
        if status == "unknown":
            ax.scatter(throughput, cost_efficiency, marker=marker, color=color, s=34)
        else:
            ax.scatter(
                throughput, cost_efficiency, marker=marker, s=34, alpha=0.85,
                facecolors=color if status == "pass" else "none",
                edgecolors="black" if status == "pass" else color, linewidths=0.7,
            )

    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=color,
               markeredgecolor="black", label=f"Partition {partition}")
        for partition, color in colors.items()
    ]
    handles.extend(
        Line2D([], [], marker=marker, linestyle="none",
               markerfacecolor="black" if status == "pass" else "none",
               markeredgecolor="black", label=label)
        for status, (marker, label) in thermal_styles.items()
        if status in statuses
    )
    ax.set_title("(f) Partition")
    ax.set_xlabel("Norm. Throughput")
    ax.set_ylabel("Norm. Cost Efficiency")
    ax.set_axisbelow(True)
    ax.grid(linestyle="--", alpha=0.4)
    return handles


def plot_partition_axis(summary_path: Path, output_dir: Path, *, axis: DseAxis) -> tuple[Path, Path]:
    """Save the standalone Partition A/B scatter plot."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    handles = draw_partition_axis(fig.subplots(), summary_path, axis=axis)
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(handles), 4))

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / "partition.pdf"
    png = output_dir / "partition.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=180)
    return pdf, png
