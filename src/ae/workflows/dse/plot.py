"""Plot the batch summaries from one scalar DSE axis."""

import csv
from math import isfinite
from pathlib import Path

from .calc import NORMALIZED_METRICS
from .config import DseAxis


def draw_grouped_axis(left, summary_path: Path, *, axis: DseAxis):
    """Draw grouped DSE data on an existing axes and return the secondary axes and legend handles."""
    by_key = {}
    with summary_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["batch_size"]), row["design_id"])
            values = tuple(float(row[name]) for name in NORMALIZED_METRICS)
            if key in by_key or any(not isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"Invalid or duplicate DSE plot data for {key}")
            by_key[key] = values
    batches = sorted({batch for batch, _ in by_key})
    count = len(axis.designs)
    if not batches or by_key.keys() != {(batch, design.id) for batch in batches for design in axis.designs}:
        raise ValueError("DSE plot requires one summary row for every batch and design")

    right = left.twinx()
    width = 1 / (count + 1)
    offsets = [(index - (count - 1) / 2) * width for index in range(count)]
    for group, batch in enumerate(batches):
        positions = [group + offset for offset in offsets]
        values = [by_key[(batch, design.id)] for design in axis.designs]
        speedup, efficiency, cost = zip(*values, strict=True)
        left.bar(positions, speedup, width=width * 0.78, color=axis.palette, edgecolor="black")
        cost_line, = right.plot(positions, cost, color="red", marker="o", label="Cost Efficiency")
        energy_line, = right.plot(positions, efficiency, color="blue", marker="^", label="Energy Efficiency")

    left.set_xticks(range(len(batches)), [f"BS={batch}" for batch in batches])
    left.set_ylabel("Norm. E2E Speedup")
    right.set_ylabel("Norm. Cost / Energy Efficiency")
    left.set_ylim(0, 1.5)
    left.set_yticks((0, 0.5, 1, 1.5))
    right.set_ylim(0, 2)
    right.set_yticks((0, 0.5, 1, 1.5, 2))
    left.set_axisbelow(True)
    left.grid(axis="y", linestyle="--", alpha=0.35)
    left.axhline(1, color="0.45", linestyle="--", linewidth=0.8)
    return right, (cost_line, energy_line)


def plot_grouped_axis(
    summary_path: Path, output_dir: Path, *, axis: DseAxis,
) -> tuple[Path, Path]:
    """Save the standalone plot for one scalar DSE axis."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    fig = Figure(figsize=(8, 4.2), layout="constrained")
    FigureCanvasAgg(fig)
    left = fig.subplots()
    _, line_handles = draw_grouped_axis(left, summary_path, axis=axis)
    count = len(axis.designs)
    design_values = ", ".join(str(design.value) for design in axis.designs)
    swatches = [Patch(facecolor=color, edgecolor="black") for color in axis.palette]
    fig.legend(
        handles=[Patch(visible=False), *swatches],
        labels=[f"{axis.label}: [{design_values}]", *([""] * count)],
        ncols=count + 1, loc="outside upper center",
        handlelength=0.7, handleheight=1.3, handletextpad=0, columnspacing=0.55,
    )
    left.legend(
        handles=line_handles, ncols=2,
        loc="lower center", bbox_to_anchor=(0.5, 1.03),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = axis.id.replace("-", "_")
    pdf, png = (output_dir / f"{stem}.{suffix}" for suffix in ("pdf", "png"))
    fig.savefig(pdf)
    fig.savefig(png, dpi=180)
    return pdf, png
