"""Render the six panels of the prefill/decode orchestration study."""

import csv
from itertools import product
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import load_orchestration_sweep


WORKLOAD_LABELS = {"SILO": "SL", "LISO": "LS", "LILO": "LL"}
MODEL_LABELS = {"qwen-3-32b": "Qwen-3-32B", "qwen-3-30b-a3b-instruct-2507": "Qwen-3-30B-A3B"}
DECODE = "#aeb7c5"
PREFILL = "#ee9b53"
REFERENCE = "#ffe0b2"
ORANGE_EDGE = "#af6524"
CURVES = (
    ("sd_throughput_gain", "E2E Throughput Gain (SD)", "#303746", "--", "o"),
    ("bw_throughput_gain", "E2E Throughput Gain (BW-OC)", "#27844a", "-.", "D"),
    ("combined_throughput_gain", "E2E Throughput Gain (SD+BW-OC)", "#286aae", "-", "^"),
)


def plot_figure14(output_dir: Path) -> tuple[Path, Path]:
    """Plot the selected subset of the completed sweep."""
    sweep = load_orchestration_sweep()
    models = tuple(sweep.workload.models)
    workloads = tuple(sweep.workload.workloads)
    if len(models) != 2 or len(workloads) != 3:
        raise ValueError("Figure 14 requires two models and three workload panels")
    widths = sweep.verification_lengths
    groups = tuple(product(sweep.plot_batch_sizes, sweep.acceptance_sources))
    num_sources = len(sweep.acceptance_sources)
    group_span = widths[-1]
    positions = tuple(i * (group_span + 0.75) + (i // num_sources) * 1.25 for i in range(len(groups)))
    with (output_dir / "cases.csv").open(newline="", encoding="utf-8") as stream:
        rows = {
            (row["workload"], row["model"], int(row["batch_size"]),
             row["acceptance_source"], int(row["verification_length"])): row
            for row in csv.DictReader(stream) if int(row["batch_size"]) in sweep.plot_batch_sizes
        }

    figure = Figure(figsize=(13.6, 8.1))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2, sharex=True, sharey=True, squeeze=False)
    bars = (
        Patch(facecolor=REFERENCE, edgecolor=ORANGE_EDGE, hatch="///", label="Prefill w/o BW-OC"),
        Patch(facecolor=PREFILL, edgecolor=ORANGE_EDGE, alpha=0.65, label="Prefill w/ BW-OC"),
        Patch(facecolor=DECODE, label="PIM Decode"),
    )
    lines = tuple(Line2D([], [], label=label, color=color, linestyle=style, marker=marker, markersize=3)
                  for _, label, color, style, marker in CURVES)
    figure.legend(handles=(*bars, *lines), loc="upper center", bbox_to_anchor=(0.51, 0.985),
                  ncol=3, frameon=False, fontsize=11, handlelength=2.3)

    y_ticks = (0, 0.5, 1, 1.5, 2, 2.5)
    width = 0.78
    for row_index, workload in enumerate(workloads):
        for col, model in enumerate(models):
            ax = axes[row_index, col]
            right = ax.twinx()
            for start, (batch, source) in zip(positions, groups, strict=True):
                group = [rows[workload, model, batch, source, V] for V in widths]
                xs = [start + V - 1 for V in widths]
                decode_x = [x - 0.075 * width for x in xs]
                prefill_x = [x + 0.075 * width for x in xs]
                baseline = float(group[0]["reference_latency_ns"])
                decode = [float(point["decode_latency_ns"]) / baseline for point in group]
                ax.bar(decode_x, decode, width=width, color=DECODE, edgecolor="#68717e", linewidth=0.3)
                ax.bar(decode_x[0], float(group[0]["prefill_latency_ns"]) / baseline, bottom=decode[0],
                       width=width, color=REFERENCE, edgecolor=ORANGE_EDGE, hatch="///", linewidth=0.4)
                ax.bar(prefill_x, [float(point["prefill_active_ns"]) / baseline for point in group],
                       bottom=[float(point["prefill_start_ns"]) / baseline for point in group],
                       width=width, color=PREFILL, edgecolor=ORANGE_EDGE, linewidth=0.4, alpha=0.65)
                for field, _, color, style, marker in CURVES:
                    right.plot(xs, [float(point[field]) for point in group],
                               color=color, linestyle=style, marker=marker, markersize=3, linewidth=1)
            if row_index == 0:
                ax.set_title(MODEL_LABELS.get(model, model), fontsize=14)
            if col == 0:
                ax.set_ylabel(WORKLOAD_LABELS.get(workload, workload), rotation=0, labelpad=18, fontsize=12)
            ax.set_ylim(y_ticks[0], y_ticks[-1])
            ax.set_xlim(-1, positions[-1] + group_span)
            ax.set_yticks(y_ticks)
            ax.set_xticks([start + (group_span - 1) / 2 for start in positions], [source for _, source in groups])
            ax.tick_params(axis="x", length=0, labelbottom=row_index == 2)
            ax.tick_params(axis="y", labelleft=col == 0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
            right.set_ylim(y_ticks[0], y_ticks[-1])
            right.set_yticks(y_ticks)
            right.axhline(1, color=CURVES[-1][2], linestyle=":", linewidth=0.8, alpha=0.65)
            right.tick_params(axis="y", labelright=col == 1, colors=CURVES[-1][2])
            if row_index == 2:
                for index, batch in enumerate(sweep.plot_batch_sizes):
                    first = positions[index * num_sources]
                    last = positions[(index + 1) * num_sources - 1]
                    left, right_edge = first - 0.45, last + (group_span - 0.55)
                    ax.plot([left, left, right_edge, right_edge], [-0.17, -0.20, -0.20, -0.17],
                            color="#667085", linewidth=0.7, transform=ax.get_xaxis_transform(), clip_on=False)
                    ax.text((left + right_edge) / 2, -0.24, f"BS={batch}", ha="center", va="top",
                            transform=ax.get_xaxis_transform(), fontsize=11)

    annotation = axes[1, 0]
    for V in widths:
        annotation.text(positions[min(1, len(positions) - 1)] + V - 1, -0.11, f"V={V}", rotation=90,
                        ha="center", va="center",
                        transform=annotation.get_xaxis_transform(), fontsize=8)
    annotation.text(0.51, -0.12, f"Each bar group represents verification length {widths[0]}–{widths[-1]}",
                    transform=annotation.transAxes, va="center", fontsize=10)
    figure.subplots_adjust(left=0.13, right=0.89, bottom=0.14, top=0.85, wspace=0.035, hspace=0.32)
    figure.text(0.031, 0.5, "Normalized Execution Time", rotation=90, va="center", fontsize=15)
    figure.text(0.954, 0.5, "E2E Throughput Gain", rotation=90, va="center", fontsize=15, color=CURVES[-1][2])
    pdf, png = output_dir / "fig14.pdf", output_dir / "fig14.png"
    figure.savefig(pdf)
    figure.savefig(png, dpi=300)
    figure.clear()
    return pdf, png
