"""Render edge and server end-to-end figures from case tables."""

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


BATCH_SIZES = (1, 4, 16)
WORKLOADS = (("SILO", "SL"), ("LISO", "LS"), ("LILO", "LL"))
METRICS = (
    ("total_latency_ns", "Norm. E2E\nSpeedup"),
    ("total_energy_mj", "Norm. E2E.    \n Energy Efficiency"),
)
FIGURE_NAME = "result_baseline_comparison_e2e_synthetic_analytic_edge"

Point = tuple[str, int, str, str]


@dataclass(frozen=True)
class _FigureStyle:
    scenario: str
    models: tuple[tuple[str, str], ...]
    systems: tuple[tuple[str, str, str, str], ...]
    figsize: tuple[float, float]
    font_size: int
    y_limits: tuple[float, float]
    tick_step: float
    row_label_pad: float
    row_label_offsets: tuple[float, float]
    legend_y: float
    batch_label_y: float
    model_label_y: float
    fit_y_limits: bool = False


_EDGE = _FigureStyle(
    scenario="edge",
    models=(("olmo-1b", "OLMO 1B (MHA+Dense)"), ("qwen-3-4b", "Qwen-3 4B (GQA+Dense)")),
    systems=(
        ("a6000_2x", "A6000x2", "black", ""),
        ("aim", "AiM", "#c9ef91", "//"),
        ("h2llm", "H2LLM", "#98e495", "xx"),
        ("pimlet", "PIMLET-Tiny", "#fe8a3a", "--"),
    ),
    figsize=(16.7, 5.5), font_size=24, y_limits=(9.0, 17.9), tick_step=3.0,
    row_label_pad=0.03, row_label_offsets=(0.0, -0.07), legend_y=1.04, batch_label_y=-0.15, model_label_y=-0.13,
)

_SERVER = _FigureStyle(
    scenario="server",
    models=(
        ("qwen-3-32b", "Qwen-3-32B (GQA+Dense)"),
        ("qwen-3-30b-a3b-instruct-2507", "Qwen-3-30B-A3B (GQA+MoE)"),
        ("gemma-4-26b-a4b-it", "Gemma-4-26B-A4B (GQA+MoE)"),
    ),
    systems=(
        ("h100_2x", "H100x4", "black", ""),
        ("attacc", "AttAcc", "#c9ef91", "//"),
        ("duplex", "Duplex", "#98e495", "//"),
        ("papi", "PAPI", "#92b75c", "//"),
        ("pimlet", "PIMLET", "#fe8a3a", "--"),
    ),
    figsize=(25.0, 3.5), font_size=20, y_limits=(8.0, 11.9), tick_step=2.0,
    row_label_pad=0.03, row_label_offsets=(0.0, -0.15), legend_y=1.09, batch_label_y=-0.20, model_label_y=-0.29,
    fit_y_limits=True,
)


def _load_e2e_values(path: Path, style: _FigureStyle) -> dict[Point, tuple[float, float]]:
    points = {
        (model, batch, workload, system)
        for model, _ in style.models for batch in BATCH_SIZES
        for workload, _ in WORKLOADS for system, *_ in style.systems
    }
    costs = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"model", "batch_size", "workload", "system", *(field for field, _ in METRICS)}
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"cases.csv is missing {style.scenario} plot columns")
        for row in reader:
            try:
                key = (row["model"], int(row["batch_size"]), row["workload"], row["system"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid batch size in {style.scenario} plot row {reader.line_num}") from error
            if key not in points:
                continue
            if key in costs:
                raise ValueError(f"Duplicate {style.scenario} plot case {key}")
            try:
                latency = float(row["total_latency_ns"])
                energy = float(row["total_energy_mj"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid end-to-end costs for {key}") from error
            if not all(isfinite(value) and value > 0 for value in (latency, energy)):
                raise ValueError(f"Expected finite positive end-to-end costs for {key}")
            costs[key] = (latency, energy)
    if missing := points - costs.keys():
        raise ValueError(f"Missing {len(missing)} {style.scenario} plot cases, including {min(missing)}")

    # Inverting the cost makes a taller bar represent better latency or energy.
    xpu = style.systems[0][0]
    normalized = {}
    for key, (latency, energy) in costs.items():
        xpu_latency, xpu_energy = costs[(*key[:3], xpu)]
        ratios = (xpu_latency / latency, xpu_energy / energy)
        if not all(isfinite(value) and value > 0 for value in ratios):
            raise ValueError(f"Invalid normalized end-to-end costs for {key}")
        normalized[key] = ratios
    return normalized


def load_edge_e2e_values(path: Path) -> dict[Point, tuple[float, float]]:
    """Read and normalize per-workload latency and energy to A6000-2×."""
    return _load_e2e_values(path, _EDGE)


def load_server_e2e_values(path: Path) -> dict[Point, tuple[float, float]]:
    """Read and normalize per-workload latency and energy to H100x4."""
    return _load_e2e_values(path, _SERVER)


def _draw_e2e_figure(values: dict[Point, tuple[float, float]], style: _FigureStyle):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    font_size = style.font_size
    figure = Figure(figsize=style.figsize)
    axes = figure.subplots(2, len(style.models), sharey="row")
    group_width, bar_gap = 0.85, 0.02
    bar_width = (group_width - (len(style.systems) - 1) * bar_gap) / len(style.systems)
    centers = [cluster * (len(WORKLOADS) + 0.1) + group
               for cluster in range(len(BATCH_SIZES)) for group in range(len(WORKLOADS))]
    points = [(batch, workload) for batch in BATCH_SIZES for workload, _ in WORKLOADS]
    for row, upper in enumerate(style.y_limits):
        if style.fit_y_limits:
            # Keep the original limits when all bars fit, with space for PIMLET value labels.
            upper = max(upper, max(value[row] for value in values.values()) * 1.04,
                        max(value[row] for key, value in values.items() if key[-1] == "pimlet") * 1.25 + 0.4)
        for column, (model, _) in enumerate(style.models):
            ax = axes[row, column]
            for index, (system, label, color, hatch) in enumerate(style.systems):
                offset = (index - (len(style.systems) - 1) / 2) * (bar_width + bar_gap)
                bars = ax.bar(
                    [x + offset for x in centers],
                    [values[model, batch, workload, system][row] for batch, workload in points],
                    width=bar_width, label=label if (row, column) == (0, 0) else None,
                    color=color, edgecolor="black", linewidth=1.0, hatch=hatch,
                )
                if system == "pimlet":
                    for bar in bars:
                        height = bar.get_height()
                        ax.annotate(
                            f"{height:.1f}", (bar.get_x() + bar.get_width() / 2 - 0.05, height + 0.3),
                            xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                            fontsize=font_size, rotation=90, clip_on=False, zorder=2000,
                        )

            ax.set_xticks(centers)
            ax.set_xticklabels([label for _, label in WORKLOADS] * len(BATCH_SIZES) if row == 1 else [],
                               fontsize=font_size)
            ax.tick_params(axis="x", labelbottom=row == 1, pad=2)
            ax.tick_params(axis="y", labelsize=font_size, labelleft=column == 0)
            ax.grid(True, axis="y", linestyle="--", linewidth=1.0, zorder=0)
            ax.set_ylim(0, upper)
            ax.yaxis.set_major_locator(MultipleLocator(style.tick_step))
            for index, batch in enumerate(BATCH_SIZES):
                start = index * len(WORKLOADS)
                end = start + len(WORKLOADS) - 1
                if index:
                    ax.vlines((centers[start - 1] + centers[start]) / 2, style.batch_label_y, 1.0,
                              transform=ax.get_xaxis_transform(), color="black", linewidth=1.2,
                              zorder=10, clip_on=False)
                if row == 1:
                    ax.text((centers[start] + centers[end]) / 2, style.batch_label_y, f"BS = {batch}",
                            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=font_size)
            x_margin = group_width / 2 + 0.12
            ax.set_xlim(centers[0] - x_margin, centers[-1] + x_margin)
            for spine in ax.spines.values():
                spine.set_linewidth(1.2)
                spine.set_color("black")
            ax.spines["left"].set_visible(column == 0)
            ax.spines["right"].set_visible(column == len(style.models) - 1)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(style.systems), fontsize=font_size,
                  bbox_to_anchor=(0.5, style.legend_y))
    figure.subplots_adjust(top=0.9, bottom=0.0, wspace=0.0, hspace=0.0)

    first = axes[0, 0].get_position()
    for x in (first.x0, *(ax.get_position().x1 for ax in axes[0])):
        figure.add_artist(Line2D([x, x], [axes[1, 0].get_position().y0 - 0.15, first.y1],
                                 transform=figure.transFigure, color="black", linewidth=1.5,
                                 solid_capstyle="butt", zorder=1000, clip_on=False))
    for row, (_, label) in enumerate(METRICS):
        position = axes[row, 0].get_position()
        figure.text(position.x0 - style.row_label_pad,
                    (position.y0 + position.y1) / 2 + style.row_label_offsets[row], label,
                    ha="right", va="center", rotation=90, fontsize=font_size)
    for column, (_, label) in enumerate(style.models):
        position = axes[1, column].get_position()
        figure.text((position.x0 + position.x1) / 2, position.y0 + style.model_label_y, label,
                    ha="center", va="top", fontsize=font_size)
    return figure


def _save_e2e(
    cases_path: Path, output_dir: Path, filename_stem: str, style: _FigureStyle,
) -> tuple[Path, Path]:
    from matplotlib import rc_context, rcParamsDefault

    values = _load_e2e_values(cases_path, style)
    output_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = (output_dir / f"{filename_stem}.{suffix}" for suffix in ("png", "pdf"))
    with rc_context(rc=rcParamsDefault):
        figure = _draw_e2e_figure(values, style)
        for path in (png, pdf):
            figure.savefig(path, dpi=300, bbox_inches="tight")
    return png, pdf


def plot_edge_e2e(
    cases_path: Path, output_dir: Path, *, filename_stem: str = FIGURE_NAME,
) -> tuple[Path, Path]:
    """Save the synthetic edge E2E comparison as PNG and PDF."""
    return _save_e2e(cases_path, output_dir, filename_stem, _EDGE)


def plot_server_e2e(
    cases_path: Path, output_dir: Path, *, filename_stem: str = "server_baselines",
) -> tuple[Path, Path]:
    """Save the synthetic server E2E comparison as PNG and PDF."""
    return _save_e2e(cases_path, output_dir, filename_stem, _SERVER)
