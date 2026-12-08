"""Run the six PIMLET DSE sweeps and render the combined Figure 10."""

import csv
from pathlib import Path

from .config import DSE_CONFIG, DseAxis, load_dse_axis, load_dse_study
from .partition_plot import draw_partition_axis
from .plot import draw_grouped_axis
from .run import run_dse_axis


# Grid columns reserve space between the lower middle and right y-axis labels.
SCALAR_PANELS = (
    ("pimlets-per-channel", "(a) #PIMLETs", 0, 0),
    ("macs-per-gemm", "(b) #MACs/GEMM", 0, 1),
    ("gdl", "(c) #GDL", 0, 3),
    ("global-buffer", "(d) Global Buffer Size", 1, 0),
    ("local-weight-buffer", "(e) Local Weight Buffer Size", 1, 1),
)


def _reference_cases(cases_path: Path, axis: DseAxis, expected: set[tuple[str, int, str]]) -> dict:
    """Read the reference request costs and physical settings used in normalization."""
    fields = (
        "input_seq_len", "max_gen_len", "representative_context", "num_decode_steps",
        "prefill_latency_ns", "decode_latency_ns", "total_latency_ns",
        "prefill_energy_mj", "decode_energy_mj", "total_energy_mj",
        "system_usd", "num_devices", "num_channels", "num_pimlets_per_channel", "num_banks_per_pu",
        "gdl_bits", "macs_per_gemm", "logic_process", "available_capacity_bits",
        "global_buffer_bits", "local_weight_buffer_bits_per_gemm",
    )
    requests = {}
    with cases_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["design_id"] != axis.reference:
                continue
            key = (row["model"], int(row["batch_size"]), row["workload"])
            if key in requests:
                raise ValueError(f"Duplicate Figure 10 reference request in {axis.id}: {key}")
            requests[key] = tuple(row[field] for field in fields)
    if requests.keys() != expected:
        raise ValueError(f"Incomplete Figure 10 reference requests in {axis.id}")
    return requests


def run_figure10(output_dir: Path) -> tuple[int, tuple[Path, Path]]:
    """Evaluate all six axes and draw the composite from their summaries."""
    study = load_dse_study(DSE_CONFIG / "server.yaml")
    expected = {
        (model, batch, workload)
        for model in study.matrix.models
        for batch in study.matrix.batch_sizes
        for workload in study.matrix.workloads
    }
    names = [name for name, _, _, _ in SCALAR_PANELS] + ["partition"]
    axes = {name: load_dse_axis(DSE_CONFIG / "axes" / f"{name}.yaml") for name in names}
    common_reference = None
    count = 0
    for name, axis in axes.items():
        destination = output_dir / name
        count += run_dse_axis(study, axis, destination)
        reference_cases = _reference_cases(destination / "cases.csv", axis, expected)
        if common_reference is None:
            common_reference = reference_cases
        elif reference_cases != common_reference:
            raise ValueError(f"Figure 10 axis {name} has a different reference profile or request result")
    return count, plot_figure10(output_dir, axes)


def _draw_palette_legend(ax, columns: tuple[tuple[DseAxis, ...], ...]) -> None:
    """Display each design list beside the corresponding row of color swatches."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
    from matplotlib.patches import Rectangle

    palette_columns = []
    for column in columns:
        rows = []
        for axis in column:
            values = ", ".join(str(design.value) for design in axis.designs)
            label = TextArea(f"{axis.label}: [{values}]", textprops={"size": 13})
            swatches = DrawingArea(64, 14)
            for index, color in enumerate(axis.palette):
                swatches.add_artist(Rectangle((index * 12, 1), 7, 12, facecolor=color,
                                              edgecolor="black", linewidth=0.45))
            rows.append(HPacker(children=[label, swatches], align="center", pad=0, sep=10))
        palette_columns.append(VPacker(children=rows, align="right", pad=0, sep=6))
    box = HPacker(children=palette_columns, align="top", pad=0, sep=12)
    container = AnchoredOffsetbox(loc="center", child=box, pad=0.45, frameon=True)
    container.patch.set_boxstyle("round,pad=0,rounding_size=0.18")
    container.patch.set_edgecolor("0.8")
    ax.add_artist(container)
    ax.set_axis_off()


def plot_figure10(output_dir: Path, axes: dict[str, DseAxis]) -> tuple[Path, Path]:
    """Render the five grouped plots and the partition scatter on one page."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    fig = Figure(figsize=(16, 7.5))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(
        2, 4, width_ratios=(1, 1, 0.43, 1),
        left=0.067, right=0.923, bottom=0.095, top=0.73, wspace=0.055, hspace=0.35,
    )
    for name, title, row, col in SCALAR_PANELS:
        left = fig.add_subplot(grid[row, col])
        right, line_handles = draw_grouped_axis(left, output_dir / name / "summary_by_batch.csv", axis=axes[name])
        left.set_title(title, fontsize=14)
        left.tick_params(labelsize=13, length=3)
        if col != 0:
            left.set_ylabel("")
            left.tick_params(labelleft=False)
        else:
            left.yaxis.label.set_size(13)
        if name in ("gdl", "local-weight-buffer"):
            right.set_ylabel("Norm. Cost /\nEnergy Efficiency", fontsize=13)
            right.tick_params(labelsize=13, length=3)
        else:
            right.set_ylabel("")
            right.tick_params(right=False, labelright=False)

    scatter = fig.add_subplot(grid[1, 3])
    scatter_handles = draw_partition_axis(
        scatter, output_dir / "partition" / "summary.csv", axis=axes["partition"],
    )
    scatter.set_title("(f) Partition", fontsize=14)
    scatter.set_xlabel("Norm. Throughput", fontsize=13)
    scatter.set_ylabel("Norm. Cost Efficiency", fontsize=13)
    scatter.xaxis.set_major_locator(MultipleLocator(0.2))
    scatter.yaxis.set_major_locator(MultipleLocator(0.25))
    scatter.tick_params(labelsize=13, length=3)

    palette_ax = fig.add_axes([0.052, 0.846, 0.896, 0.14])
    _draw_palette_legend(palette_ax, (
        (axes["pimlets-per-channel"], axes["macs-per-gemm"], axes["gdl"]),
        (axes["global-buffer"], axes["local-weight-buffer"]),
    ))
    efficiency_ax = fig.add_axes([0.035, 0.769, 0.355, 0.062])
    efficiency_ax.set_axis_off()
    efficiency_ax.legend(handles=line_handles, loc="center", ncols=2, fontsize=13)
    partition_ax = fig.add_axes([0.395, 0.769, 0.58, 0.062])
    partition_ax.set_axis_off()
    partition_ax.legend(handles=scatter_handles, loc="center", ncols=4, fontsize=13)

    pdf = output_dir / "fig10.pdf"
    png = output_dir / "fig10.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    return pdf, png
