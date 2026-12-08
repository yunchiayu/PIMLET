"""Render PIMLET HotSpot temperature grids."""

from typing import Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from .parse_output import max_logic_mem_temp_from_file, read_grid_temperature_layer


def plot_hotspot_grid_heatmap(
    file_path: str,
    grid_size: Tuple[int, int],
    floorplan_size: Tuple[float, float],
    layer: int = 0,
    unit: str = "K",
    cmap: str = "inferno",
    save_path: Optional[str] = None,
    show: bool = True,
    file_path_non_grid: Optional[str] = None,
):
    """
    Plot a heatmap from a HotSpot grid temperature output file.

    Parameters
    ----------
    file_path : str
        Path to HotSpot grid temperature output text file.
        Expected format contains blocks like:
            Layer 0:
            0 <tab> 338.61
            1 <tab> 338.61
            ...
    grid_size : (rows, cols)
        Grid resolution used by HotSpot.
    floorplan_size : (width_m, height_m)
        Physical floorplan dimensions in meters. Used to label axes in mm.
    layer : int
        Which layer index to plot.
    unit : str
        "K" or "C". If "C", converts from Kelvin to Celsius.
    cmap : str
        Matplotlib colormap.
    save_path : Optional[str]
        If provided, saves the figure to this path.
    show : bool
        If True, calls plt.show().

    Returns
    -------
    data2d : np.ndarray
        The (rows, cols) temperature grid for the selected layer.
    """
    w_m, h_m = floorplan_size

    data2d = read_grid_temperature_layer(file_path, grid_size, layer)

    if unit.upper() == "C":
        data2d = data2d - 273.15
        unit_label = "°C"
    elif unit.upper() == "K":
        unit_label = "K"
    else:
        raise ValueError("unit must be 'K' or 'C'")

    # Axis in mm (HotSpot typically uses meters in config; plotting in mm is convenient)
    x_mm = w_m * 1e3
    y_mm = h_m * 1e3

    tmin = float(np.min(data2d))
    if file_path_non_grid:
        non_grid_results = max_logic_mem_temp_from_file(file_path_non_grid)
        tmax_logic, tmax_mem = non_grid_results["max_logic_C"], non_grid_results["max_mem_C"]
    else:
        tmax = float(np.max(data2d))

    fig, ax = plt.subplots()
    im = ax.imshow(
        data2d,
        origin="upper",  # HotSpot writes grid rows from top to bottom.
        interpolation="nearest",
        extent=[0, x_mm, 0, y_mm],
        aspect="equal",
        cmap=cmap,
        vmin=tmin-0.3,  # Minimum value for the color scale
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=16)
    cbar.set_label(f"Temperature ({unit_label})", fontsize=24)

    # Helpful annotation: max
    if file_path_non_grid:
        ax.text(
            0.01,
            -0.04,
            f"Max Logic={tmax_logic:.2f}°C\nMax DRAM={tmax_mem:.2f}°C",
            transform=ax.transAxes,
            va="top",
            ha="left",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"),
            fontsize=20,
        )
    else:
        tmax = float(np.max(data2d))
        ax.text(
            0.01,
            0.99,
            f"max={tmax:.2f}{unit_label}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none"),
            fontsize=16,
        )

    ax.tick_params(
        axis="both",      # "x", "y", or "both"
        which="both",     # major and minor ticks
        bottom=False,
        top=False,
        left=False,
        right=False,
        labelbottom=False,
        labelleft=False
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return data2d
