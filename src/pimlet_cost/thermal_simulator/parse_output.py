"""Parse block maxima and grid temperatures from PIMLET HotSpot outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

LOGIC_RE = re.compile(r'LOGIC', re.IGNORECASE)
MEM_RE   = re.compile(r'MEM', re.IGNORECASE)

def kelvin_to_celsius(T_k):
    """
    Convert temperature from Kelvin to Celsius.

    Parameters
    ----------
    T_k : float
        Temperature in Kelvin

    Returns
    -------
    float
        Temperature in Celsius
    """
    return T_k - 273.15

def max_logic_mem_temp(text: str):
    max_logic = None
    max_mem = None
    max_logic_line = None
    max_mem_line = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        # split on whitespace or tab
        parts = re.split(r'\s+', line)
        if len(parts) < 2:
            continue

        name = parts[0]
        try:
            temp = float(parts[1])
        except ValueError:
            continue

        if LOGIC_RE.search(name):
            if (max_logic is None) or (temp > max_logic):
                max_logic, max_logic_line = temp, name
        elif MEM_RE.search(name):
            if (max_mem is None) or (temp > max_mem):
                max_mem, max_mem_line = temp, name

    return {
        "max_logic_K": max_logic,
        "max_logic_C": kelvin_to_celsius(max_logic) if max_logic is not None else None,
        "max_logic_node": max_logic_line,
        "max_mem_K": max_mem,
        "max_mem_C": kelvin_to_celsius(max_mem) if max_mem is not None else None,
        "max_mem_node": max_mem_line,
    }

def max_logic_mem_temp_from_file(path: str | Path):
    return max_logic_mem_temp(Path(path).read_text())


def read_grid_temperature_layer(file_path: str | Path, grid_size: tuple[int, int], layer: int = 0) -> np.ndarray:
    """Read one grid layer in Kelvin, preserving file order and permissive parsing."""
    import numpy as np

    file_path = str(Path(file_path))
    rows, cols = grid_size
    n = rows * cols

    # Parse file into {layer_id: 1D array of length n}
    layers: dict[int, np.ndarray] = {}
    current_layer = None
    values = []

    layer_header_re = re.compile(r"^\s*Layer\s+(\d+)\s*:\s*$")

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            m = layer_header_re.match(line)
            if m:
                # Flush previous layer
                if current_layer is not None and values:
                    layers[current_layer] = np.array(values, dtype=float)
                current_layer = int(m.group(1))
                values = []
                continue

            # Data line: "<idx>\t<temp>" or "<idx> <temp>"
            if current_layer is not None:
                parts = re.split(r"\s+", line)
                if len(parts) >= 2:
                    try:
                        _idx = int(parts[0])
                        temp = float(parts[1])
                        values.append(temp)
                    except ValueError:
                        # Ignore malformed lines
                        pass

    # Flush last layer
    if current_layer is not None and values:
        layers[current_layer] = np.array(values, dtype=float)

    if layer not in layers:
        available = sorted(layers.keys())
        raise ValueError(f"Layer {layer} not found in file. Available layers: {available}")

    vec = layers[layer]
    if vec.size != n:
        raise ValueError(
            f"Layer {layer} has {vec.size} values, but grid_size {grid_size} "
            f"expects {n} values (rows*cols)."
        )

    return vec.reshape(rows, cols)
