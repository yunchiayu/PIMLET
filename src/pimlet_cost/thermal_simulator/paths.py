"""Stable thermal resource locations, independent of evaluator module layout."""

import os

# Keep lexical absolute paths, matching the former designs.py resource lookup.
THERMAL_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG_DIR = os.path.join(THERMAL_ROOT, "data")
HOTSPOT_BIN = os.path.join(THERMAL_ROOT, "bin", "hotspot")
RUNS_DIR = os.path.join(THERMAL_ROOT, "runs")


def design_run_paths(suffix: str) -> dict[str, str]:
    """Return HotSpot resource and run paths for a design evaluator's case suffix."""
    return {
        "cfg_file_dir": DEFAULT_CFG_DIR,
        "hotspot_exe_path": HOTSPOT_BIN,
        "input_file_dir": os.path.join(RUNS_DIR, "input" + suffix),
        "output_file_dir": os.path.join(RUNS_DIR, "output" + suffix),
    }
