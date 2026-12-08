"""Validated aggregate single-device xPU profiles; no hardware initialization."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class XpuSpec:
    name: str
    memory_type: str
    peak_compute: float    # TFLOP/s
    peak_bandwidth: float  # TB/s
    dram_RD: float         # pJ/b
    dram_WR: float         # pJ/b
    sram_l1: float         # pJ/b
    sram_l2: float         # pJ/b
    mac: float             # pJ/MAC
    dq: float              # pJ/b
    memory_capacity_gib: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonblank string")
        if not isinstance(self.memory_type, str) or self.memory_type not in (
            "gddr", "lpddr", "hbm"
        ):
            raise ValueError("memory_type must be 'gddr', 'lpddr', or 'hbm'")
        capacity = self.memory_capacity_gib
        if capacity is not None and (type(capacity) is not int or capacity <= 0):
            raise ValueError("memory_capacity_gib must be a positive integer")
        for field in fields(self):
            if field.name in ("name", "memory_type", "memory_capacity_gib"):
                continue
            value = getattr(self, field.name)
            positive = field.name in ("peak_compute", "peak_bandwidth")
            try:
                valid = (type(value) in (int, float) and isfinite(value)
                         and (value > 0 if positive else value >= 0))
            except OverflowError:
                valid = False
            if not valid:
                bound = "positive" if positive else "nonnegative"
                raise ValueError(f"{field.name} must be a finite {bound} number")

        if self.memory_type == "hbm" and self.dq != 0:
            raise ValueError("dq must be zero for HBM")


def _read_yaml_mapping(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"xPU {path.name} must contain a mapping")
    return document


def load_xpu_config(directory: Path) -> XpuSpec:
    """Load an xPU profile from its spec.yaml and energy.yaml files."""
    directory = Path(directory)
    spec = _read_yaml_mapping(directory / "spec.yaml")
    energy = _read_yaml_mapping(directory / "energy.yaml")
    try:
        memory_type = spec["memory-type"]
        dram = energy["DRAM"]["energy"]
        sram = energy["SRAM"]
        return XpuSpec(
            name=spec["name"],
            memory_type=memory_type,
            peak_compute=spec["peak-compute"],
            peak_bandwidth=spec["peak-bandwidth"],
            dram_RD=dram["RD"],
            dram_WR=dram["WR"],
            sram_l1=sram["l1"],
            sram_l2=sram["l2"],
            mac=energy["MAC"],
            dq=0.0 if memory_type == "hbm" else energy["DQ"],
            memory_capacity_gib=spec.get("memory-capacity-gib"),
        )
    except KeyError as error:
        raise ValueError(f"Missing xPU profile field: {error.args[0]}") from error
    except TypeError as error:
        raise ValueError(f"Invalid xPU profile structure in {directory.name}") from error
