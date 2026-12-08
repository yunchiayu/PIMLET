"""Load shared DSE study inputs and an ordered axis definition."""

from dataclasses import dataclass, field
from pathlib import Path
import re

import yaml

from ae.workloads import WorkloadSweep, parse_workload_sweep, read_workload_yaml, require_sequential_decode


DSE_CONFIG = Path("config/ae/dse")


@dataclass(frozen=True)
class DseStudy:
    matrix: WorkloadSweep
    hardware_id: str
    system_path: Path
    thermal_lookup: Path
    systems_by_model: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class DseDesign:
    id: str
    value: int | str
    topology: dict[str, int]


@dataclass(frozen=True)
class DseAxis:
    id: str
    label: str
    reference: str
    designs: tuple[DseDesign, ...]
    palette: tuple[str, ...]


def load_dse_study(path: Path) -> DseStudy:
    """Resolve the system and thermal lookup relative to the study YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fields = {"workload", "system", "thermal_lookup"}
    if (not isinstance(raw, dict) or not fields <= raw.keys() <= fields | {"systems_by_model"}
            or any(not isinstance(raw[key], str) or not raw[key].strip() or Path(raw[key]).is_absolute()
                   for key in fields)):
        raise ValueError("DSE study requires relative workload, system, and thermal_lookup paths")
    workload_path = path.parent / raw["workload"]
    workload = read_workload_yaml(workload_path, set())
    require_sequential_decode(workload, workload_path)
    matrix = parse_workload_sweep(workload, workload_path)
    systems = raw.get("systems_by_model", {})
    if (not isinstance(systems, dict) or not systems.keys() <= matrix.models.keys()
            or any(not isinstance(value, str) or not value.strip() or Path(value).is_absolute()
                   for value in systems.values())):
        raise ValueError("DSE systems_by_model requires workload model IDs and relative system paths")
    return DseStudy(
        matrix, "pimlet", path.parent / raw["system"], path.parent / raw["thermal_lookup"],
        {model: path.parent / system for model, system in systems.items()},
    )


def load_dse_axis(path: Path) -> DseAxis:
    """Read the axis display values and explicit topology overrides."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (not isinstance(raw, dict) or raw.keys() != {"label", "reference", "designs", "palette"}
            or not isinstance(raw["label"], str) or not raw["label"].strip()
            or not isinstance(raw["designs"], list) or not raw["designs"]):
        raise ValueError("DSE axis requires label, reference, palette, and a nonempty designs list")
    designs = []
    ids = set()
    for design in raw["designs"]:
        if not isinstance(design, dict) or design.keys() != {"id", "value", "topology"}:
            raise ValueError("Each DSE design requires id, value, and topology")
        name, value, topology = design["id"], design["value"], design["topology"]
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name in ids:
            raise ValueError(f"Invalid or duplicate DSE design ID {name!r}")
        if type(value) is not int and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"DSE design {name!r} requires an integer or string display value")
        if (not isinstance(topology, dict) or not topology
                or any(not isinstance(field, str) or type(setting) is not int
                       for field, setting in topology.items())):
            raise ValueError(f"DSE design {name!r} requires topology fields with integer values")
        designs.append(DseDesign(name, value, topology))
        ids.add(name)
    if not isinstance(raw["reference"], str) or raw["reference"] not in ids:
        raise ValueError("DSE reference must name a configured design")
    palette = raw["palette"]
    if (not isinstance(palette, list) or len(palette) != len({design.value for design in designs})
            or any(not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color)
                   for color in palette)):
        raise ValueError("DSE palette requires one hex color per distinct display value")
    return DseAxis(path.stem, raw["label"], raw["reference"], tuple(designs), tuple(palette))
