"""Read shared axes from artifact workload sweeps."""

from dataclasses import dataclass
from pathlib import Path
import re

import yaml


@dataclass(frozen=True)
class WorkloadSweep:
    models: dict[str, Path]
    batch_sizes: tuple[int, ...]
    workloads: dict[str, tuple[int, int]]


def _named_mapping(value: object, field: str) -> dict:
    if not isinstance(value, dict) or not value or any(
        not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in value
    ):
        raise ValueError(f"{field} must be a nonempty mapping with simple IDs")
    return value


def profile_paths(value: object, field: str, directory: Path) -> dict[str, Path]:
    profiles = _named_mapping(value, field)
    if any(not isinstance(path, str) or not path.strip() or Path(path).is_absolute()
           for path in profiles.values()):
        raise ValueError(f"{field} paths must be relative to the workload YAML")
    return {name: directory / path for name, path in profiles.items()}


def read_workload_yaml(path: Path, fields: set[str]) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"models", "batch_sizes", "workloads", "decode"} | fields
    if not isinstance(raw, dict) or raw.keys() != required:
        raise ValueError(f"{path} must define {', '.join(sorted(required))}")
    return raw


def parse_workload_sweep(raw: dict, path: Path) -> WorkloadSweep:
    models = profile_paths(raw["models"], "models", path.parent)
    batch_sizes = raw["batch_sizes"]
    if (not isinstance(batch_sizes, list) or not batch_sizes
            or any(type(batch) is not int or batch < 1 for batch in batch_sizes)
            or len(set(batch_sizes)) != len(batch_sizes)):
        raise ValueError("batch_sizes must contain unique positive integers")
    workloads = {}
    for name, values in _named_mapping(raw["workloads"], "workloads").items():
        if not isinstance(values, dict) or values.keys() != {"input_seq_len", "max_gen_len"}:
            raise ValueError(f"{name} must define input_seq_len and max_gen_len")
        prompt, generation = values["input_seq_len"], values["max_gen_len"]
        if type(prompt) is not int or prompt < 1 or type(generation) is not int or generation < 2:
            raise ValueError(f"{name} requires a positive input length and at least two output tokens")
        workloads[name] = (prompt, generation)
    return WorkloadSweep(models, tuple(batch_sizes), workloads)


def require_sequential_decode(raw: dict, path: Path) -> None:
    if raw["decode"] != {"mode": "sequential"}:
        raise ValueError(f"{path} requires decode.mode: sequential")
