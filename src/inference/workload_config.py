"""Load a single inference workload and its decode policy from YAML."""

from dataclasses import dataclass
from os.path import normpath
from pathlib import Path

import yaml

from workload.workload import DecodeWorkload

from .speculative_decoding import SpeculativeDecoding, load_acceptance_table


@dataclass(frozen=True)
class WorkloadConfig:
    """A model path and resolved settings for one inference run."""

    model_config_path: Path
    workload: DecodeWorkload
    speculative: SpeculativeDecoding | None = None
    acceptance_table_path: Path | None = None
    acceptance_source: str | None = None


def _relative_path(value: object, field: str, parent: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty path")
    return Path(normpath(parent / value))


def load_workload_config(
    path: Path, *, model_config_path: Path | None = None, batch_size: int | None = None,
    input_seq_len: int | None = None, max_gen_len: int | None = None,
) -> WorkloadConfig:
    """Read workload settings, applying any explicit command-line overrides."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.keys() != {
        "model_config_path", "batch_size", "input_seq_len", "max_gen_len", "decode",
    }:
        raise ValueError(f"{path} requires model_config_path, batch_size, input_seq_len, max_gen_len, and decode")
    configured_model = _relative_path(document["model_config_path"], "model_config_path", path.parent)
    model = configured_model if model_config_path is None else model_config_path
    workload = DecodeWorkload(
        batch_size=document["batch_size"] if batch_size is None else batch_size,
        context_length=document["input_seq_len"] if input_seq_len is None else input_seq_len,
        max_gen_len=document["max_gen_len"] if max_gen_len is None else max_gen_len,
    )
    decode = document["decode"]
    if not isinstance(decode, dict) or decode.get("mode") not in ("sequential", "speculative"):
        raise ValueError("decode.mode must be 'sequential' or 'speculative'")
    if decode["mode"] == "sequential":
        if decode.keys() != {"mode"}:
            raise ValueError("sequential decode only accepts decode.mode")
        return WorkloadConfig(model, workload)

    if decode.keys() != {"mode", "verification_length", "acceptance_table_path", "acceptance_source"}:
        raise ValueError("speculative decode requires verification_length, acceptance_table_path, and acceptance_source")
    width = decode["verification_length"]
    if type(width) is not int or width < 2:
        raise ValueError("Speculative verification_length must be an integer of at least two")
    source = decode["acceptance_source"]
    if not isinstance(source, str) or not source.strip():
        raise ValueError("decode.acceptance_source must be a nonempty table key")
    table_path = _relative_path(decode["acceptance_table_path"], "decode.acceptance_table_path", path.parent)
    profiles = load_acceptance_table(table_path)
    table = profiles.get(source)
    if not isinstance(table, dict):
        raise ValueError(f"{table_path} is missing the {source} acceptance table")
    draft = str(width - 1)
    if draft not in table:
        raise ValueError(f"{table_path} is missing {source} acceptance for draft length {draft}")
    return WorkloadConfig(model, workload, SpeculativeDecoding(width, table[draft]), table_path, source)
