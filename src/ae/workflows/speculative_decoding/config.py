"""Load the workload and system paths for the bandwidth-orchestration sweep."""

from dataclasses import dataclass
from pathlib import Path

from ae.workloads import WorkloadSweep, parse_workload_sweep, profile_paths, read_workload_yaml


CONFIG = Path("config/ae/prefill_decoding_bandwidth_orchestration")
WORKLOAD_PATH = CONFIG / "workloads/synthetic.yaml"
SEQUENTIAL_SYSTEM_PATH = CONFIG / "systems/pimlet_sequential.yaml"
OVERLAPPED_SYSTEM_PATH = CONFIG / "systems/pimlet_overlapped.yaml"


@dataclass(frozen=True)
class OrchestrationSweep:
    workload: WorkloadSweep
    verification_lengths: tuple[int, ...]
    acceptance_sources: tuple[str, ...]
    acceptance_tables: dict[str, Path]
    plot_batch_sizes: tuple[int, ...]


def load_orchestration_sweep(path: Path = WORKLOAD_PATH) -> OrchestrationSweep:
    raw = read_workload_yaml(path, {"plot_batch_sizes"})
    workload = parse_workload_sweep(raw, path)
    decode = raw["decode"]
    if (not isinstance(decode, dict) or decode.keys() != {"sequential", "speculative"}
            or decode["sequential"] != {"verification_length": 1}):
        raise ValueError("The orchestration sweep requires a sequential V=1 reference and speculative settings")
    speculative = decode["speculative"]
    if not isinstance(speculative, dict) or speculative.keys() != {
        "verification_lengths", "acceptance_sources", "acceptance_tables",
    }:
        raise ValueError("speculative decode requires verification_lengths, acceptance_sources, and acceptance_tables")
    widths = speculative["verification_lengths"]
    if (not isinstance(widths, list) or not widths
            or any(type(width) is not int or width < 2 for width in widths)
            or widths != sorted(set(widths))):
        raise ValueError("Speculative verification lengths must be unique increasing integers of at least two")
    sources = speculative["acceptance_sources"]
    if (not isinstance(sources, list) or not sources
            or any(not isinstance(source, str) or not source.isalnum() for source in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("acceptance_sources must contain unique alphanumeric table keys")
    tables = profile_paths(speculative["acceptance_tables"], "acceptance_tables", path.parent)
    if tables.keys() != workload.models.keys():
        raise ValueError("acceptance_tables must provide one table per model")
    plot_batches = raw["plot_batch_sizes"]
    if (not isinstance(plot_batches, list) or not plot_batches
            or any(type(batch) is not int or batch not in workload.batch_sizes for batch in plot_batches)
            or len(set(plot_batches)) != len(plot_batches)):
        raise ValueError("plot_batch_sizes must select unique batch sizes from the sweep")
    return OrchestrationSweep(workload, (1, *widths), tuple(sources), tables, tuple(plot_batches))
