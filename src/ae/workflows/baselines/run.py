"""Evaluate a matrix of sequential inference requests."""

from dataclasses import dataclass
from pathlib import Path

from ae.workloads import parse_workload_sweep, profile_paths, read_workload_yaml, require_sequential_decode

from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report
from inference.system_config import load_inference_system
from workload.model import load_model_config
from workload.workload import DecodeWorkload

from .calc import CaseKey, CaseMetrics, write_comparison_tables


EDGE_SYNTHETIC_MATRIX = Path("config/ae/baseline/edge/workloads/synthetic.yaml")
EDGE_BASELINE_RESULTS = Path("results/baselines/edge")
SERVER_SYNTHETIC_MATRIX = Path("config/ae/baseline/server/workloads/synthetic.yaml")
SERVER_BASELINE_RESULTS = Path("results/baselines/server")


@dataclass(frozen=True)
class BaselineMatrix:
    reference: str
    systems: dict[str, Path]
    models: dict[str, Path]
    batch_sizes: tuple[int, ...]
    workloads: dict[str, tuple[int, int]]


def load_baseline_matrix(path: Path) -> BaselineMatrix:
    """Read a sequential comparison sweep and its system profiles."""
    raw = read_workload_yaml(path, {"reference", "systems"})
    require_sequential_decode(raw, path)
    sweep = parse_workload_sweep(raw, path)
    systems = profile_paths(raw["systems"], "systems", path.parent)
    reference = raw["reference"]
    if not isinstance(reference, str) or reference not in systems:
        raise ValueError("The workload reference must name a configured system")
    return BaselineMatrix(reference, systems, sweep.models, sweep.batch_sizes, sweep.workloads)


def run_baseline_matrix(matrix_path: Path, output_dir: Path) -> int:
    """Write case reports and comparison tables, and return the number of completed requests."""
    matrix = load_baseline_matrix(matrix_path)
    models = {name: load_model_config(path) for name, path in matrix.models.items()}
    systems = {name: load_inference_system(path) for name, path in matrix.systems.items()}
    runs: dict[CaseKey, CaseMetrics] = {}
    for model_id, model in models.items():
        for batch_size in matrix.batch_sizes:
            for workload_id, (prompt, generation) in matrix.workloads.items():
                workload = DecodeWorkload(batch_size, prompt, generation)
                for system_id, system in systems.items():
                    key = (model_id, batch_size, workload_id, system_id)
                    report_path = (Path("cases") / model_id / f"batch-{batch_size}" / workload_id
                                   / system_id / "inference_report.json")
                    try:
                        estimate = evaluate_system_inference(model, workload, system)
                        report = build_inference_report(
                            model, workload, estimate, model_config_path=matrix.models[model_id],
                            system_config_path=matrix.systems[system_id], include_softmax=system.include_softmax,
                        )
                        write_inference_report(output_dir / report_path, report)
                    except (OSError, ValueError) as error:
                        raise ValueError(f"Baseline case {key} failed: {error}") from error

                    runs[key] = CaseMetrics(
                        input_seq_len=prompt, max_gen_len=generation, num_decode_steps=estimate.decode.num_decode_steps,
                        representative_context=estimate.decode.representative_context,
                        prefill_latency_ns=estimate.prefill.latency_ns, prefill_energy_mj=estimate.prefill.energy_mj,
                        decode_latency_ns=estimate.decode.latency_total, decode_energy_mj=estimate.decode.energy_total,
                        total_latency_ns=estimate.latency_total, total_energy_mj=estimate.energy_total,
                        report_path=report_path.as_posix(),
                    )
    write_comparison_tables(output_dir, runs, reference=matrix.reference, systems=tuple(systems))
    return len(runs)
