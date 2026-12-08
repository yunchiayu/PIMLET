"""Evaluate the synthetic server target-verification sweep."""

import csv
from dataclasses import asdict
from io import StringIO
from pathlib import Path

from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report, write_text_atomic
from inference.speculative_decoding import SpeculativeDecoding, load_acceptance_table
from inference.system_config import load_inference_system
from pimlet.pimlet_config import PimletConfig
from workload.capacity import estimate_memory_capacity
from workload.model import load_model_config
from workload.workload import DecodeWorkload

from .config import OVERLAPPED_SYSTEM_PATH, SEQUENTIAL_SYSTEM_PATH, load_orchestration_sweep


RESULTS = Path("results/ae/speculative-decoding")


def _acceptance_profiles(
    path: Path, sources: tuple[str, ...], verification_lengths: tuple[int, ...],
) -> dict[str, tuple[SpeculativeDecoding | None, ...]]:
    tables = load_acceptance_table(path)
    profiles = {}
    for source in sources:
        table = tables.get(source)
        if not isinstance(table, dict):
            raise ValueError(f"{path} is missing the {source} acceptance table")
        candidates = [None]
        for width in verification_lengths[1:]:
            draft = str(width - 1)
            if draft not in table:
                raise ValueError(f"{path} is missing {source} acceptance for draft length {draft}")
            candidates.append(SpeculativeDecoding(width, table[draft]))
        profiles[source] = tuple(candidates)
    return profiles


def run_speculative_decoding(output_dir: Path, *, sequential_only: bool = False) -> int:
    """Write matched SD estimates using the study's system scheduling policy."""
    sweep = load_orchestration_sweep()
    matrix = sweep.workload
    sequential_system = load_inference_system(SEQUENTIAL_SYSTEM_PATH)
    if sequential_system.prefill_decode_scheduling != "sequential":
        raise ValueError(f"{SEQUENTIAL_SYSTEM_PATH} requires prefill-decode-scheduling: sequential")
    overlapped_system = None if sequential_only else load_inference_system(OVERLAPPED_SYSTEM_PATH)
    if overlapped_system is not None and overlapped_system.prefill_decode_scheduling != "overlapped":
        raise ValueError(f"{OVERLAPPED_SYSTEM_PATH} requires prefill-decode-scheduling: overlapped")
    report_system = overlapped_system or sequential_system
    report_system_path = SEQUENTIAL_SYSTEM_PATH if sequential_only else OVERLAPPED_SYSTEM_PATH
    pimlet = sequential_system.hardware["pimlet"]
    config = pimlet.config
    if not isinstance(config, PimletConfig) or config.topology.device_capacity is None:
        raise ValueError("Speculative decoding study requires a PIMLET profile with DRAM capacity")
    available_bits = config.topology.device_capacity.bits * pimlet.num_devices
    rows = []
    for model_id, model_path in matrix.models.items():
        model = load_model_config(model_path)
        profiles = _acceptance_profiles(
            sweep.acceptance_tables[model_id], sweep.acceptance_sources, sweep.verification_lengths,
        )
        for workload_id, (prompt, generation) in matrix.workloads.items():
            for batch in matrix.batch_sizes:
                workload = DecodeWorkload(batch, prompt, generation)
                reference = evaluate_system_inference(model, workload, sequential_system)
                overlapped_reference = (
                    evaluate_system_inference(model, workload, overlapped_system)
                    if overlapped_system is not None else None
                )
                required_bits = estimate_memory_capacity(model, workload).all_layers.total.bits
                for source, candidates in profiles.items():
                    for width, speculative in zip(sweep.verification_lengths, candidates, strict=True):
                        sequential = reference if speculative is None else evaluate_system_inference(
                            model, workload, sequential_system, speculative=speculative,
                        )
                        estimate = sequential
                        if overlapped_system is not None:
                            assert overlapped_reference is not None
                            estimate = overlapped_reference if speculative is None else evaluate_system_inference(
                                model, workload, overlapped_system, speculative=speculative,
                            )
                        report_path = (
                            Path("cases") / model_id / workload_id / f"batch-{batch}" / source
                            / f"verification-{width}" / "inference_report.json"
                        )
                        report = build_inference_report(
                            model, workload, estimate, model_config_path=model_path,
                            system_config_path=report_system_path, include_softmax=report_system.include_softmax,
                        )
                        row = {
                            "model": model_id, "workload": workload_id, "batch_size": batch,
                            "input_seq_len": prompt, "max_gen_len": generation, "acceptance_source": source,
                            "verification_length": width, "draft_length": width - 1,
                            "acceptance_length": None if speculative is None else speculative.acceptance_length,
                            "num_verification_rounds": estimate.decode.num_decode_steps,
                            "representative_context": estimate.decode.representative_context,
                            "prefill_latency_ns": estimate.prefill.latency_ns,
                            "decode_latency_ns": estimate.decode.latency_total,
                            "total_latency_ns": estimate.latency_total,
                            "total_energy_mj": estimate.energy_total,
                            "reference_latency_ns": reference.latency_total,
                            "required_capacity_bits": required_bits,
                            "available_pimlet_pool_bits": available_bits,
                            "fits_pimlet_pool": required_bits <= available_bits,
                            "report_path": report_path.as_posix(),
                        }
                        scheduling = estimate.scheduling
                        sequential_scheduling = sequential.scheduling
                        baseline = reference.scheduling
                        assert scheduling is not None and sequential_scheduling is not None and baseline is not None
                        sequential_throughput = sequential_scheduling.sequential.throughput_batches_per_s
                        reference_throughput = baseline.sequential.throughput_batches_per_s
                        row["sequential_system_config_path"] = SEQUENTIAL_SYSTEM_PATH.as_posix()
                        row["sequential_throughput_batches_per_s"] = sequential_throughput
                        row["sd_throughput_gain"] = sequential_throughput / reference_throughput
                        if scheduling.overlapped is not None:
                            assert scheduling.bandwidth_orchestration is not None
                            row["overlapped_system_config_path"] = OVERLAPPED_SYSTEM_PATH.as_posix()
                            row.update(asdict(scheduling.bandwidth_orchestration))
                            overlapped_throughput = scheduling.overlapped.throughput_batches_per_s
                            row["overlapped_throughput_batches_per_s"] = overlapped_throughput
                            row["bw_throughput_gain"] = overlapped_throughput / sequential_throughput
                            row["combined_throughput_gain"] = overlapped_throughput / reference_throughput
                        report["speculative_study"] = row
                        write_inference_report(output_dir / report_path, report)
                        rows.append(row)

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(output_dir / "cases.csv", stream.getvalue())
    return len(rows)
