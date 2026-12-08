"""Compare grouped and ungrouped MoE target decode."""

import csv
from io import StringIO
from itertools import product
from pathlib import Path
from statistics import geometric_mean

from ae.workloads import parse_workload_sweep, profile_paths, read_workload_yaml
from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report, write_text_atomic
from inference.speculative_decoding import SpeculativeDecoding, load_acceptance_table
from inference.system_config import load_inference_system
from pimlet.pimlet_config import PimletConfig
from workload.capacity import estimate_memory_capacity
from workload.model import MoeModelSpec, load_model_config
from workload.workload import DecodeWorkload


CONFIG = Path("config/ae/expert_aware_token_reordering")
WORKLOAD_PATH = CONFIG / "workloads/synthetic.yaml"
SYSTEM_PATH = CONFIG / "systems/pimlet.yaml"
RESULTS = Path("results/ae/fig15")
GROUPING_MODES = ("grouped", "ungrouped")


def _verification_profiles(
    path: Path, source: str, widths: tuple[int, ...],
) -> dict[int, SpeculativeDecoding | None]:
    table = load_acceptance_table(path).get(source)
    if not isinstance(table, dict):
        raise ValueError(f"{path} is missing the {source} acceptance table")
    profiles = {1: None}
    for width in widths:
        draft = str(width - 1)
        if draft not in table:
            raise ValueError(f"{path} is missing {source} acceptance for draft length {draft}")
        profiles[width] = SpeculativeDecoding(width, table[draft])
    return profiles


def _write_csv(path: Path, rows: list[dict]) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, stream.getvalue())


def run_expert_aware_token_reordering(output_dir: Path) -> tuple[int, list[dict]]:
    """Write paired estimates and return the pointwise geometric means."""
    raw = read_workload_yaml(WORKLOAD_PATH, set())
    sweep = parse_workload_sweep(raw, WORKLOAD_PATH)
    decode = raw["decode"]
    if (not isinstance(decode, dict) or decode.keys() != {"sequential", "speculative", "expert_token_grouping"}
            or decode["sequential"] != {"verification_length": 1}
            or decode["expert_token_grouping"] != list(GROUPING_MODES)):
        raise ValueError("Figure 15 requires a sequential V=1 reference and grouped/ungrouped decode")
    speculative = decode["speculative"]
    if not isinstance(speculative, dict) or speculative.keys() != {
        "verification_lengths", "acceptance_source", "acceptance_tables",
    }:
        raise ValueError("Figure 15 speculative decode requires verification_lengths, acceptance_source, and acceptance_tables")
    widths = speculative["verification_lengths"]
    if (not isinstance(widths, list) or not widths
            or any(type(width) is not int or width < 2 for width in widths)
            or widths != sorted(set(widths))):
        raise ValueError("Speculative verification lengths must be unique increasing integers of at least two")
    source = speculative["acceptance_source"]
    if not isinstance(source, str) or not source:
        raise ValueError("acceptance_source must be a model acceptance table key")
    tables = profile_paths(speculative["acceptance_tables"], "acceptance_tables", WORKLOAD_PATH.parent)
    if tables.keys() != sweep.models.keys():
        raise ValueError("Figure 15 requires an acceptance table for every model")

    system = load_inference_system(SYSTEM_PATH)
    if system.prefill_decode_scheduling != "sequential":
        raise ValueError("Figure 15 requires sequential prefill/decode scheduling")
    pimlet = system.hardware.get("pimlet")
    if pimlet is None or not isinstance(pimlet.config, PimletConfig) or pimlet.config.topology.device_capacity is None:
        raise ValueError("Figure 15 requires a PIMLET system with DRAM capacity")
    available_bits = pimlet.config.topology.device_capacity.bits * pimlet.num_devices
    paired = {}
    for model_id, model_path in sweep.models.items():
        model = load_model_config(model_path)
        if not isinstance(model, MoeModelSpec):
            raise ValueError(f"Figure 15 requires a MoE model: {model_path}")
        profiles = _verification_profiles(tables[model_id], source, tuple(widths))
        for workload_id, (prompt, generation) in sweep.workloads.items():
            for batch_size in sweep.batch_sizes:
                request = DecodeWorkload(batch_size, prompt, generation)
                required_bits = estimate_memory_capacity(model, request).all_layers.total.bits
                for width, spec in profiles.items():
                    key = (workload_id, batch_size, width, model_id)
                    row = {
                        "model": model_id, "workload": workload_id, "batch_size": batch_size,
                        "input_seq_len": prompt, "max_gen_len": generation, "verification_length": width,
                        "acceptance_source": None if spec is None else source,
                        "acceptance_length": None if spec is None else spec.acceptance_length,
                        "required_capacity_bits": required_bits,
                        "available_pimlet_pool_bits": available_bits,
                        "fits_pimlet_pool": required_bits <= available_bits,
                    }
                    cost = {}
                    for grouping in GROUPING_MODES:
                        estimate = evaluate_system_inference(
                            model, request, system, speculative=spec, expert_token_grouping=grouping,
                        )
                        cost[grouping] = estimate
                        relative_path = (
                            Path("cases") / model_id / workload_id / f"batch-{batch_size}"
                            / f"verification-{width}" / grouping / "inference_report.json"
                        )
                        report = build_inference_report(
                            model, request, estimate, model_config_path=model_path,
                            system_config_path=SYSTEM_PATH, include_softmax=system.include_softmax,
                        )
                        report["metadata"]["workload_config_path"] = WORKLOAD_PATH.as_posix()
                        report["decode"]["expert_token_grouping"] = grouping
                        if spec is not None:
                            report["decode"]["acceptance_source"] = source
                            report["decode"]["acceptance_table_path"] = tables[model_id].as_posix()
                        write_inference_report(output_dir / relative_path, report)
                        row.update({
                            f"{grouping}_prefill_latency_ns": estimate.prefill.latency_ns,
                            f"{grouping}_prefill_energy_mj": estimate.prefill.energy_mj,
                            f"{grouping}_decode_latency_ns": estimate.decode.latency_total,
                            f"{grouping}_decode_energy_mj": estimate.decode.energy_total,
                            f"{grouping}_e2e_latency_ns": estimate.latency_total,
                            f"{grouping}_e2e_energy_mj": estimate.energy_total,
                            f"{grouping}_verification_rounds": estimate.decode.num_decode_steps,
                            f"{grouping}_representative_context": estimate.decode.representative_context,
                            f"{grouping}_report_path": relative_path.as_posix(),
                        })

                    grouped, ungrouped = (cost[mode] for mode in GROUPING_MODES)
                    row["latency_speedup"] = ungrouped.latency_total / grouped.latency_total
                    row["energy_efficiency_gain"] = ungrouped.energy_total / grouped.energy_total
                    if key in paired:
                        raise ValueError(f"Duplicate Figure 15 point: {key}")
                    paired[key] = row

    figure_rows = []
    points = product(sweep.workloads, sweep.batch_sizes, (1, *widths))
    for workload_id, batch_size, width in points:
        point = (workload_id, batch_size, width)
        model_rows = [paired.get((*point, model_id)) for model_id in sweep.models]
        if any(row is None for row in model_rows):
            raise ValueError(f"Missing Figure 15 model pair at {point}")
        figure_rows.append({
            "workload": workload_id, "batch_size": batch_size, "verification_length": width,
            "latency_speedup": geometric_mean(row["latency_speedup"] for row in model_rows),
            "energy_efficiency_gain": geometric_mean(row["energy_efficiency_gain"] for row in model_rows),
        })

    _write_csv(output_dir / "cases.csv", list(paired.values()))
    _write_csv(output_dir / "figure_data.csv", figure_rows)
    return len(paired), figure_rows
