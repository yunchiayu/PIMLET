"""Evaluate each resolved DSE design on the shared sequential workload matrix."""

from dataclasses import asdict
import json
from pathlib import Path

from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report
from inference.system_config import load_inference_system
from pimlet.cost import estimate_pimlet_cost
from pimlet.pimlet_config import PimletConfig
from workload.capacity import estimate_memory_capacity
from workload.model import load_model_config
from workload.workload import DecodeWorkload

from .calc import DseCase, DseDesignMetrics, write_dse_tables
from .config import DseAxis, DseStudy


SMOKE_REQUEST = ("qwen-3-32b", 4, "LISO")


def _lookup_thermal(
    table: dict, config: PimletConfig, macs_per_gemm: int,
    *, global_buffer_bits: int, local_weight_buffer_bits_per_gemm: int,
) -> tuple[str, float | None, float | None]:
    topology = config.topology
    # The table varies GDL and MACs at four PIMLETs/channel and the reference SRAM sizes.
    bits_per_kib = 8 * 1024
    reference_weight_bits_per_gemm = 64 * topology.banks_per_pu * bits_per_kib
    if (topology.pimlets_per_channel != 4 or topology.banks_per_pimlet != 16
            or global_buffer_bits != 512 * bits_per_kib
            or local_weight_buffer_bits_per_gemm != reference_weight_bits_per_gemm):
        return "unknown", None, None
    partition = {1: "PimletA", 2: "PimletB"}.get(topology.banks_per_pu)
    process = {"7nm": "7", "10nm": "10", "14nm": "14"}.get(config.logic_process)
    entry = (
        table.get(partition, {}).get(process, {})
        .get(str(topology.internal_io_width), {}).get(str(macs_per_gemm))
    )
    if entry is None:
        return "unknown", None, None
    if not isinstance(entry, dict) or type(entry.get("result")) is not bool:
        raise ValueError("Thermal lookup measurement requires a boolean result")
    return (
        "pass" if entry["result"] else "fail",
        entry["max_logic_temp_C"],
        entry["max_mem_temp_C"],
    )


def run_dse_axis(study: DseStudy, axis: DseAxis, output_dir: Path, *, smoke: bool = False) -> int:
    """Write inference reports and matched metric tables for one sweep."""
    matrix = study.matrix
    request_keys = tuple(
        (model_id, batch_size, workload_id)
        for model_id in matrix.models
        for batch_size in matrix.batch_sizes
        for workload_id in matrix.workloads
    )
    if smoke:
        if SMOKE_REQUEST not in request_keys:
            raise ValueError(f"DSE workload matrix is missing the smoke request {SMOKE_REQUEST}")
        request_keys = (SMOKE_REQUEST,)

    model_ids = dict.fromkeys(model_id for model_id, _, _ in request_keys)
    models = {model_id: load_model_config(matrix.models[model_id]) for model_id in model_ids}
    workloads = {
        key: DecodeWorkload(key[1], *matrix.workloads[key[2]]) for key in request_keys
    }
    required_bits = {
        key: estimate_memory_capacity(models[key[0]], workload).all_layers.total.bits
        for key, workload in workloads.items()
    }
    thermal_table = json.loads(study.thermal_lookup.read_text(encoding="utf-8"))
    if not isinstance(thermal_table, dict):
        raise ValueError("Thermal lookup must contain a mapping")

    system_paths = {model: study.systems_by_model.get(model, study.system_path) for model in model_ids}
    profile_paths = dict.fromkeys((study.system_path, *system_paths.values()))
    cases = []
    for design in axis.designs:
        systems = {
            path: load_inference_system(path, pimlet_topology_overrides={study.hardware_id: design.topology})
            for path in profile_paths
        }
        hardware = systems[study.system_path].hardware
        if any(system.hardware != hardware for system in systems.values()):
            raise ValueError("DSE systems_by_model must share the default system hardware")
        device = hardware[study.hardware_id]
        config = device.config
        if not isinstance(config, PimletConfig):
            raise ValueError(f"DSE hardware {study.hardware_id!r} must be a PIMLET device")
        topology = config.topology
        cost = estimate_pimlet_cost(config, num_devices=device.num_devices)
        device_capacity = topology.device_capacity
        available_bits = None if device_capacity is None else device_capacity.bits * device.num_devices
        # The hardware cost profiles and study workloads use FP16.
        macs_per_gemm = topology.num_gemm_rows * (topology.internal_io_width // 16)
        global_buffer_bits = (
            topology.input_global_buffer_rows + topology.output_global_buffer_rows
        ) * topology.row_buffer_size
        # Each bank attached to the GEMM unit has two weight-buffer slots.
        local_weight_buffer_bits_per_gemm = (
            2 * topology.banks_per_pu * topology.weight_local_buffer_rows * topology.row_buffer_size
        )
        thermal_status, logic_temp, mem_temp = _lookup_thermal(
            thermal_table, config, macs_per_gemm, global_buffer_bits=global_buffer_bits,
            local_weight_buffer_bits_per_gemm=local_weight_buffer_bits_per_gemm,
        )
        metadata = DseDesignMetrics(
            design_id=design.id, design_value=design.value, num_devices=device.num_devices,
            num_channels=topology.num_channels, num_pimlets_per_channel=topology.pimlets_per_channel,
            num_banks_per_pu=topology.banks_per_pu, gdl_bits=topology.internal_io_width,
            macs_per_gemm=macs_per_gemm, logic_process=config.logic_process,
            global_buffer_bits=global_buffer_bits, local_weight_buffer_bits_per_gemm=local_weight_buffer_bits_per_gemm,
            available_capacity_bits=available_bits, **asdict(cost),
            thermal_status=thermal_status, max_logic_temp_C=logic_temp, max_mem_temp_C=mem_temp,
        )
        for key, workload in workloads.items():
            model_id, batch_size, workload_id = key
            model = models[model_id]
            system_path = system_paths[model_id]
            system = systems[system_path]
            fits = None if available_bits is None else required_bits[key] <= available_bits
            report_path = (
                Path("cases") / model_id / f"batch-{batch_size}" / workload_id / design.id / "inference_report.json"
            )
            try:
                estimate = evaluate_system_inference(model, workload, system)
                report = build_inference_report(
                    model, workload, estimate, model_config_path=matrix.models[model_id],
                    system_config_path=system_path, include_softmax=system.include_softmax,
                )
                report["dse"] = {
                    "axis": axis.id, "reference": axis.reference, "workload": workload_id,
                    "topology_overrides": design.topology, "required_capacity_bits": required_bits[key],
                    "fits_pimlet_pool": fits, **asdict(metadata),
                }
                write_inference_report(output_dir / report_path, report)
            except (OSError, ValueError) as error:
                raise ValueError(f"DSE case {(*key, design.id)} failed: {error}") from error

            cases.append(DseCase(
                model=model_id, batch_size=batch_size, workload=workload_id,
                input_seq_len=workload.context_length, max_gen_len=workload.max_gen_len,
                representative_context=estimate.decode.representative_context,
                num_decode_steps=estimate.decode.num_decode_steps,
                prefill_latency_ns=estimate.prefill.latency_ns, decode_latency_ns=estimate.decode.latency_total,
                total_latency_ns=estimate.latency_total, prefill_energy_mj=estimate.prefill.energy_mj,
                decode_energy_mj=estimate.decode.energy_total, total_energy_mj=estimate.energy_total,
                required_capacity_bits=required_bits[key], fits_pimlet_pool=fits,
                report_path=report_path.as_posix(), design=metadata,
            ))

    write_dse_tables(output_dir, cases, requests=request_keys, axis=axis)
    return len(cases)
