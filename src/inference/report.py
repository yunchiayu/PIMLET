"""Serialize inference estimates for single requests and artifact evaluations."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from hbm_pim.attention import HbmPimAttentionPerformance
from hbm_pim.duplex import DuplexAttentionEstimate, DuplexEstimate, DuplexSegmentedGemmEstimate
from hbm_pim.gemm import HbmPimGemmPerformance, HbmPimSegmentedGemmPerformance
from pimlet.pimlet_attention import AttentionPerformance
from pimlet.pimlet_gemm import GemmPerformance, SegmentedGemmPerformance
from workload.model import ModelSpec, MoeModelSpec
from workload.workload import DecodeWorkload
from xpu.xpu_roofline import (
    XpuDecodeAttentionEstimate, XpuFusedAttentionPerformance, XpuGemmPerformance,
    XpuMoePrefillEstimate, XpuSegmentedGemmPerformance,
)

from .hardware import MoePrefillPlacementDetail
from .inference_profiler import DecodeOperationPlacement, InferenceEstimate, MoeDecodeRunEstimate
from .system_config import PrefillPlacementDetail


def _matmul_report(
    op: GemmPerformance | HbmPimGemmPerformance | DuplexEstimate | XpuGemmPerformance | XpuFusedAttentionPerformance,
    device: str,
) -> dict:
    return {
        "operation": op.operation.name,
        "selected_device": device,
        "total_latency": op.latency.total,
        "total_energy": op.energy.total,
        "latency_breakdown": asdict(op.latency),
        "energy_breakdown": asdict(op.energy),
    }


def _placement_report(item: DecodeOperationPlacement) -> dict:
    return {
        "operation": item.operation,
        "selected_device": item.selected.device,
        "candidates": {
            candidate.device: {
                "total_latency": candidate.cost.latency_ns,
                "total_energy": candidate.cost.energy_mj,
            }
            for candidate in item.candidates
        },
        "unavailable": dict(item.unavailable),
    }


def _moe_operation_placement_report(item: DecodeOperationPlacement) -> dict:
    result = _placement_report(item)
    cost = item.selected.cost
    device = item.selected.device
    detail = cost.detail
    result["total_latency"] = cost.latency_ns
    result["total_energy"] = cost.energy_mj
    if isinstance(detail, (
        XpuSegmentedGemmPerformance, SegmentedGemmPerformance, HbmPimSegmentedGemmPerformance,
        DuplexSegmentedGemmEstimate,
    )):
        result["segments"] = [
            {
                **_matmul_report(segment, device),
                "shape": {axis: getattr(segment.operation, axis) for axis in ("B", "M", "K", "N")},
            }
            for segment in detail.segments
        ]
    elif isinstance(detail, (XpuDecodeAttentionEstimate, DuplexAttentionEstimate)):
        result["stages"] = [_matmul_report(stage, device) for stage in (detail.qk, detail.sv)]
    elif isinstance(detail, HbmPimAttentionPerformance):
        result["mapping"] = detail.mapping
        result["stages"] = [
            {
                "operation": name,
                "selected_device": device,
                "total_latency": phase.latency.total,
                "total_energy": phase.energy.total,
                "latency_breakdown": asdict(phase.latency),
                "energy_breakdown": asdict(phase.energy),
            }
            for name, phase in (("qk", detail.qk), ("sv", detail.sv))
        ]
    elif isinstance(detail, AttentionPerformance):
        result["mapping"] = detail.mapping
        result["buffer_fits"] = detail.buffer_fits
        result["stages"] = [
            {
                "operation": name,
                "selected_device": device,
                "total_latency": stage.latency.total,
                "total_energy": stage.energy.total,
                "latency_breakdown": asdict(stage.latency),
                "energy_breakdown": asdict(stage.energy),
            }
            for name, stage in (("qk", detail.qk), ("softmax", detail.softmax), ("sv", detail.sv))
        ]
        result["stages"][1]["exposed_latency"] = detail.softmax.latency.exposed
    return result


def build_inference_report(
    model: ModelSpec | MoeModelSpec, workload: DecodeWorkload, estimate: InferenceEstimate,
    *, model_config_path: Path, system_config_path: Path, include_softmax: bool,
) -> dict:
    decode = estimate.decode
    report = {
        "schema_version": "pimlet.inference_report.v2",
        "metadata": {
            "model": model.name,
            "num_layers": model.num_layers,
            "model_config_path": str(model_config_path),
            "system_config_path": str(system_config_path),
            "batch_size": workload.batch_size,
            "input_seq_len": workload.context_length,
            "max_gen_len": workload.max_gen_len,
            "precision": workload.precision,
            "units": {"latency": "ns", "energy": "mJ"},
            "phase_composition": "sequential_prefill_then_decode",
        },
        "prefill": {
            "total_latency": estimate.prefill.latency_ns,
            "total_energy": estimate.prefill.energy_mj,
        },
        "decode": {
            "mode": "sequential",
            "simulation_mode": "analytic",
            "softmax": "include" if include_softmax else "exclude",
            "num_steps": decode.num_decode_steps,
            "representative_context": decode.representative_context,
            "total_latency": decode.latency_total,
            "total_energy": decode.energy_total,
            "average_step_latency": decode.average_step_latency,
            "average_step_energy": decode.average_step_energy,
        },
        "total": {
            "ttft": estimate.ttft,
            "total_latency": estimate.latency_total,
            "total_energy": estimate.energy_total,
        },
    }
    if estimate.scheduling is not None:
        report["prefill_decode_scheduling"] = asdict(estimate.scheduling)
    if estimate.speculative is not None:
        report["decode"].update(
            mode="speculative",
            verification_length=estimate.speculative.verification_length,
            acceptance_length=estimate.speculative.acceptance_length,
            num_verification_rounds=decode.num_decode_steps,
            logical_decode_tokens=workload.max_gen_len - 1,
            scope="target_verification_only",
        )
    if isinstance(decode, MoeDecodeRunEstimate):
        _add_moe_breakdowns(report, estimate, decode)
    else:
        prefill = cast(PrefillPlacementDetail, estimate.prefill.detail)
        report["prefill"]["per_block_operations"] = [
            _matmul_report(op, device)
            for op, device in zip(prefill.estimate.per_block.operations, prefill.selected_devices, strict=True)
        ]
        report["decode"]["per_block_placements"] = [_placement_report(item) for item in decode.placements]
    return report


def _add_moe_breakdowns(report: dict, estimate: InferenceEstimate, decode: MoeDecodeRunEstimate) -> None:
    prefill = cast(MoePrefillPlacementDetail, estimate.prefill.detail)
    prefill_estimate = cast(XpuMoePrefillEstimate, prefill.estimate)
    report["prefill"]["selected_device"] = prefill.selected_device
    report["prefill"]["layer_groups"] = [
        {
            "name": layer.group.name,
            "num_layers": layer.group.count,
            "per_block_latency": layer.per_block.latency_total,
            "per_block_energy": layer.per_block.energy_total,
            "operations": [_matmul_report(op, prefill.selected_device) for op in layer.per_block.operations],
        }
        for layer in prefill_estimate.layer_groups
    ]
    report["decode"]["selected_device"] = decode.selected_device
    report["decode"]["layer_groups"] = [
        {
            "name": layer.group.name,
            "num_layers": layer.group.count,
            "per_block_latency": layer.latency,
            "per_block_energy": layer.energy,
            "operations": [_moe_operation_placement_report(item) for item in layer.placements],
        }
        for layer in decode.layer_groups
    ]

    capacity = estimate.capacity
    assert capacity is not None
    storage = capacity.model.all_layers
    report["capacity"] = {
        "max_seq_length": capacity.model.max_seq_length,
        "weight_bytes": storage.weights.bytes,
        "kv_cache_bytes": storage.kv_cache.bytes,
        "required_bytes": storage.total.bytes,
        "device_bytes": capacity.device.bytes if capacity.device is not None else None,
        "fits_device_capacity": capacity.fits_device_capacity,
    }


def write_inference_report(path: Path, report: dict) -> None:
    write_text_atomic(path, json.dumps(report, indent=2, allow_nan=False) + "\n")


def write_text_atomic(path: Path, payload: str) -> None:
    """Replace a report only after its complete text has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        # A sibling file keeps the final replacement on the same filesystem.
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
