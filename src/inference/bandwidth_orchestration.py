"""Estimate steady-state overlap between xPU prefill and PIMLET decode."""

from dataclasses import dataclass

from pimlet.pimlet_attention import AttentionMatmulLatency, AttentionPerformance
from pimlet.pimlet_config import PimletConfig
from pimlet.pimlet_gemm import GemmLatency, GemmPerformance, SegmentedGemmPerformance
from xpu.xpu import XpuSpec

from .hardware import MoePrefillPlacementDetail
from .inference_profiler import DecodeOperationPlacement, DecodePlacementEstimate, InferenceEstimate
from .system_config import InferenceSystem, PrefillPlacementDetail


@dataclass(frozen=True)
class BandwidthOrchestration:
    """Bandwidth in GB/s, time in ns, and data in bytes."""

    prefill_required_bandwidth_gb_s: float
    decode_pimlet_accessible_ns: float
    decode_accessible_bytes: float
    decode_average_bandwidth_gb_s: float
    prefill_progress_rate: float
    hidden_prefill_ns: float
    prefill_start_ns: float
    prefill_active_ns: float
    steady_state_interval_ns: float


@dataclass(frozen=True)
class BatchSchedule:
    """One policy's steady-state interval, throughput, and modeled batch energy."""

    batch_interval_ns: float
    throughput_batches_per_s: float
    energy_per_batch_mj: float


@dataclass(frozen=True)
class PrefillDecodeSchedule:
    """Isolated request latency and comparable steady-state policy results."""

    policy: str
    device_pipeline_parallelism: int
    isolated_e2e_latency_ns: float
    sequential: BatchSchedule
    overlapped: BatchSchedule | None = None
    bandwidth_orchestration: BandwidthOrchestration | None = None


def _decode_layers(estimate: InferenceEstimate) -> tuple[tuple[int, tuple[DecodeOperationPlacement, ...]], ...]:
    decode = estimate.decode
    if isinstance(decode, DecodePlacementEstimate):
        return ((decode.num_layers, decode.placements),)
    return tuple((layer.group.count, layer.placements) for layer in decode.layer_groups)


def estimate_prefill_decode_schedule(estimate: InferenceEstimate, system: InferenceSystem) -> PrefillDecodeSchedule:
    """Report the selected policy and its matched sequential reference."""
    prefill = estimate.prefill.detail
    if isinstance(prefill, PrefillPlacementDetail):
        devices = set(prefill.selected_devices)
    elif isinstance(prefill, MoePrefillPlacementDetail):
        devices = {prefill.selected_device}
    else:
        raise ValueError("Scheduling requires an xPU prefill placement")
    devices.update(op.selected.device for _, ops in _decode_layers(estimate) for op in ops)
    stages = min(system.hardware[device].num_devices for device in devices)
    sequential = BatchSchedule(estimate.latency_total, stages * 1e9 / estimate.latency_total, estimate.energy_total)
    policy = system.prefill_decode_scheduling
    if policy == "sequential":
        return PrefillDecodeSchedule(policy, stages, estimate.latency_total, sequential)

    decode_devices = set(system.decode.gemm) | set(system.decode.attention)
    shared_pimlets = [device for device in decode_devices if isinstance(system.hardware[device].config, PimletConfig)]
    if len(shared_pimlets) != 1:
        raise ValueError("overlapped scheduling requires one PIMLET profile in the decode mapping")
    orchestration = estimate_bandwidth_orchestration(estimate, system, shared_pimlet=shared_pimlets[0])
    interval = orchestration.steady_state_interval_ns
    overlapped = BatchSchedule(interval, stages * 1e9 / interval, estimate.energy_total)
    return PrefillDecodeSchedule(policy, stages, estimate.latency_total, sequential, overlapped, orchestration)


def _local_compute_window(latency: GemmLatency | AttentionMatmulLatency) -> float:
    # Local PU service and PSUM transfers leave the DRAM interface available.
    return max(
        0.0,
        latency.PU_compute_overhead + latency.psum_gemm_to_gb + latency.psum_gb_to_gemm,
    )


def _pimlet_access_window(detail: object) -> float:
    if isinstance(detail, GemmPerformance):
        return _local_compute_window(detail.latency)
    if isinstance(detail, SegmentedGemmPerformance):
        return sum(_local_compute_window(segment.latency) for segment in detail.segments)
    if isinstance(detail, AttentionPerformance):
        channel = detail.critical_channel
        return _local_compute_window(channel.qk.latency) + _local_compute_window(channel.sv.latency)
    raise ValueError("Bandwidth orchestration requires a PIMLET GEMM or attention estimate")


def estimate_bandwidth_orchestration(
    estimate: InferenceEstimate, system: InferenceSystem, *, shared_pimlet: str,
) -> BandwidthOrchestration:
    """Use one shared-memory device's rates with the full-model phase durations."""
    pimlet = system.hardware[shared_pimlet]
    if not isinstance(pimlet.config, PimletConfig):
        raise ValueError("Bandwidth orchestration requires shared PIMLET memory")
    prefill = estimate.prefill.detail
    if isinstance(prefill, PrefillPlacementDetail):
        devices = set(prefill.selected_devices)
        result = prefill.estimate
        memory_ns = result.num_layers * sum(op.latency.memory_time for op in result.per_block.operations)
    elif isinstance(prefill, MoePrefillPlacementDetail):
        devices = {prefill.selected_device}
        memory_ns = sum(
            layer.group.count * sum(op.latency.memory_time for op in layer.per_block.operations)
            for layer in prefill.estimate.layer_groups
        )
    else:
        raise ValueError("Bandwidth orchestration requires an xPU prefill placement")
    if len(devices) != 1:
        raise ValueError("Bandwidth orchestration requires the same xPU for all prefill kernels")
    xpu = system.hardware[devices.pop()]
    if not isinstance(xpu.config, XpuSpec) or xpu.config.memory_type != "gddr" or xpu.num_devices != pimlet.num_devices:
        raise ValueError("Bandwidth orchestration requires one GDDR xPU per PIMLET device")

    prefill_ns = estimate.prefill.latency_ns
    decode = estimate.decode
    decode_ns = decode.latency_total
    per_round_accessible_ns = sum(
        count * _pimlet_access_window(op.selected.cost.detail)
        for count, ops in _decode_layers(estimate) for op in ops if op.selected.device == shared_pimlet
    )
    accessible_ns = decode.num_decode_steps * per_round_accessible_ns
    topology = pimlet.config.topology
    pimlet_peak = topology.num_channels * topology.external_bandwidth / 8  # bits/ns to GB/s.
    accessible_bytes = pimlet_peak * accessible_ns
    prefill_peak = xpu.config.peak_bandwidth * 1e3  # TB/s to GB/s.
    required = prefill_peak * min(1.0, memory_ns / prefill_ns) if prefill_ns else 0.0
    available = accessible_bytes / decode_ns if decode_ns else 0.0
    rate = min(1.0, available / required) if required else 1.0
    hidden_ns = min(prefill_ns, rate * decode_ns)
    tail_ns = prefill_ns - hidden_ns
    start_ns = 0.0 if rate else decode_ns
    active_ns = hidden_ns / rate + tail_ns if rate else tail_ns
    return BandwidthOrchestration(
        prefill_required_bandwidth_gb_s=required,
        decode_pimlet_accessible_ns=accessible_ns,
        decode_accessible_bytes=accessible_bytes,
        decode_average_bandwidth_gb_s=available,
        prefill_progress_rate=rate,
        hidden_prefill_ns=hidden_ns,
        prefill_start_ns=start_ns,
        prefill_active_ns=active_ns,
        steady_state_interval_ns=decode_ns + tail_ns,
    )
