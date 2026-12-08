"""Load device profiles and bind them to the inference evaluation interfaces."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import sqrt
from pathlib import Path
from types import MappingProxyType

import yaml

from gddr_pim.attention import evaluate_gddr_pim_attention_performance
from gddr_pim.config import GddrPimConfig, load_aim_config, load_h2llm_config
from gddr_pim.gemm import evaluate_gddr_pim_gemm_performance
from hbm_pim.attention import evaluate_hbm_pim_attention_performance
from hbm_pim.config import HbmPimConfig, load_hbm_pim_config
from hbm_pim.duplex import (
    DuplexConfig, estimate_duplex_operation, evaluate_duplex_attention, evaluate_duplex_segmented_gemm,
    load_duplex_config,
)
from hbm_pim.gemm import evaluate_hbm_pim_gemm_performance, evaluate_hbm_pim_segmented_gemm
from pimlet.pimlet_attention import AttentionCapacityError, evaluate_attention_performance
from pimlet.pimlet_config import PimletConfig, load_pimlet_config
from pimlet.pimlet_gemm import evaluate_gemm_performance, evaluate_segmented_gemm_performance
from workload.capacity import Capacity
from workload.model import ModelSpec, MoeModelSpec
from workload.workload import (
    DecodeAttentionOperations, LayerGemm, MatmulOperation, PrefillWorkload, build_prefill_operations,
)
from xpu.xpu import XpuSpec, load_xpu_config
from xpu.xpu_roofline import (
    XpuPrefillEstimate, XpuPrefillTransformerBlockEstimate, XpuSegmentedGemmPerformance,
    estimate_xpu_decode_attention, estimate_xpu_fused_attention, estimate_xpu_gemm, estimate_xpu_prefill,
)

from .hardware import (
    DecodeBackend, DecodeSystem, KernelCost, KernelUnavailableError, MoePrefillPlacementDetail, PrefillEstimator,
)


@dataclass(frozen=True)
class SystemDevice:
    """A physical profile and the number of identical devices in its system entry."""

    config: XpuSpec | PimletConfig | GddrPimConfig | HbmPimConfig | DuplexConfig
    num_devices: int


@dataclass(frozen=True)
class InferenceSystem:
    """Prefill and decode evaluators bound to one system catalog."""

    prefill: PrefillEstimator
    decode: DecodeSystem
    hardware: Mapping[str, SystemDevice]
    include_softmax: bool
    prefill_decode_scheduling: str = "sequential"


@dataclass(frozen=True)
class PrefillPlacementDetail:
    """Native prefill estimate and selected device IDs in operation order."""

    estimate: XpuPrefillEstimate
    selected_devices: tuple[str, ...]


def load_xpu_prefill_estimator(profile_dir: Path) -> PrefillEstimator:
    """Bind the single-device prefill estimator to an xPU profile directory."""
    return _bind_xpu_prefill(load_xpu_config(profile_dir))


def _bind_xpu_prefill(xpu: XpuSpec) -> PrefillEstimator:
    def prefill(model: ModelSpec | MoeModelSpec, workload: PrefillWorkload) -> KernelCost:
        result = estimate_xpu_prefill(model, workload, xpu)
        return KernelCost(result.latency_total, result.energy_total, result)

    return prefill


def _make_xpu_backend(xpu: XpuSpec, *, gemm_channels: int = 1, attention_channels: int = 1) -> DecodeBackend:
    def estimate_projection(op: MatmulOperation, element_width: int):
        # Use equal-sized shards and the aggregate peak for the padded device workload.
        target = sqrt(gemm_channels * op.N / op.K)
        factors = (
            count for count in range(1, min(gemm_channels, op.N) + 1)
            if gemm_channels % count == 0 and gemm_channels // count <= op.K
        )
        parts_N = min(factors, key=lambda count: abs(count - target), default=1)
        parts_K = gemm_channels // parts_N
        if parts_K > op.K:
            return estimate_xpu_gemm(op, xpu, element_width=element_width)
        K = op.K // parts_K
        N = op.N // parts_N
        # Operand traffic and compute are aggregated from one representative shard.
        shard = replace(op, K=K, N=N)
        peaks = replace(xpu, peak_compute=xpu.peak_compute / gemm_channels,
                        peak_bandwidth=xpu.peak_bandwidth / gemm_channels)
        result = estimate_xpu_gemm(shard, peaks, element_width=element_width)
        return replace(result, operation=op, RD=result.RD * gemm_channels, WR=result.WR * gemm_channels,
                       energy=result.energy.scaled_by(gemm_channels))

    def gemm(op: MatmulOperation, element_width: int) -> KernelCost:
        result = estimate_projection(op, element_width)
        return KernelCost(result.latency.total, result.energy.total, result)

    def attention(ops: DecodeAttentionOperations, element_width: int) -> KernelCost:
        # All channel shards are provisioned for the busiest shard's KV-head count.
        heads = ((ops.qk.B + attention_channels - 1) // attention_channels) * attention_channels
        scheduled = replace(ops, qk=replace(ops.qk, B=heads), sv=replace(ops.sv, B=heads))
        result = estimate_xpu_decode_attention(scheduled, xpu, element_width=element_width)
        result = replace(result, qk=replace(result.qk, operation=ops.qk),
                         sv=replace(result.sv, operation=ops.sv))
        return KernelCost(result.latency_total, result.energy_total, result)

    def segmented_gemm(op: LayerGemm, element_width: int) -> KernelCost:
        result = XpuSegmentedGemmPerformance(op.name, tuple(
            estimate_projection(segment, element_width) for segment in op.segments
        ))
        return KernelCost(result.latency_total, result.energy_total, result)

    return DecodeBackend(gemm=gemm, attention=attention, segmented_gemm=segmented_gemm)


def _make_pimlet_backend(config: PimletConfig, *, include_softmax: bool = True) -> DecodeBackend:
    tp = config.topology.num_channels

    def gemm(op: MatmulOperation, element_width: int) -> KernelCost:
        result = evaluate_gemm_performance(op, config, TP=tp, element_width=element_width)
        return KernelCost(result.latency.total, result.energy.total, result)

    def attention(ops: DecodeAttentionOperations, element_width: int) -> KernelCost:
        try:
            result = evaluate_attention_performance(
                ops, config, TP=tp, element_width=element_width, include_softmax=include_softmax,
            )
        except AttentionCapacityError as error:
            raise KernelUnavailableError(str(error)) from error
        return KernelCost(result.latency_total, result.energy.total, result)

    def segmented_gemm(op: LayerGemm, element_width: int) -> KernelCost:
        result = evaluate_segmented_gemm_performance(op, config, TP=tp, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    coeff = config.energy
    has_simd = None not in (coeff.simd_MUL, coeff.simd_ADD, coeff.simd_DIV,
                            coeff.simd_EXP, coeff.simd_COMP)
    return DecodeBackend(gemm=gemm, attention=attention if has_simd else None, segmented_gemm=segmented_gemm)


def _make_gddr_pim_backend(config: GddrPimConfig) -> DecodeBackend:
    def gemm(op: MatmulOperation, element_width: int) -> KernelCost:
        result = evaluate_gddr_pim_gemm_performance(op, config, element_width=element_width)
        return KernelCost(result.latency.total, result.energy.total, result)

    def attention(ops: DecodeAttentionOperations, element_width: int) -> KernelCost:
        result = evaluate_gddr_pim_attention_performance(ops, config, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    return DecodeBackend(gemm=gemm, attention=attention, supports_moe_attention=False)


def _make_hbm_pim_backend(config: HbmPimConfig) -> DecodeBackend:
    tp = config.topology.num_stacks

    def gemm(op: MatmulOperation, element_width: int) -> KernelCost:
        result = evaluate_hbm_pim_gemm_performance(op, config, TP=tp, element_width=element_width)
        return KernelCost(result.latency.total, result.energy.total, result)

    def attention(ops: DecodeAttentionOperations, element_width: int) -> KernelCost:
        result = evaluate_hbm_pim_attention_performance(ops, config, TP=tp, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    def segmented_gemm(op: LayerGemm, element_width: int) -> KernelCost:
        result = evaluate_hbm_pim_segmented_gemm(op, config, TP=tp, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    return DecodeBackend(
        gemm=gemm if config.kernel_role != "attention" else None,
        attention=attention if config.kernel_role != "gemm" else None,
        segmented_gemm=segmented_gemm if config.kernel_role != "attention" else None,
    )


def _make_duplex_backend(config: DuplexConfig) -> DecodeBackend:
    def gemm(op: MatmulOperation, element_width: int) -> KernelCost:
        result = estimate_duplex_operation(op, config, element_width=element_width)
        return KernelCost(result.latency.total, result.energy.total, result)

    def attention(ops: DecodeAttentionOperations, element_width: int) -> KernelCost:
        result = evaluate_duplex_attention(ops, config, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    def segmented_gemm(op: LayerGemm, element_width: int) -> KernelCost:
        result = evaluate_duplex_segmented_gemm(op, config, element_width=element_width)
        return KernelCost(result.latency_total, result.energy_total, result)

    return DecodeBackend(gemm=gemm, attention=attention, segmented_gemm=segmented_gemm)


def _read_system(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError("System YAML must contain a mapping")
    return document


def _require_keys(value: object, keys: set[str], section: str) -> dict:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"{section} must define {', '.join(sorted(keys))}")
    return value


def _read_system_policy(document: dict) -> tuple[dict, bool, str]:
    _require_keys(document, {"hardware", "mapping", "workload", "scheduling"}, "System YAML")
    mapping = _require_keys(document["mapping"], {"prefill", "decode"}, "mapping")
    for phase, roles in mapping.items():
        _require_keys(roles, {"gemm", "attention"}, f"mapping.{phase}")

    workload = _require_keys(document["workload"], {"decode"}, "workload")
    decode = _require_keys(workload["decode"], {"softmax"}, "workload.decode")
    softmax = decode["softmax"]
    if softmax not in ("include", "exclude"):
        raise ValueError("workload.decode.softmax must be 'include' or 'exclude'")

    scheduling = _require_keys(
        document["scheduling"],
        {"prefill-decode-scheduling", "channel-parallelism", "device-parallelism"},
        "scheduling",
    )
    policy = scheduling["prefill-decode-scheduling"]
    if policy not in ("sequential", "overlapped"):
        raise ValueError("scheduling.prefill-decode-scheduling must be 'sequential' or 'overlapped'")
    channel = _require_keys(
        scheduling["channel-parallelism"], {"pipeline_parallelism"}, "scheduling.channel-parallelism",
    )
    device = _require_keys(
        scheduling["device-parallelism"], {"tensor_parallelism"}, "scheduling.device-parallelism",
    )
    if type(channel["pipeline_parallelism"]) is not int or channel["pipeline_parallelism"] != 1:
        raise ValueError("scheduling.channel-parallelism.pipeline_parallelism must be 1")
    if type(device["tensor_parallelism"]) is not int or device["tensor_parallelism"] != 1:
        raise ValueError("scheduling.device-parallelism.tensor_parallelism must be 1")
    return mapping, softmax == "include", policy


def _load_hardware(
    path: Path, entries: object, *, default_num_devices: int | None = None,
) -> dict[str, SystemDevice]:
    if not isinstance(entries, dict):
        raise ValueError("hardware must contain a mapping of device profiles")

    hardware = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Hardware IDs must be nonblank strings")
        if not isinstance(entry, dict):
            raise ValueError(f"Device {name!r} must specify a hardware profile")
        if "variant" in entry:
            raise ValueError(f"Device {name!r} must use a device profile and overrides instead of variant")
        kind = entry.get("kind")
        profile = entry.get("profile")
        if not isinstance(profile, str) or not profile.strip():
            raise ValueError(f"Device {name!r} requires a profile path")
        num_devices = entry.get("num-device", default_num_devices)
        if type(num_devices) is not int or num_devices <= 0:
            raise ValueError(f"Device {name!r} num-device must be a positive integer")

        profile_path = path.parent / profile
        fields = {"kind", "profile", "num-device"}
        if kind == "xpu" and entry.keys() <= fields:
            config = load_xpu_config(profile_path)
        elif kind == "pimlet" and entry.keys() <= fields | {"overrides"}:
            config = load_pimlet_config(profile_path, overrides=entry.get("overrides"))
        elif kind == "aim" and entry.keys() <= fields:
            config = load_aim_config(profile_path)
        elif kind == "h2llm" and entry.keys() <= fields:
            config = load_h2llm_config(profile_path)
        elif kind in ("attacc", "hbm_pim") and entry.keys() <= fields:
            config = load_hbm_pim_config(profile_path)
        elif kind == "duplex" and entry.keys() <= fields:
            config = load_duplex_config(profile_path)
        else:
            raise ValueError(f"Unsupported kind or profile fields for device {name!r}")
        hardware[name] = SystemDevice(config, num_devices)

    return hardware


def _decode_channel_count(hardware: Mapping[str, SystemDevice], candidates: object) -> int:
    if isinstance(candidates, (list, tuple)):
        for name in candidates:
            if not isinstance(name, str) or name not in hardware:
                continue  # The decode system validates candidate IDs.
            config = hardware[name].config
            if isinstance(config, (PimletConfig, GddrPimConfig)):
                return config.topology.num_channels
            if isinstance(config, HbmPimConfig):
                return config.topology.num_stacks
            if isinstance(config, DuplexConfig):
                return config.num_stacks
    return 1


def _make_decode_system(
    hardware: Mapping[str, SystemDevice], roles: dict, *, include_softmax: bool,
) -> DecodeSystem:
    backends = {}
    gemm_channels = _decode_channel_count(hardware, roles["gemm"])
    attention_channels = _decode_channel_count(hardware, roles["attention"])
    for name, device in hardware.items():
        if isinstance(device.config, XpuSpec):
            backends[name] = _make_xpu_backend(
                device.config, gemm_channels=gemm_channels, attention_channels=attention_channels,
            )
        elif isinstance(device.config, GddrPimConfig):
            backends[name] = _make_gddr_pim_backend(device.config)
        elif isinstance(device.config, HbmPimConfig):
            backends[name] = _make_hbm_pim_backend(device.config)
        elif isinstance(device.config, DuplexConfig):
            backends[name] = _make_duplex_backend(device.config)
        else:
            backends[name] = _make_pimlet_backend(device.config, include_softmax=include_softmax)
    return DecodeSystem(backends, roles["gemm"], roles["attention"])


def _prefill_candidates(
    hardware: Mapping[str, SystemDevice], names: object, role: str,
) -> tuple[tuple[str, XpuSpec], ...]:
    field = f"mapping.prefill.{role}"
    if not isinstance(names, list) or not names:
        raise ValueError(f"{field} requires one or more eligible devices")
    candidates = {}
    for name in names:
        if not isinstance(name, str) or name not in hardware:
            raise ValueError(f"{field} references unknown device {name!r}")
        if name in candidates:
            raise ValueError(f"{field} contains duplicate device IDs")
        profile = hardware[name].config
        if not isinstance(profile, XpuSpec):
            raise ValueError(f"Device {name!r} does not support prefill {role}")
        candidates[name] = profile
    return tuple(candidates.items())


def _make_prefill_estimator(
    hardware: Mapping[str, SystemDevice], roles: dict,
) -> PrefillEstimator:
    gemm = _prefill_candidates(hardware, roles["gemm"], "gemm")
    attention = _prefill_candidates(hardware, roles["attention"], "attention")

    def prefill(model: ModelSpec | MoeModelSpec, workload: PrefillWorkload) -> KernelCost:
        if isinstance(model, MoeModelSpec):
            if len(gemm) != 1 or gemm != attention:
                raise ValueError("MoE prefill requires GEMM and attention to select the same xPU profile")
            (name, xpu), = gemm
            result = estimate_xpu_prefill(model, workload, xpu)
            gib = xpu.memory_capacity_gib
            capacity = Capacity(gib * (1 << 30) * 8) if gib is not None and hardware[name].num_devices == 1 else None
            detail = MoePrefillPlacementDetail(name, result, capacity)
            return KernelCost(result.latency_total, result.energy_total, detail)

        operations = []
        selected_devices = []
        for op in build_prefill_operations(model, workload):
            if isinstance(op, MatmulOperation):
                candidates = (
                    (name, estimate_xpu_gemm(op, xpu, element_width=workload.element_bits))
                    for name, xpu in gemm
                )
            else:
                candidates = (
                    (name, estimate_xpu_fused_attention(op, xpu, element_width=workload.element_bits))
                    for name, xpu in attention
                )
            # min keeps the first configured device when latencies tie.
            name, estimate = min(candidates, key=lambda candidate: candidate[1].latency.total)
            selected_devices.append(name)
            operations.append(estimate)

        per_block = XpuPrefillTransformerBlockEstimate(tuple(operations))
        result = XpuPrefillEstimate(per_block, model.num_layers)
        detail = PrefillPlacementDetail(result, tuple(selected_devices))
        return KernelCost(result.latency_total, result.energy_total, detail)

    return prefill


def _merge_pimlet_topology_overrides(
    entries: object, overrides: Mapping[str, Mapping[str, object]],
) -> dict:
    if not isinstance(entries, dict) or not isinstance(overrides, Mapping):
        raise ValueError("Hardware entries and topology overrides must be mappings")
    merged = entries.copy()
    for name, topology in overrides.items():
        entry = entries.get(name)
        if not isinstance(entry, dict) or entry.get("kind") != "pimlet":
            raise ValueError(f"Topology override target {name!r} must be a PIMLET device")
        previous = entry.get("overrides")
        if previous is None:
            previous = {}
        if (not isinstance(previous, dict) or not isinstance(previous.get("topology", {}), dict)
                or not isinstance(topology, Mapping)):
            raise ValueError(f"PIMLET overrides for {name!r} must be mappings")
        merged[name] = {
            **entry,
            "overrides": {
                **previous,
                "topology": {**previous.get("topology", {}), **topology},
            },
        }
    return merged


def load_inference_system(
    path: Path, *, pimlet_topology_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> InferenceSystem:
    """Bind a system with optional PIMLET topology overrides keyed by hardware ID."""
    path = Path(path)
    document = _read_system(path)
    mapping, include_softmax, policy = _read_system_policy(document)
    entries = document["hardware"]
    if pimlet_topology_overrides is not None:
        entries = _merge_pimlet_topology_overrides(entries, pimlet_topology_overrides)
    hardware = MappingProxyType(_load_hardware(path, entries))
    prefill = _make_prefill_estimator(hardware, mapping["prefill"])
    return InferenceSystem(
        prefill=prefill,
        decode=_make_decode_system(hardware, mapping["decode"], include_softmax=include_softmax),
        hardware=hardware,
        include_softmax=include_softmax,
        prefill_decode_scheduling=policy,
    )


def load_decode_system(path: Path) -> DecodeSystem:
    """Load the decode mapping from a full system YAML or a decode-only YAML."""
    path = Path(path)
    document = _read_system(path)
    if document.keys() == {"hardware", "gemm", "attention"}:
        hardware = _load_hardware(path, document["hardware"], default_num_devices=1)
        return _make_decode_system(hardware, document, include_softmax=True)

    mapping, include_softmax, _ = _read_system_policy(document)
    hardware = _load_hardware(path, document["hardware"])
    return _make_decode_system(hardware, mapping["decode"], include_softmax=include_softmax)
