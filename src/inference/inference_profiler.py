"""Sequential inference profiling with fixed decode hardware placement."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

from workload.capacity import Capacity, MoeModelCapacity, estimate_memory_capacity
from workload.model import ModelSpec, MoeModelSpec, TransformerLayerGroup
from workload.workload import (
    DecodeAttentionOperations, DecodeWorkload, LayerGemm, MatmulOperation, PrefillWorkload,
    build_decode_operations, build_moe_decode_operations,
)

from .hardware import DecodeSystem, KernelCost, KernelUnavailableError, MoePrefillPlacementDetail, PrefillEstimator
from .speculative_decoding import SpeculativeDecoding

if TYPE_CHECKING:
    from .bandwidth_orchestration import PrefillDecodeSchedule
    from .system_config import InferenceSystem


@dataclass(frozen=True)
class DecodeCandidate:
    device: str
    cost: KernelCost


@dataclass(frozen=True)
class DecodeOperationPlacement:
    operation: str
    selected: DecodeCandidate
    candidates: tuple[DecodeCandidate, ...]
    unavailable: tuple[tuple[str, str], ...]  # Device ID and failure reason.


@dataclass(frozen=True)
class DecodePlacementEstimate:
    """Fixed placements and modeled costs across a batch's decode run."""

    representative_context: int | None
    num_decode_steps: int
    num_layers: int
    placements: tuple[DecodeOperationPlacement, ...]

    @property
    def average_step_latency(self) -> float:
        per_block = sum(item.selected.cost.latency_ns for item in self.placements)
        return round(self.num_layers * per_block, 2)

    @property
    def average_step_energy(self) -> float:
        per_block = sum(item.selected.cost.energy_mj for item in self.placements)
        return round(self.num_layers * per_block, 2)

    @property
    def latency_total(self) -> float:
        return self.num_decode_steps * self.average_step_latency

    @property
    def energy_total(self) -> float:
        return self.num_decode_steps * self.average_step_energy


@dataclass(frozen=True)
class MoeDecodeLayerPlacement:
    """The selected kernels for one representative transformer block."""

    group: TransformerLayerGroup
    placements: tuple[DecodeOperationPlacement, ...]

    @property
    def latency(self) -> float:
        return sum(item.selected.cost.latency_ns for item in self.placements)

    @property
    def energy(self) -> float:
        return sum(item.selected.cost.energy_mj for item in self.placements)


@dataclass(frozen=True)
class MoeDecodeRunEstimate:
    """Fixed decode placements across the model's layer groups."""

    representative_context: int | None
    num_decode_steps: int
    layer_groups: tuple[MoeDecodeLayerPlacement, ...]

    @property
    def selected_device(self) -> str | None:
        devices = {item.selected.device for layer in self.layer_groups for item in layer.placements}
        return next(iter(devices)) if len(devices) == 1 else None

    @property
    def average_step_latency(self) -> float:
        return round(sum(layer.group.count * layer.latency for layer in self.layer_groups), 2)

    @property
    def average_step_energy(self) -> float:
        return round(sum(layer.group.count * layer.energy for layer in self.layer_groups), 2)

    @property
    def latency_total(self) -> float:
        return self.num_decode_steps * self.average_step_latency

    @property
    def energy_total(self) -> float:
        return self.num_decode_steps * self.average_step_energy


@dataclass(frozen=True)
class MoeInferenceCapacity:
    """Resident storage and available capacity for a single-device request."""

    model: MoeModelCapacity
    device: Capacity | None

    @property
    def fits_device_capacity(self) -> bool | None:
        if self.device is None:
            return None
        return self.model.all_layers.total.bits <= self.device.bits


@dataclass(frozen=True)
class InferenceEstimate:
    """Prefill and decode costs for one batch, in ns and mJ."""

    prefill: KernelCost
    decode: DecodePlacementEstimate | MoeDecodeRunEstimate
    capacity: MoeInferenceCapacity | None = None
    speculative: SpeculativeDecoding | None = None
    scheduling: PrefillDecodeSchedule | None = None

    @property
    def ttft(self) -> float:
        """Modeled time to first token in ns."""
        return self.prefill.latency_ns

    @property
    def latency_total(self) -> float:
        return self.prefill.latency_ns + self.decode.latency_total

    @property
    def energy_total(self) -> float:
        return self.prefill.energy_mj + self.decode.energy_total


def _representative_context(first_context: int, num_decode_steps: int) -> int | None:
    """Return the decode midpoint rounded up to an integer context."""
    if num_decode_steps == 0:
        return None
    return first_context + num_decode_steps // 2


_Operation = TypeVar("_Operation", MatmulOperation, LayerGemm, DecodeAttentionOperations)


def _place_operation(
    name: str,
    evaluators: tuple[tuple[str, Callable[[_Operation, int], KernelCost] | None], ...],
    op: _Operation,
    context_length: int,
    element_width: int,
) -> DecodeOperationPlacement:
    candidates, unavailable = [], []
    for device, evaluate in evaluators:
        if evaluate is None:
            unavailable.append((device, "Backend does not support this MoE operation"))
            continue
        try:
            cost = evaluate(op, element_width)
        except KernelUnavailableError as error:
            unavailable.append((device, f"context {context_length}: {error}"))
            continue
        candidates.append(DecodeCandidate(device, cost))

    if not candidates:
        reasons = ", ".join(f"{device}: {reason}" for device, reason in unavailable)
        raise ValueError(f"No eligible device can run {name}: {reasons}")
    # min keeps the first configured device when latencies tie.
    selected = min(candidates, key=lambda candidate: candidate.cost.latency_ns)
    return DecodeOperationPlacement(name, selected, tuple(candidates), tuple(unavailable))


def _evaluate_moe_decode_placement(
    model: MoeModelSpec, workload: DecodeWorkload, system: DecodeSystem,
    steps: int, context: int, verification_length: int, expert_token_grouping: str,
) -> MoeDecodeRunEstimate:
    gemm_evaluators = tuple((device, system.hardware[device].segmented_gemm) for device in system.gemm)
    attention_evaluators = tuple(
        (device, system.hardware[device].attention if system.hardware[device].supports_moe_attention else None)
        for device in system.attention
    )
    width = workload.element_bits
    groups = []
    for operations in build_moe_decode_operations(
        model, workload, verification_length=verification_length, expert_token_grouping=expert_token_grouping,
    ):
        placements = [
            _place_operation(op.name, gemm_evaluators, op, context, width)
            for op in (*operations.projections, *operations.ffn)
        ]
        placements.append(_place_operation("attention", attention_evaluators, operations.attention, context, width))
        groups.append(MoeDecodeLayerPlacement(operations.group, tuple(placements)))
    return MoeDecodeRunEstimate(context, steps, tuple(groups))


def evaluate_decode_placement(
    model: ModelSpec | MoeModelSpec, workload: DecodeWorkload, system: DecodeSystem,
    *, speculative: SpeculativeDecoding | None = None, expert_token_grouping: str = "grouped",
) -> DecodePlacementEstimate | MoeDecodeRunEstimate:
    """Choose one device per operation for an analytic decode run.

    The workload starts at the prompt context. Prefill accounts for the first
    generated token. Each chosen device supplies both latency and energy.
    Under speculation, steps count paid target rounds, and the representative
    context follows logical token progress.
    """
    if expert_token_grouping not in ("grouped", "ungrouped"):
        raise ValueError("expert_token_grouping must be 'grouped' or 'ungrouped'")
    if expert_token_grouping == "ungrouped" and not isinstance(model, MoeModelSpec):
        raise ValueError("Ungrouped expert token decoding requires a MoE model")
    remaining_tokens = workload.max_gen_len - 1
    context = _representative_context(workload.context_length, remaining_tokens)
    steps = remaining_tokens
    verification_length = 1
    if speculative is not None:
        steps = speculative.count_rounds(remaining_tokens)
        verification_length = speculative.verification_length
    if isinstance(model, MoeModelSpec):
        if context is None:
            return MoeDecodeRunEstimate(None, steps, ())
        representative = replace(workload, context_length=context)
        return _evaluate_moe_decode_placement(
            model, representative, system, steps, context, verification_length, expert_token_grouping,
        )
    if context is None:
        return DecodePlacementEstimate(None, steps, model.num_layers, ())

    representative = replace(workload, context_length=context)
    operations = {
        op.name: op for op in build_decode_operations(model, representative, verification_length=verification_length)
    }
    gemm_evaluators = tuple((device, system.hardware[device].gemm) for device in system.gemm)
    attention_evaluators = tuple(
        (device, system.hardware[device].attention) for device in system.attention
    )

    placements = [
        _place_operation(op.name, gemm_evaluators, op, context, workload.element_bits)
        for op in operations.values()
        if isinstance(op, MatmulOperation) and op.kind == "gemm"
    ]
    attention = DecodeAttentionOperations.from_inventory(operations)
    placements.append(_place_operation(
        "attention", attention_evaluators, attention, context, workload.element_bits
    ))
    return DecodePlacementEstimate(context, steps, model.num_layers, tuple(placements))


def evaluate_inference(
    model: ModelSpec | MoeModelSpec,
    workload: DecodeWorkload,
    system: DecodeSystem,
    *,
    prefill_estimator: PrefillEstimator,
    speculative: SpeculativeDecoding | None = None,
    expert_token_grouping: str = "grouped",
) -> InferenceEstimate:
    """Estimate one prompt batch followed by its analytic decode run.

    The workload's context_length is the prompt length. Its max_gen_len includes
    the first token attributed to prefill.
    """
    prompt = PrefillWorkload(
        batch_size=workload.batch_size,
        prompt_length=workload.context_length,
        precision=workload.precision,
    )
    prefill = prefill_estimator(model, prompt)
    decode = evaluate_decode_placement(
        model, workload, system, speculative=speculative, expert_token_grouping=expert_token_grouping,
    )
    capacity = None
    if isinstance(model, MoeModelSpec):
        assert isinstance(decode, MoeDecodeRunEstimate)
        device_capacity = None
        detail = prefill.detail
        if isinstance(detail, MoePrefillPlacementDetail) and (
            decode.num_decode_steps == 0 or decode.selected_device == detail.selected_device
        ):
            device_capacity = detail.single_device_capacity
        capacity = MoeInferenceCapacity(estimate_memory_capacity(model, workload), device_capacity)
    return InferenceEstimate(prefill, decode, capacity, speculative)


def evaluate_system_inference(
    model: ModelSpec | MoeModelSpec,
    workload: DecodeWorkload,
    system: InferenceSystem,
    *,
    speculative: SpeculativeDecoding | None = None,
    expert_token_grouping: str = "grouped",
) -> InferenceEstimate:
    """Profile the request and apply the loaded system's prefill/decode policy."""
    from .bandwidth_orchestration import estimate_prefill_decode_schedule

    estimate = evaluate_inference(
        model, workload, system.decode, prefill_estimator=system.prefill, speculative=speculative,
        expert_token_grouping=expert_token_grouping,
    )
    return replace(estimate, scheduling=estimate_prefill_decode_schedule(estimate, system))
