"""Estimate dense and grouped MoE decode steps on PIMLET."""

from dataclasses import dataclass
from typing import overload

from workload.capacity import Capacity, estimate_memory_capacity
from workload.model import ModelSpec, MoeModelSpec, TransformerLayerGroup
from workload.workload import (
    DecodeAttentionOperations, DecodeWorkload, MatmulOperation, build_decode_operations, build_moe_decode_operations,
)

from .pimlet_attention import AttentionPerformance, evaluate_attention_performance
from .pimlet_config import PimletConfig
from .pimlet_gemm import (
    GemmPerformance, SegmentedGemmPerformance, evaluate_gemm_performance, evaluate_segmented_gemm_performance,
)


@dataclass(frozen=True)
class DecodeTransformerBlockEstimate:
    """Projection GEMM and attention results for one dense decode block."""

    gemms: tuple[GemmPerformance, ...]
    attention: AttentionPerformance

    @property
    def latency_total(self) -> float:
        """Return the sequential block latency in ns."""
        return sum(gemm.latency.total for gemm in self.gemms) + self.attention.latency_total

    @property
    def energy_total(self) -> float:
        """Return the modeled block energy in mJ."""
        return sum(gemm.energy.total for gemm in self.gemms) + self.attention.energy.total


def evaluate_decode_block_performance(
    model: ModelSpec,
    workload: DecodeWorkload,
    config: PimletConfig,
    *,
    TP: int,
    mapping: str = "auto",
    include_softmax: bool = True,
) -> DecodeTransformerBlockEstimate:
    """Estimate one decode block's projection GEMMs and HP or SP attention."""
    operations = {op.name: op for op in build_decode_operations(model, workload)}
    gemms = tuple(
        evaluate_gemm_performance(op, config, TP=TP, element_width=workload.element_bits)
        for op in operations.values()
        if isinstance(op, MatmulOperation) and op.kind == "gemm"
    )
    attention = evaluate_attention_performance(
        DecodeAttentionOperations.from_inventory(operations), config,
        TP=TP, mapping=mapping, element_width=workload.element_bits,
        include_softmax=include_softmax,
    )
    return DecodeTransformerBlockEstimate(gemms=gemms, attention=attention)


@dataclass(frozen=True)
class DecodeStepEstimate:
    """Latency, energy, and ideal device pipeline metrics for one decode step."""

    per_block: DecodeTransformerBlockEstimate
    num_layers: int
    device_PP: int = 1
    batch_size: int = 1
    required_capacity_per_device: Capacity | None = None
    device_capacity: Capacity | None = None

    @property
    def device_TP(self) -> int:
        return 1

    @property
    def layers_per_device(self) -> int:
        """Return the number of whole layers on each balanced stage."""
        return self.num_layers // self.device_PP

    @property
    def latency_total(self) -> float:
        """Return the complete decode-step latency in ns."""
        return self.num_layers * self.per_block.latency_total

    @property
    def energy_total(self) -> float:
        """Return the modeled energy for the complete decode step in mJ."""
        return self.num_layers * self.per_block.energy_total

    @property
    def stage_latency(self) -> float:
        """Return the ideal steady-state interval between batches in ns."""
        return self.layers_per_device * self.per_block.latency_total

    @property
    def throughput_tokens_per_second(self) -> float:
        """Return the ideal steady-state token throughput of the pipeline."""
        return self.batch_size / (self.stage_latency * 1e-9)  # Convert ns to seconds.

    @property
    def system_capacity(self) -> Capacity | None:
        """Return installed DRAM capacity across the configured device stages."""
        if self.device_capacity is None:
            return None
        return Capacity(self.device_PP * self.device_capacity.bits)

    @property
    def fits_device_capacity(self) -> bool | None:
        """Check modeled weights and reserved KV against each stage's capacity."""
        if self.required_capacity_per_device is None or self.device_capacity is None:
            return None
        return self.required_capacity_per_device.bits <= self.device_capacity.bits


@dataclass(frozen=True)
class MoeDecodeLayerGroupEstimate:
    """One representative PIMLET decode block for a layer group."""

    group: TransformerLayerGroup
    projections: tuple[SegmentedGemmPerformance, ...]
    ffn: tuple[SegmentedGemmPerformance, ...]
    attention: AttentionPerformance

    @property
    def latency_total(self) -> float:
        return sum(op.latency_total for op in (*self.projections, *self.ffn)) + self.attention.latency_total

    @property
    def energy_total(self) -> float:
        return sum(op.energy_total for op in (*self.projections, *self.ffn)) + self.attention.energy.total


@dataclass(frozen=True)
class MoeDecodeStageEstimate:
    """Service time and resident capacity for a contiguous device stage."""

    latency: float  # ns
    required_capacity: Capacity


@dataclass(frozen=True)
class MoeDecodeStepEstimate:
    """Grouped PIMLET decode costs for one batch across device stages."""

    layer_groups: tuple[MoeDecodeLayerGroupEstimate, ...]
    stages: tuple[MoeDecodeStageEstimate, ...]
    batch_size: int
    device_capacity: Capacity | None

    @property
    def num_layers(self) -> int:
        return sum(layer.group.count for layer in self.layer_groups)

    @property
    def device_TP(self) -> int:
        return 1

    @property
    def device_PP(self) -> int:
        return len(self.stages)

    @property
    def layers_per_device(self) -> int:
        return self.num_layers // self.device_PP

    @property
    def latency_total(self) -> float:
        return sum(layer.group.count * layer.latency_total for layer in self.layer_groups)

    @property
    def energy_total(self) -> float:
        return sum(layer.group.count * layer.energy_total for layer in self.layer_groups)

    @property
    def stage_latency(self) -> float:
        """Return the ideal steady-state interval from the slowest device."""
        return max(stage.latency for stage in self.stages)

    @property
    def throughput_tokens_per_second(self) -> float:
        return self.batch_size / (self.stage_latency * 1e-9)

    @property
    def required_capacity_per_device(self) -> Capacity:
        """Return the largest per-device storage requirement."""
        return max((stage.required_capacity for stage in self.stages), key=lambda capacity: capacity.bits)

    @property
    def system_capacity(self) -> Capacity | None:
        if self.device_capacity is None:
            return None
        return Capacity(self.device_PP * self.device_capacity.bits)

    @property
    def fits_device_capacity(self) -> bool | None:
        if self.device_capacity is None:
            return None
        return self.required_capacity_per_device.bits <= self.device_capacity.bits


def _evaluate_moe_decode_step(
    model: MoeModelSpec, workload: DecodeWorkload, config: PimletConfig, *,
    TP: int, mapping: str, layers_per_device: int, include_softmax: bool,
) -> MoeDecodeStepEstimate:
    layer_groups = []
    for inventory in build_moe_decode_operations(model, workload):
        projections = tuple(
            evaluate_segmented_gemm_performance(op, config, TP=TP, element_width=workload.element_bits)
            for op in inventory.projections
        )
        ffn = tuple(
            evaluate_segmented_gemm_performance(op, config, TP=TP, element_width=workload.element_bits)
            for op in inventory.ffn
        )
        attention = evaluate_attention_performance(
            inventory.attention, config, TP=TP, mapping=mapping,
            element_width=workload.element_bits, include_softmax=include_softmax,
        )
        layer_groups.append(MoeDecodeLayerGroupEstimate(inventory.group, projections, ffn, attention))

    latencies = {layer.group.name: layer.latency_total for layer in layer_groups}
    capacity = estimate_memory_capacity(model, workload)
    capacity_bits = {layer.name: layer.per_block.total.bits for layer in capacity.layer_groups}
    stages = []
    for start in range(0, model.num_layers, layers_per_device):
        names = model.layer_group_order[start:start + layers_per_device]
        stages.append(MoeDecodeStageEstimate(
            latency=sum(latencies[name] for name in names),
            required_capacity=Capacity(sum(capacity_bits[name] for name in names)),
        ))
    return MoeDecodeStepEstimate(
        tuple(layer_groups), tuple(stages), workload.batch_size, config.topology.device_capacity,
    )


@overload
def evaluate_decode_step(
    model: ModelSpec, workload: DecodeWorkload, config: PimletConfig, *,
    TP: int, mapping: str = "auto", num_devices: int = 1, include_softmax: bool = True,
) -> DecodeStepEstimate: ...


@overload
def evaluate_decode_step(
    model: MoeModelSpec, workload: DecodeWorkload, config: PimletConfig, *,
    TP: int, mapping: str = "auto", num_devices: int = 1, include_softmax: bool = True,
) -> MoeDecodeStepEstimate: ...


def evaluate_decode_step(
    model: ModelSpec | MoeModelSpec,
    workload: DecodeWorkload,
    config: PimletConfig,
    *,
    TP: int,
    mapping: str = "auto",
    num_devices: int = 1,
    include_softmax: bool = True,
) -> DecodeStepEstimate | MoeDecodeStepEstimate:
    """Estimate one decode step with one balanced pipeline stage per device.

    TP counts channels on each device. num_devices sets the number of stages.
    Stages run sequentially for one batch and overlap across batches at steady state.
    """
    if type(num_devices) is not int or num_devices <= 0:
        raise ValueError("num_devices must be a positive integer")
    layers_per_device, remaining_layers = divmod(model.num_layers, num_devices)
    if remaining_layers:
        raise ValueError("num_layers must be divisible by device pipeline parallelism")

    if isinstance(model, MoeModelSpec):
        return _evaluate_moe_decode_step(
            model, workload, config, TP=TP, mapping=mapping,
            layers_per_device=layers_per_device, include_softmax=include_softmax,
        )

    per_block = evaluate_decode_block_performance(
        model, workload, config, TP=TP, mapping=mapping, include_softmax=include_softmax,
    )
    block_capacity = estimate_memory_capacity(model, workload).per_block.total
    return DecodeStepEstimate(
        per_block=per_block,
        num_layers=model.num_layers,
        device_PP=num_devices,
        batch_size=workload.batch_size,
        required_capacity_per_device=Capacity(layers_per_device * block_capacity.bits),
        device_capacity=config.topology.device_capacity,
    )
