"""Single-device FP16 roofline estimates for prompt prefill and decode."""

from dataclasses import dataclass
from math import prod
from typing import overload

from workload.model import ModelSpec, MoeModelSpec, TransformerLayerGroup
from workload.workload import (
    DecodeAttentionOperations, DecodeWorkload, FusedAttentionOperation, LayerGemm, LayerPrefillAttention,
    MatmulOperation, PrefillWorkload, VectorOperation, build_decode_operations,
    build_moe_decode_operations, build_moe_prefill_operations, build_prefill_operations,
)
from .xpu import XpuSpec


bits_per_byte = 8


@dataclass(frozen=True)
class XpuGemmEnergy:
    """Dynamic energy components and derived total, all in mJ."""

    dram: float
    sram: float
    compute: float
    dq: float

    @property
    def total(self) -> float:
        return self.dram + self.sram + self.compute + self.dq

    def scaled_by(self, count: int) -> "XpuGemmEnergy":
        """Scale each energy component by the number of repetitions."""
        return XpuGemmEnergy(
            dram=self.dram * count,
            sram=self.sram * count,
            compute=self.compute * count,
            dq=self.dq * count,
        )


@dataclass(frozen=True)
class XpuGemmLatency:
    """Memory and compute service times in ns."""

    memory_time: float
    compute_time: float

    @property
    def total(self) -> float:
        return max(self.memory_time, self.compute_time)


@dataclass(frozen=True)
class XpuGemmPerformance:
    """Latency, traffic, and energy for an operation on the whole xPU."""

    operation: MatmulOperation
    RD: int  # B
    WR: int  # B
    latency: XpuGemmLatency
    energy: XpuGemmEnergy


@dataclass(frozen=True)
class XpuDecodeTransformerBlockEstimate:
    """The modeled matrix operations in one xPU decode block."""

    gemms: tuple[XpuGemmPerformance, ...]
    excluded_operations: tuple[str, ...]

    @property
    def latency_total(self) -> float:
        """Return the sequential block latency in ns."""
        return sum(gemm.latency.total for gemm in self.gemms)

    @property
    def energy(self) -> XpuGemmEnergy:
        """Sum each dynamic energy component across the block."""
        return XpuGemmEnergy(
            dram=sum(gemm.energy.dram for gemm in self.gemms),
            sram=sum(gemm.energy.sram for gemm in self.gemms),
            compute=sum(gemm.energy.compute for gemm in self.gemms),
            dq=sum(gemm.energy.dq for gemm in self.gemms),
        )

    @property
    def energy_total(self) -> float:
        return self.energy.total


@dataclass(frozen=True)
class XpuDecodeStepEstimate:
    """Latency and energy for one decode step through identical blocks."""

    per_block: XpuDecodeTransformerBlockEstimate
    num_layers: int

    @property
    def latency_total(self) -> float:
        """Return the complete decode-step latency in ns."""
        return self.per_block.latency_total * self.num_layers

    @property
    def energy(self) -> XpuGemmEnergy:
        """Scale each block energy component across the model's layers."""
        return self.per_block.energy.scaled_by(self.num_layers)

    @property
    def energy_total(self) -> float:
        return self.energy.total


def _estimate_roofline_latency(
    RD: int, WR: int, flops: int, xpu: XpuSpec
) -> XpuGemmLatency:
    # Decimal peaks yield ps. Multiply by 1e-3 to convert ps to ns.
    return XpuGemmLatency(
        memory_time=(RD + WR) / xpu.peak_bandwidth * 1e-3,
        compute_time=flops / xpu.peak_compute * 1e-3,
    )


def _fp16_element_size(element_width: int) -> int:
    if type(element_width) is not int or element_width != 16:
        raise ValueError("xPU roofline requires a 16-bit FP16 element")
    return element_width // bits_per_byte  # B per element


def _estimate_dq_energy(RD: int, WR: int, xpu: XpuSpec) -> float:
    """Return DQ energy in mJ from DRAM traffic measured in bytes."""
    # Convert bytes to bits, then pJ to mJ. HBM profiles have dq = 0.
    return (RD + WR) * bits_per_byte * xpu.dq / 1e9


def estimate_xpu_gemm(
    op: MatmulOperation, xpu: XpuSpec, *, element_width: int
) -> XpuGemmPerformance:
    """Estimate one GEMM. Supply element_width in bits per element."""
    element_size = _fp16_element_size(element_width)
    # RD and WR are traffic in bytes (B).
    RD = (prod(op.input_shape) + prod(op.weight_shape)) * element_size
    WR = prod(op.output_shape) * element_size

    latency = _estimate_roofline_latency(RD, WR, op.flops, xpu)

    # Convert byte traffic to bits for the pJ/b coefficients. Each energy below is in pJ.
    traffic = (RD + WR) * bits_per_byte  # b
    dram = (RD * xpu.dram_RD + WR * xpu.dram_WR) * bits_per_byte
    sram = 2 * traffic * (xpu.sram_l1 + xpu.sram_l2)
    compute = op.macs * xpu.mac
    return XpuGemmPerformance(
        operation=op, RD=RD, WR=WR,
        latency=latency,
        # Convert each component from pJ to mJ (1 mJ = 1e9 pJ).
        energy=XpuGemmEnergy(
            dram=dram / 1e9, sram=sram / 1e9,
            compute=compute / 1e9, dq=_estimate_dq_energy(RD, WR, xpu),
        ),
    )


def estimate_xpu_decode_block(
    model: ModelSpec, workload: DecodeWorkload, xpu: XpuSpec
) -> XpuDecodeTransformerBlockEstimate:
    """Estimate the matrix operations of one decode block on a full xPU."""
    gemms, excluded = [], []
    for op in build_decode_operations(model, workload):
        if isinstance(op, VectorOperation):
            excluded.append(op.name)
        else:
            gemms.append(estimate_xpu_gemm(op, xpu, element_width=workload.element_bits))
    return XpuDecodeTransformerBlockEstimate(gemms=tuple(gemms), excluded_operations=tuple(excluded))


@dataclass(frozen=True)
class XpuDecodeAttentionEstimate:
    """Separate QK and SV estimates for one decode attention bundle."""

    qk: XpuGemmPerformance
    sv: XpuGemmPerformance

    @property
    def latency_total(self) -> float:
        return self.qk.latency.total + self.sv.latency.total

    @property
    def energy_total(self) -> float:
        return self.qk.energy.total + self.sv.energy.total


def estimate_xpu_decode_attention(
    ops: DecodeAttentionOperations, xpu: XpuSpec, *, element_width: int,
) -> XpuDecodeAttentionEstimate:
    """Estimate QK and SV, with implicit zero-cost xPU softmax."""
    return XpuDecodeAttentionEstimate(
        qk=estimate_xpu_gemm(ops.qk, xpu, element_width=element_width),
        sv=estimate_xpu_gemm(ops.sv, xpu, element_width=element_width),
    )


def _sum_energy(energies: tuple[XpuGemmEnergy, ...]) -> XpuGemmEnergy:
    return XpuGemmEnergy(
        dram=sum(energy.dram for energy in energies),
        sram=sum(energy.sram for energy in energies),
        compute=sum(energy.compute for energy in energies),
        dq=sum(energy.dq for energy in energies),
    )


@dataclass(frozen=True)
class XpuSegmentedGemmPerformance:
    """Sequential costs of the segments in one logical GEMM."""

    name: str
    segments: tuple[XpuGemmPerformance, ...]

    @property
    def latency_total(self) -> float:
        return sum(segment.latency.total for segment in self.segments)

    @property
    def energy(self) -> XpuGemmEnergy:
        return _sum_energy(tuple(segment.energy for segment in self.segments))

    @property
    def energy_total(self) -> float:
        return self.energy.total


def estimate_xpu_segmented_gemm(
    op: LayerGemm, xpu: XpuSpec, *, element_width: int,
) -> XpuSegmentedGemmPerformance:
    """Estimate all segments of one projection or FFN operation on the same xPU."""
    return XpuSegmentedGemmPerformance(op.name, tuple(
        estimate_xpu_gemm(segment, xpu, element_width=element_width) for segment in op.segments
    ))


@dataclass(frozen=True)
class XpuMoeDecodeLayerGroupEstimate:
    """Single-block costs for one MoE layer group."""

    group: TransformerLayerGroup
    projections: tuple[XpuSegmentedGemmPerformance, ...]
    ffn: tuple[XpuSegmentedGemmPerformance, ...]
    attention: XpuDecodeAttentionEstimate

    @property
    def latency_total(self) -> float:
        return sum(op.latency_total for op in (*self.projections, *self.ffn)) + self.attention.latency_total

    @property
    def energy(self) -> XpuGemmEnergy:
        return _sum_energy((
            *(op.energy for op in (*self.projections, *self.ffn)),
            self.attention.qk.energy, self.attention.sv.energy,
        ))

    @property
    def energy_total(self) -> float:
        return self.energy.total


@dataclass(frozen=True)
class XpuMoeDecodeStepEstimate:
    """One decode step across the model's layer groups on a single xPU."""

    layer_groups: tuple[XpuMoeDecodeLayerGroupEstimate, ...]

    @property
    def latency_total(self) -> float:
        return sum(layer.group.count * layer.latency_total for layer in self.layer_groups)

    @property
    def energy(self) -> XpuGemmEnergy:
        return _sum_energy(tuple(layer.energy.scaled_by(layer.group.count) for layer in self.layer_groups))

    @property
    def energy_total(self) -> float:
        return self.energy.total


def estimate_xpu_moe_decode(
    model: MoeModelSpec, workload: DecodeWorkload, xpu: XpuSpec,
) -> XpuMoeDecodeStepEstimate:
    """Estimate one decode step on a single xPU using grouped operation shapes."""
    width = workload.element_bits
    return XpuMoeDecodeStepEstimate(tuple(
        XpuMoeDecodeLayerGroupEstimate(
            group=inventory.group,
            projections=tuple(estimate_xpu_segmented_gemm(op, xpu, element_width=width)
                              for op in inventory.projections),
            ffn=tuple(estimate_xpu_segmented_gemm(op, xpu, element_width=width) for op in inventory.ffn),
            # QK and SV each read their operand, including when K/V share storage.
            attention=estimate_xpu_decode_attention(inventory.attention, xpu, element_width=width),
        )
        for inventory in build_moe_decode_operations(model, workload)
    ))


@overload
def estimate_xpu_decode(model: ModelSpec, workload: DecodeWorkload, xpu: XpuSpec) -> XpuDecodeStepEstimate: ...


@overload
def estimate_xpu_decode(model: MoeModelSpec, workload: DecodeWorkload, xpu: XpuSpec) -> XpuMoeDecodeStepEstimate: ...


def estimate_xpu_decode(
    model: ModelSpec | MoeModelSpec, workload: DecodeWorkload, xpu: XpuSpec,
) -> XpuDecodeStepEstimate | XpuMoeDecodeStepEstimate:
    """Estimate one token per request through all layers on a full xPU."""
    if isinstance(model, MoeModelSpec):
        return estimate_xpu_moe_decode(model, workload, xpu)
    per_block = estimate_xpu_decode_block(model, workload, xpu)
    return XpuDecodeStepEstimate(per_block=per_block, num_layers=model.num_layers)


@dataclass(frozen=True)
class XpuFusedAttentionPerformance:
    """Fused attention traffic, work, and performance on one xPU."""

    operation: FusedAttentionOperation | LayerPrefillAttention
    q_RD: int  # B
    k_RD: int  # B
    v_RD: int  # B
    WR: int  # Output B
    score_elements: int
    qk_flops: int
    sv_flops: int
    softmax_energy_flops: int
    latency: XpuGemmLatency
    energy: XpuGemmEnergy

    @property
    def RD(self) -> int:
        return self.q_RD + self.k_RD + self.v_RD


def estimate_xpu_fused_attention(
    op: FusedAttentionOperation, xpu: XpuSpec, *, element_width: int
) -> XpuFusedAttentionPerformance:
    """Estimate full or rectangular windowed prompt attention with FP16 operands."""
    element_size = _fp16_element_size(element_width)
    query_shape = op.query_shape
    key_shape = op.key_shape
    q_RD = prod(query_shape) * element_size
    k_RD = prod(key_shape) * element_size
    # Even with shared K/V storage, the analytical model counts one read per operand.
    v_RD = prod(op.value_shape) * element_size
    RD = q_RD + k_RD + v_RD
    WR = prod(op.output_shape) * element_size

    # The analytical model uses a square score matrix for full attention and a
    # rectangular upper bound for sliding attention.
    batch_size, num_query_heads, query_length, head_dim = query_shape
    kv_length = key_shape[2]
    score_elements = batch_size * num_query_heads * query_length * kv_length
    qk_flops = 2 * score_elements * head_dim
    sv_flops = qk_flops
    softmax_energy_flops = 5 * score_elements
    latency = _estimate_roofline_latency(RD, WR, qk_flops + sv_flops, xpu)

    # Energy numerators are in pJ. Score traffic is priced separately from DRAM.
    score_bits = score_elements * element_width
    dram = (RD * xpu.dram_RD + WR * xpu.dram_WR) * bits_per_byte
    sram = 2 * ((RD + WR) * bits_per_byte + 2 * score_bits) * (xpu.sram_l1 + xpu.sram_l2)
    compute = (qk_flops + sv_flops + softmax_energy_flops) * (xpu.mac / 2)

    return XpuFusedAttentionPerformance(
        operation=op, q_RD=q_RD, k_RD=k_RD, v_RD=v_RD, WR=WR,
        score_elements=score_elements, qk_flops=qk_flops, sv_flops=sv_flops,
        softmax_energy_flops=softmax_energy_flops, latency=latency,
        # Convert pJ to mJ (1 mJ = 1e9 pJ).
        energy=XpuGemmEnergy(
            dram=dram / 1e9, sram=sram / 1e9,
            compute=compute / 1e9, dq=_estimate_dq_energy(RD, WR, xpu),
        ),
    )


@dataclass(frozen=True)
class XpuPrefillTransformerBlockEstimate:
    """The modeled operations in one xPU prefill block."""

    operations: tuple[XpuGemmPerformance | XpuFusedAttentionPerformance, ...]

    @property
    def latency_total(self) -> float:
        return sum(op.latency.total for op in self.operations)  # ns

    @property
    def energy(self) -> XpuGemmEnergy:
        return XpuGemmEnergy(
            dram=sum(op.energy.dram for op in self.operations),
            sram=sum(op.energy.sram for op in self.operations),
            compute=sum(op.energy.compute for op in self.operations),
            dq=sum(op.energy.dq for op in self.operations),
        )

    @property
    def energy_total(self) -> float:
        return self.energy.total  # mJ


@dataclass(frozen=True)
class XpuPrefillEstimate:
    """One prompt batch through all transformer blocks on a single xPU."""

    per_block: XpuPrefillTransformerBlockEstimate
    num_layers: int

    @property
    def latency_total(self) -> float:
        return self.per_block.latency_total * self.num_layers  # ns

    @property
    def energy(self) -> XpuGemmEnergy:
        return self.per_block.energy.scaled_by(self.num_layers)

    @property
    def energy_total(self) -> float:
        return self.energy.total  # mJ


def estimate_xpu_prefill_block(
    model: ModelSpec, workload: PrefillWorkload, xpu: XpuSpec
) -> XpuPrefillTransformerBlockEstimate:
    """Evaluate the ordered operations of one prefill block on one xPU."""
    results: list[XpuGemmPerformance | XpuFusedAttentionPerformance] = []
    for op in build_prefill_operations(model, workload):
        if isinstance(op, MatmulOperation):
            result = estimate_xpu_gemm(op, xpu, element_width=workload.element_bits)
        else:
            result = estimate_xpu_fused_attention(op, xpu, element_width=workload.element_bits)
        results.append(result)
    return XpuPrefillTransformerBlockEstimate(operations=tuple(results))


@dataclass(frozen=True)
class XpuPrefillLayerGroupEstimate:
    """One representative prefill block and its model layer group."""

    group: TransformerLayerGroup
    per_block: XpuPrefillTransformerBlockEstimate


@dataclass(frozen=True)
class XpuMoePrefillEstimate:
    """One prompt batch through all MoE layer groups on a single xPU."""

    layer_groups: tuple[XpuPrefillLayerGroupEstimate, ...]

    @property
    def latency_total(self) -> float:
        return sum(layer.group.count * layer.per_block.latency_total for layer in self.layer_groups)

    @property
    def energy(self) -> XpuGemmEnergy:
        energies = tuple(layer.per_block.energy.scaled_by(layer.group.count) for layer in self.layer_groups)
        return XpuGemmEnergy(
            dram=sum(energy.dram for energy in energies),
            sram=sum(energy.sram for energy in energies),
            compute=sum(energy.compute for energy in energies),
            dq=sum(energy.dq for energy in energies),
        )

    @property
    def energy_total(self) -> float:
        return self.energy.total


def estimate_xpu_moe_prefill(
    model: MoeModelSpec, workload: PrefillWorkload, xpu: XpuSpec,
) -> XpuMoePrefillEstimate:
    """Evaluate each MoE layer group's projections and fused attention on one xPU."""
    groups = []
    element_width = workload.element_bits
    for inventory in build_moe_prefill_operations(model, workload):
        operations: list[XpuGemmPerformance | XpuFusedAttentionPerformance] = [
            estimate_xpu_gemm(segment, xpu, element_width=element_width)
            for projection in inventory.projections
            for segment in projection.segments
        ]
        operations.append(estimate_xpu_fused_attention(inventory.attention, xpu, element_width=element_width))
        operations.extend(
            estimate_xpu_gemm(segment, xpu, element_width=element_width)
            for projection in inventory.ffn
            for segment in projection.segments
        )
        groups.append(XpuPrefillLayerGroupEstimate(inventory.group, XpuPrefillTransformerBlockEstimate(tuple(operations))))
    return XpuMoePrefillEstimate(tuple(groups))


@overload
def estimate_xpu_prefill(model: ModelSpec, workload: PrefillWorkload, xpu: XpuSpec) -> XpuPrefillEstimate: ...


@overload
def estimate_xpu_prefill(model: MoeModelSpec, workload: PrefillWorkload, xpu: XpuSpec) -> XpuMoePrefillEstimate: ...


def estimate_xpu_prefill(
    model: ModelSpec | MoeModelSpec, workload: PrefillWorkload, xpu: XpuSpec,
) -> XpuPrefillEstimate | XpuMoePrefillEstimate:
    """Evaluate one prompt batch across the model's transformer blocks."""
    if isinstance(model, MoeModelSpec):
        return estimate_xpu_moe_prefill(model, workload, xpu)
    per_block = estimate_xpu_prefill_block(model, workload, xpu)
    return XpuPrefillEstimate(per_block=per_block, num_layers=model.num_layers)
