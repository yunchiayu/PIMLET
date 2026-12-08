"""Estimate decode GEMM, QK, and SV on the Duplex buffer-die roofline."""

from dataclasses import dataclass, replace
from math import isfinite, prod, sqrt
from pathlib import Path

import yaml

from workload.workload import DecodeAttentionOperations, LayerGemm, MatmulOperation


bits_per_byte = 8


@dataclass(frozen=True)
class DuplexConfig:
    num_stacks: int
    memory_capacity_gib: int
    peak_compute: float  # TFLOP/s
    peak_bandwidth: float  # TB/s of external I/O
    peak_pim_bandwidth: float  # TB/s of internal HBM reads
    dram_RD_PIM: float  # pJ/bit
    buffer: float  # pJ/bit per access
    mac: float  # pJ/MAC
    comm: float  # pJ/bit of external I/O

    def __post_init__(self) -> None:
        for name in ("num_stacks", "memory_capacity_gib"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        peak_fields = ("peak_compute", "peak_bandwidth", "peak_pim_bandwidth")
        for name in (*peak_fields, "dram_RD_PIM", "buffer", "mac", "comm"):
            value = getattr(self, name)
            positive = name in peak_fields
            try:
                valid = (type(value) in (float, int) and isfinite(value)
                         and (value > 0 if positive else value >= 0))
            except OverflowError:
                valid = False
            if not valid:
                bound = "positive" if positive else "nonnegative"
                raise ValueError(f"{name} must be finite and {bound}")


def load_duplex_config(directory: Path) -> DuplexConfig:
    """Read one device's spec.yaml and energy.yaml."""
    directory = Path(directory)
    spec = yaml.safe_load((directory / "spec.yaml").read_text(encoding="utf-8"))
    energy = yaml.safe_load((directory / "energy.yaml").read_text(encoding="utf-8"))
    try:
        if spec["type"] != "pim" or spec["memory-type"] != "hbm":
            raise ValueError("Duplex requires a PIM profile with HBM")
        return DuplexConfig(
            num_stacks=spec["num-stacks"],
            memory_capacity_gib=spec["memory-capacity-gib"],
            peak_compute=spec["peak-compute"],
            peak_bandwidth=spec["peak-bandwidth"],
            peak_pim_bandwidth=spec["peak-pim-bandwidth"],
            dram_RD_PIM=energy["DRAM"]["energy"]["RD_PIM"],
            buffer=energy["SRAM"]["energy"],
            mac=energy["PIM-MAC"]["energy"],
            comm=energy["COMMUNICATION"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid Duplex profile at {directory}: {error}") from error


@dataclass(frozen=True)
class DuplexLatency:
    """Per-stack times in ns, with external I/O serialized around the internal work."""

    io_transfer_time: float
    right_operand_load_time: float
    compute_time: float

    @property
    def total(self) -> float:
        return self.io_transfer_time + max(self.right_operand_load_time, self.compute_time)


@dataclass(frozen=True)
class DuplexEnergy:
    """Modeled device energy in mJ."""

    dram: float
    buffer: float
    compute: float
    comm: float

    @property
    def total(self) -> float:
        return self.dram + self.buffer + self.compute + self.comm


@dataclass(frozen=True)
class DuplexEstimate:
    operation: MatmulOperation
    stack_operation: MatmulOperation
    io_bytes: int  # external input plus output per stack
    right_bytes: int  # weights, keys, or values read from DRAM per stack
    latency: DuplexLatency
    energy: DuplexEnergy


def estimate_duplex_operation(
    op: MatmulOperation, config: DuplexConfig, *, element_width: int = 16,
) -> DuplexEstimate:
    """Estimate an FP16 decode operation across the configured stacks."""
    if type(element_width) is not int or element_width != 16:
        raise ValueError("Duplex requires FP16 elements")

    S = config.num_stacks
    if op.kind == "gemm":
        target = sqrt(S * op.N / op.K)
        factors = (n for n in range(1, min(S, op.N) + 1) if S % n == 0 and S // n <= op.K)
        TP_N = min(factors, key=lambda n: abs(n - target), default=0)
        if not TP_N:
            raise ValueError("Duplex cannot split this GEMM into nonempty stack shards")
        TP_K = S // TP_N
        stack_op = replace(op, K=op.K // TP_K, N=op.N // TP_N)
    else:
        # Charge the busiest stack's ceil-rounded head count on every stack.
        stack_op = replace(op, B=(op.B + S - 1) // S)

    element_bytes = element_width // bits_per_byte
    io_bytes = (prod(stack_op.input_shape) + prod(stack_op.output_shape)) * element_bytes
    right_bytes = prod(stack_op.weight_shape) * element_bytes

    # Decimal bandwidth and compute peaks give ps. Convert to ns.
    latency = DuplexLatency(
        io_transfer_time=io_bytes / (config.peak_bandwidth / S) * 1e-3,
        right_operand_load_time=right_bytes / (config.peak_pim_bandwidth / S) * 1e-3,
        compute_time=stack_op.flops / (config.peak_compute / S) * 1e-3,
    )
    io_bits = io_bytes * bits_per_byte
    right_bits = right_bytes * bits_per_byte
    # Convert per-stack pJ to device-wide mJ.
    energy = DuplexEnergy(
        dram=right_bits * config.dram_RD_PIM * S / 1e9,
        buffer=2 * io_bits * config.buffer * S / 1e9,
        compute=stack_op.macs * config.mac * S / 1e9,
        comm=io_bits * config.comm * S / 1e9,
    )
    return DuplexEstimate(op, stack_op, io_bytes, right_bytes, latency, energy)


@dataclass(frozen=True)
class DuplexAttentionEstimate:
    qk: DuplexEstimate
    sv: DuplexEstimate

    @property
    def latency_total(self) -> float:
        return self.qk.latency.total + self.sv.latency.total

    @property
    def energy_total(self) -> float:
        return self.qk.energy.total + self.sv.energy.total


def evaluate_duplex_attention(
    ops: DecodeAttentionOperations, config: DuplexConfig, *, element_width: int = 16,
) -> DuplexAttentionEstimate:
    """Price QK and SV, with separate external transfers of their score operands."""
    qk, sv = ops.qk, ops.sv
    if qk.kind != "qk" or sv.kind != "sv" or (qk.B, qk.M, qk.N, qk.K) != (sv.B, sv.M, sv.K, sv.N):
        raise ValueError("Duplex attention requires matching QK and SV dimensions")
    return DuplexAttentionEstimate(
        qk=estimate_duplex_operation(qk, config, element_width=element_width),
        sv=estimate_duplex_operation(sv, config, element_width=element_width),
    )


@dataclass(frozen=True)
class DuplexSegmentedGemmEstimate:
    segments: tuple[DuplexEstimate, ...]

    @property
    def latency_total(self) -> float:
        return sum(segment.latency.total for segment in self.segments)

    @property
    def energy_total(self) -> float:
        return sum(segment.energy.total for segment in self.segments)


def evaluate_duplex_segmented_gemm(
    op: LayerGemm, config: DuplexConfig, *, element_width: int = 16,
) -> DuplexSegmentedGemmEstimate:
    """Run every segment of a logical GEMM on the same Duplex device."""
    if not op.segments:
        raise ValueError("A logical GEMM requires at least one segment")
    return DuplexSegmentedGemmEstimate(tuple(
        estimate_duplex_operation(segment, config, element_width=element_width) for segment in op.segments
    ))
