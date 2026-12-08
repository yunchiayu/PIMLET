"""Stack and device projection GEMM on HBM-PIM."""

from dataclasses import dataclass, fields, replace
from math import sqrt

from workload.workload import LayerGemm, MatmulOperation

from .config import HbmPimConfig


def _ceil_div(size: int, divisor: int) -> int:
    return (size + divisor - 1) // divisor


def _extent_counts(size: int, partitions: int) -> tuple[tuple[int, int], ...]:
    base, remainder = divmod(size, partitions)
    return tuple(
        (extent, count)
        for extent, count in ((base + 1, remainder), (base, partitions - remainder))
        if extent and count
    )


def _validate_tp(config: HbmPimConfig, TP: int) -> None:
    if type(TP) is not int or not 1 <= TP <= config.topology.num_stacks:
        raise ValueError("HBM-PIM TP must be between one and the number of stacks")


def _validate_precision(element_width: int) -> None:
    if type(element_width) is not int or element_width != 16:
        raise ValueError("HBM-PIM requires FP16 elements")


@dataclass(frozen=True)
class HbmPimLatency:
    """Stack service times in ns."""

    weight_load: float
    row_switch_penalty: float
    PU_compute_overhead: float
    psum_gemm_to_gb: float
    psum_gb_to_gemm: float
    psum_gemm_to_dram: float
    psum_write_penalty: float
    psum_dram_to_gemm: float
    psum_read_penalty: float
    write_input_to_gb: float = 0.0
    write_output_to_host: float = 0.0
    write_key_vector_to_dram: float = 0.0
    write_value_vector_to_dram: float = 0.0

    @property
    def total(self) -> float:
        return sum(getattr(self, field.name) for field in fields(self))


@dataclass(frozen=True)
class HbmPimEnergy:
    """Energy in mJ."""

    dram: float
    sram: float
    compute_pu: float
    dq: float

    @property
    def total(self) -> float:
        return self.dram + self.sram + self.compute_pu + self.dq


@dataclass(frozen=True)
class HbmPimTraffic:
    """ACT counts activations and RD_PIM and WR_PIM count bank bursts.

    External I/O and SRAM traffic are measured in bits.
    """

    ACT: int
    RD_PIM: int
    WR_PIM: int
    RD: int = 0
    WR: int = 0
    RD_GB: int = 0
    WR_GB: int = 0
    sram_RD: int = 0
    sram_WR: int = 0


def _sum_energy(groups: tuple[tuple[HbmPimEnergy, int], ...]) -> HbmPimEnergy:
    return HbmPimEnergy(**{
        field.name: sum(getattr(energy, field.name) * count for energy, count in groups)
        for field in fields(HbmPimEnergy)
    })


def _estimate_energy(traffic: HbmPimTraffic, macs: int, config: HbmPimConfig) -> HbmPimEnergy:
    topology, coeff = config.topology, config.energy
    dram = (
        traffic.ACT * coeff.ACT
        + (traffic.RD_PIM * coeff.RD_PIM + traffic.WR_PIM * coeff.WR_PIM) * topology.internal_io_width
        + traffic.RD * coeff.RD + traffic.WR * coeff.WR
    )
    sram = traffic.sram_RD * coeff.sram_RD + traffic.sram_WR * coeff.sram_WR
    dq_bits = traffic.RD + traffic.WR + traffic.RD_GB + traffic.WR_GB
    return HbmPimEnergy(dram / 1e9, sram / 1e9, macs * coeff.PU_MAC / 1e9, dq_bits * coeff.dq / 1e9)


def _estimate_internal_latency(
    config: HbmPimConfig, *, M_resident: int, weight_loads: int, load_columns: int,
    psum_saves: int, psum_reloads: int, spill_transfers: int,
) -> HbmPimLatency:
    topology, timing = config.topology, config.timing
    bursts_per_row = topology.row_buffer_size // topology.internal_io_width
    load_time = load_columns * timing.tCCD
    feed_time = M_resident * timing.logic_cycle
    row_service = _ceil_div(bursts_per_row, load_columns) * max(load_time, feed_time)
    shared_banks = topology.num_banks_per_pu - 1
    spill_rows = _ceil_div(spill_transfers, bursts_per_row)
    spill_time = spill_transfers * timing.logic_cycle
    return HbmPimLatency(
        weight_load=weight_loads * timing.tCCD,
        row_switch_penalty=_ceil_div(weight_loads, bursts_per_row) * max(0, timing.tRowMissRR - row_service * shared_banks),
        PU_compute_overhead=_ceil_div(weight_loads, topology.num_pu_rows) * max(0, feed_time - load_time),
        psum_gemm_to_gb=psum_saves * timing.logic_cycle,
        psum_gb_to_gemm=psum_reloads * timing.logic_cycle,
        psum_gemm_to_dram=spill_time,
        psum_write_penalty=max(0, spill_rows * timing.tRowMissWR - spill_time * shared_banks),
        psum_dram_to_gemm=spill_time,
        psum_read_penalty=max(0, spill_rows * timing.tRowMissRR - spill_time * shared_banks),
    )


@dataclass(frozen=True)
class HbmPimGemmStackEstimate:
    operation: MatmulOperation
    N_bank: int
    num_input_blocks: int
    num_output_blocks: int
    traffic: HbmPimTraffic
    latency: HbmPimLatency
    energy: HbmPimEnergy


@dataclass(frozen=True)
class HbmPimGemmShard:
    num_stacks: int
    estimate: HbmPimGemmStackEstimate


@dataclass(frozen=True)
class HbmPimGemmPerformance:
    operation: MatmulOperation
    TP_K: int
    TP_N: int
    shards: tuple[HbmPimGemmShard, ...]
    critical_stack: HbmPimGemmStackEstimate
    energy: HbmPimEnergy

    @property
    def latency(self) -> HbmPimLatency:
        return self.critical_stack.latency


def estimate_hbm_pim_gemm_per_stack(
    op: MatmulOperation, config: HbmPimConfig, *, element_width: int = 16,
) -> HbmPimGemmStackEstimate:
    """Estimate one projection already mapped to a single HBM stack."""
    _validate_precision(element_width)
    if op.kind != "gemm":
        raise ValueError("HBM-PIM projection GEMM requires a GEMM operation")
    B, M, K, N = op.B, op.M, op.K, op.N
    t = config.topology
    burst_elements = t.internal_io_width // element_width
    bursts_per_row = t.row_buffer_size // t.internal_io_width
    gb_elements = t.global_buffer_rows * (t.row_buffer_size // element_width)
    M_resident = min(M, t.global_buffer_rows)
    N_bank = _ceil_div(N, t.num_banks_per_stack)
    num_input_blocks = _ceil_div(K, gb_elements // M_resident)
    num_output_blocks = _ceil_div(N_bank, gb_elements // (M_resident * t.num_banks_per_pch))

    weight_loads = B * _ceil_div(M, M_resident) * t.num_banks_per_pu * _ceil_div(K * N_bank, burst_elements)
    psum_transfers = B * M * t.num_banks_per_pch * _ceil_div(N_bank, burst_elements)
    spill_transfers = B * t.num_banks_per_pu * _ceil_div(M * N_bank, burst_elements) * (num_output_blocks - 1)
    input_bits = B * M * K * element_width
    output_bits = B * M * N * element_width
    latency = _estimate_internal_latency(
        config, M_resident=M_resident, weight_loads=weight_loads, load_columns=min(t.num_pu_rows, N_bank),
        psum_saves=psum_transfers * num_input_blocks, psum_reloads=psum_transfers * (num_input_blocks - 1),
        spill_transfers=spill_transfers,
    )
    latency = replace(
        latency, write_input_to_gb=input_bits / t.external_bandwidth,
        write_output_to_host=output_bits / t.external_bandwidth,
    )

    bank_groups = t.num_banks_per_stack // t.num_banks_per_pu
    gb_WR = input_bits * t.num_pch_per_stack
    gb_RD = gb_WR * _ceil_div(N_bank, t.num_pu_rows) * t.num_banks_per_pu
    psum_bits = input_bits * _ceil_div(N, burst_elements) + output_bits * (2 * num_input_blocks - 1)
    traffic = HbmPimTraffic(
        ACT=(_ceil_div(weight_loads, bursts_per_row) + 2 * _ceil_div(spill_transfers, bursts_per_row)) * bank_groups,
        RD_PIM=(weight_loads + spill_transfers) * bank_groups, WR_PIM=spill_transfers * bank_groups,
        RD=output_bits, WR_GB=input_bits, sram_RD=psum_bits + gb_RD, sram_WR=psum_bits + gb_WR,
    )
    return HbmPimGemmStackEstimate(op, N_bank, num_input_blocks, num_output_blocks, traffic, latency,
                                   _estimate_energy(traffic, op.macs, config))


def evaluate_hbm_pim_gemm_performance(
    op: MatmulOperation, config: HbmPimConfig, *, TP: int, element_width: int = 16,
) -> HbmPimGemmPerformance:
    """Estimate a representative equal-sized K-by-N projection shard on all stacks."""
    _validate_tp(config, TP)
    target = sqrt(TP * op.N / op.K)
    factors = (part for part in range(1, min(TP, op.N) + 1) if TP % part == 0 and TP // part <= op.K)
    TP_N = min(factors, key=lambda part: abs(part - target), default=0)
    if not TP_N:
        raise ValueError("HBM-PIM TP cannot split this GEMM into nonempty stack shards")
    TP_K = TP // TP_N
    shard = replace(op, K=op.K // TP_K, N=op.N // TP_N)
    estimate = estimate_hbm_pim_gemm_per_stack(shard, config, element_width=element_width)
    return HbmPimGemmPerformance(
        op, TP_K, TP_N, (HbmPimGemmShard(TP, estimate),), estimate,
        _sum_energy(((estimate.energy, TP),)),
    )


@dataclass(frozen=True)
class HbmPimSegmentedGemmPerformance:
    name: str
    segments: tuple[HbmPimGemmPerformance, ...]

    @property
    def latency_total(self) -> float:
        return sum(segment.latency.total for segment in self.segments)

    @property
    def energy_total(self) -> float:
        return sum(segment.energy.total for segment in self.segments)


def evaluate_hbm_pim_segmented_gemm(
    op: LayerGemm, config: HbmPimConfig, *, TP: int, element_width: int = 16,
) -> HbmPimSegmentedGemmPerformance:
    """Run each logical GEMM segment on the same HBM-PIM device."""
    if not op.segments:
        raise ValueError("A logical GEMM requires at least one segment")
    return HbmPimSegmentedGemmPerformance(op.name, tuple(
        evaluate_hbm_pim_gemm_performance(segment, config, TP=TP, element_width=element_width)
        for segment in op.segments
    ))
