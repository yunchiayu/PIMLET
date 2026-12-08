"""Estimate bank-level PIM GEMM latency and energy using AiM or H2LLM profiles."""

from dataclasses import dataclass, fields
from math import sqrt

from workload.workload import MatmulOperation

from .config import GddrPimConfig


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


@dataclass(frozen=True)
class GddrPimLatency:
    """Per-channel latency breakdown in ns, also used for QK and SV."""

    weight_load: float
    row_switch_penalty: float
    psum_gemm_to_gb: float
    psum_gb_to_gemm: float
    psum_gemm_to_dram: float
    psum_write_penalty: float
    psum_dram_to_gemm: float
    psum_read_penalty: float
    PU_compute_overhead: float
    write_input_to_gb: float = 0
    write_output_to_host: float = 0
    write_key_vector_to_dram: float = 0
    write_value_vector_to_dram: float = 0

    @property
    def total(self) -> float:
        return sum(getattr(self, field.name) for field in fields(self))


@dataclass(frozen=True)
class GddrPimEnergy:
    """Energy in mJ for each physical component."""

    dram: float
    sram: float
    compute_pu: float
    dq: float

    @property
    def total(self) -> float:
        return self.dram + self.sram + self.compute_pu + self.dq

    @classmethod
    def sum_channels(cls, groups: tuple[tuple["GddrPimEnergy", int], ...]) -> "GddrPimEnergy":
        return cls(**{
            field.name: sum(getattr(energy, field.name) * count for energy, count in groups)
            for field in fields(cls)
        })


@dataclass(frozen=True)
class GddrPimChannelEstimate:
    """Command counts and costs of a single GDDR/LPDDR PIM channel."""

    latency: GddrPimLatency
    energy: GddrPimEnergy
    N_bank: int
    num_input_blocks: int
    num_output_blocks: int
    num_weight_loads: int
    num_weight_rows: int
    num_psum_transfers: int
    num_spill_transfers: int


@dataclass(frozen=True)
class GddrPimGemmShard:
    """One physical shard shape and the number of channels with that shape."""

    K: int
    N: int
    num_channels: int
    estimate: GddrPimChannelEstimate


@dataclass(frozen=True)
class GddrPimGemmPerformance:
    """Device GEMM cost from the slowest channel and all channels' energy."""

    TP_K: int
    TP_N: int
    shards: tuple[GddrPimGemmShard, ...]
    latency: GddrPimLatency
    energy: GddrPimEnergy


def _validate_precision(element_width: int) -> None:
    if type(element_width) is not int or element_width != 16:
        raise ValueError("GDDR/LPDDR PIM supports FP16 (element_width=16)")


def _estimate_channel(op: MatmulOperation, config: GddrPimConfig, element_width: int) -> GddrPimChannelEstimate:
    """Count analytical commands for one bank-level PIM channel."""
    _validate_precision(element_width)
    B, M, K, N = op.B, op.M, op.K, op.N
    topology, timing, energy = config.topology, config.timing, config.energy
    banks = topology.banks_per_channel
    pim_burst = topology.internal_io_width // element_width
    host_burst = topology.external_io_width // element_width
    bursts_per_row = topology.row_buffer_size // topology.internal_io_width
    row_elements = topology.row_buffer_size // element_width
    gb_elements = topology.global_buffer_size // element_width
    M_resident = min(M, topology.global_buffer_rows)
    N_bank = _ceil_div(N, banks)
    num_input_blocks = _ceil_div(K, gb_elements // M_resident)
    num_output_blocks = _ceil_div(N_bank, gb_elements // (M_resident * banks))
    if op.kind == "gemm":
        weight_loads_per_m_group = _ceil_div(K * N_bank, pim_burst)
    else:
        # One KV head owns its whole sequence. Round after averaging work across banks.
        weight_loads_per_m_group = _ceil_div(K * N, banks * pim_burst)
    num_weight_loads = B * _ceil_div(M, M_resident) * weight_loads_per_m_group
    num_weight_rows = _ceil_div(num_weight_loads, bursts_per_row)
    num_psum_transfers = B * banks * M * _ceil_div(N_bank, pim_burst)
    num_spill_transfers = B * _ceil_div(M * N_bank, pim_burst) * (num_output_blocks - 1)
    num_spill_rows = _ceil_div(num_spill_transfers, bursts_per_row)

    # Host transfers are rounded per independent matrix/head.
    WR_GB = RD_GB = dram_RD = dram_WR = key_WR = value_WR = 0
    if op.kind == "qk":
        key_WR = B * _ceil_div(K, host_burst)
        WR_GB = B * _ceil_div(M * K, host_burst)
        dram_WR = WR_GB  # Charge key-write energy for each query row.
    elif op.kind == "sv":
        value_WR = dram_WR = B * _ceil_div(N, host_burst)
        RD_GB = B * _ceil_div(M * N, host_burst)
    else:
        WR_GB = B * _ceil_div(M * K, host_burst)
        dram_RD = B * _ceil_div(M * N, host_burst)

    # One external burst uses all lanes for one bit time. Gbps per lane is bits/ns per lane.
    external_burst_time = 1 / topology.external_io_datarate
    num_gemm_tiles = _ceil_div(num_weight_loads, topology.num_pu_rows)
    if op.kind == "qk":
        # Cap the QK load width at the keys that fit in one DRAM row.
        load_columns = min(topology.num_pu_rows, max(1, row_elements // K))
    else:
        load_columns = min(topology.num_pu_rows, N_bank)
    pu_compute_time = (M_resident + timing.reset_cycles) * timing.logic_cycle
    time_weight_per_tile = load_columns * timing.tCCD
    latency = GddrPimLatency(
        weight_load=num_weight_loads * timing.tCCD,
        row_switch_penalty=num_weight_rows * timing.tRowMissRR,
        psum_gemm_to_gb=num_psum_transfers * num_input_blocks * timing.logic_cycle,
        psum_gb_to_gemm=num_psum_transfers * (num_input_blocks - 1) * timing.logic_cycle,
        psum_gemm_to_dram=num_spill_transfers * timing.logic_cycle,
        psum_write_penalty=num_spill_rows * timing.tRowMissWR,
        psum_dram_to_gemm=num_spill_transfers * timing.logic_cycle,
        psum_read_penalty=num_spill_rows * timing.tRowMissRR,
        PU_compute_overhead=num_gemm_tiles * max(0, pu_compute_time - time_weight_per_tile),
        write_input_to_gb=WR_GB * external_burst_time,
        write_output_to_host=(dram_RD + RD_GB) * external_burst_time,
        write_key_vector_to_dram=key_WR * external_burst_time,
        write_value_vector_to_dram=value_WR * external_burst_time,
    )

    dram_ACT = (num_weight_rows + 2 * num_spill_rows) * banks
    dram_RD_PIM = (num_weight_loads + num_spill_transfers) * banks * topology.internal_io_width
    dram_WR_PIM = num_spill_transfers * banks * topology.internal_io_width
    dq_bits = (WR_GB + RD_GB + dram_RD + dram_WR) * topology.external_io_width

    num_sram_bits_input = B * M * K * element_width
    num_sram_bits_output = B * M * N * element_width
    num_sram_bits_psum_local = num_sram_bits_input * _ceil_div(N, pim_burst)
    num_sram_bits_psum_global = num_sram_bits_output * (2 * num_input_blocks - 1)
    # Each output tile reads the input from the global buffer. SV consumes QK from that buffer.
    num_output_tiles_per_bank = _ceil_div(N_bank, topology.num_pu_rows)
    num_sram_WR = num_sram_bits_psum_local + num_sram_bits_psum_global
    num_sram_RD = num_sram_WR + num_sram_bits_input * num_output_tiles_per_bank
    if op.kind == "sv":
        num_sram_RD += num_sram_bits_output
    else:
        num_sram_WR += num_sram_bits_input

    # Convert pJ to mJ.
    channel_energy = GddrPimEnergy(
        dram=(dram_ACT * energy.ACT + dram_RD_PIM * energy.RD_PIM + dram_WR_PIM * energy.WR_PIM
              + topology.external_io_width * (dram_RD * energy.RD + dram_WR * energy.WR)) / 1e9,
        sram=(num_sram_RD * energy.sram_RD + num_sram_WR * energy.sram_WR) / 1e9,
        compute_pu=op.macs * energy.PU_MAC / 1e9,
        dq=dq_bits * energy.dq / 1e9,
    )
    return GddrPimChannelEstimate(latency, channel_energy, N_bank, num_input_blocks, num_output_blocks,
                              num_weight_loads, num_weight_rows, num_psum_transfers, num_spill_transfers)


def estimate_gddr_pim_gemm_per_channel(
    op: MatmulOperation, config: GddrPimConfig, *, element_width: int = 16,
) -> GddrPimChannelEstimate:
    """Estimate a projection GEMM whose K and N already describe one channel."""
    if op.kind != "gemm":
        raise ValueError("GDDR/LPDDR PIM GEMM requires a projection operation")
    return _estimate_channel(op, config, element_width)


def _resolve_tp(config: GddrPimConfig, TP: int | None) -> int:
    if TP is None:
        return config.topology.num_channels
    if type(TP) is not int or not 1 <= TP <= config.topology.num_channels:
        raise ValueError("GDDR/LPDDR PIM TP must be between one and the number of channels")
    return TP


def _partition_dimension(size: int, partitions: int) -> tuple[tuple[int, int], ...]:
    base, remainder = divmod(size, partitions)
    return tuple((extent, count) for extent, count in ((base + 1, remainder), (base, partitions - remainder))
                 if extent and count)


def evaluate_gddr_pim_gemm_performance(
    op: MatmulOperation, config: GddrPimConfig, *, TP: int | None = None, element_width: int = 16,
) -> GddrPimGemmPerformance:
    """Estimate a representative equal-sized projection shard on all channels."""
    tp = _resolve_tp(config, TP)
    target = sqrt(tp * op.N / op.K)
    factors = (count for count in range(1, min(tp, op.N) + 1)
               if tp % count == 0 and tp // count <= op.K)
    TP_N = min(factors, key=lambda count: abs(count - target), default=0)
    if not TP_N:
        raise ValueError("GDDR/LPDDR PIM TP cannot split this GEMM into nonempty channel shards")
    TP_K = tp // TP_N
    K, N = op.K // TP_K, op.N // TP_N
    shard = MatmulOperation(op.name, op.kind, op.B, op.M, K, N)
    estimate = estimate_gddr_pim_gemm_per_channel(shard, config, element_width=element_width)
    energy = GddrPimEnergy.sum_channels(((estimate.energy, tp),))
    return GddrPimGemmPerformance(TP_K, TP_N, (GddrPimGemmShard(K, N, tp, estimate),), estimate.latency, energy)
