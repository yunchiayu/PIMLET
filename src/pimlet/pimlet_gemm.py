"""Analytical FP16 projection GEMM on GDDR channels."""

from dataclasses import dataclass, replace
from math import sqrt

from .pimlet_config import PimletConfig
from workload.workload import LayerGemm, MatmulOperation


@dataclass(frozen=True)
class GemmMapping:
    """Nominal tile sizes, common per-bank N, and block traversal counts.

    T_K counts tiles per K super-tile. ST_K and ST_N count K super-tiles
    and N tiles per Wgt block. OST_N counts Out super-tiles per Out block.
    IB_M, IB_K, and OB_N count M super-blocks, In blocks, and Out blocks.
    """

    N_bank: int
    M_tile: int
    K_tile: int
    N_tile: int
    T_K: int
    ST_K: int
    ST_N: int
    OST_N: int
    K_in_block: int
    N_out_block: int
    IB_M: int
    IB_K: int
    OB_N: int


@dataclass(frozen=True)
class GemmLatency:
    """Per-channel service times in ns."""

    write_input_to_gb: float
    weight_load: float         # Base weight prefetch service.
    row_switch_penalty: float  # Exposed row-switch time on the DRAM path.
    PU_compute_overhead: float
    psum_gemm_to_gb: float
    psum_gb_to_gemm: float
    output_gb_to_dram: float  # Completed output to DRAM, including row waits.
    output_dram_to_gb: float  # Completed output restored from DRAM, including row waits.
    mode_switch_penalty: float
    write_output_to_host: float  # GB-out drain via RD_GB.

    @property
    def total(self) -> float:
        total_time = (
            self.write_input_to_gb
            + self.weight_load
            + self.row_switch_penalty
            + self.PU_compute_overhead
            + self.psum_gemm_to_gb
            + self.psum_gb_to_gemm
            + self.output_gb_to_dram
            + self.output_dram_to_gb
            + self.mode_switch_penalty
            + self.write_output_to_host
        )  # ns
        return total_time


@dataclass(frozen=True)
class GemmEnergy:
    """GEMM energy in mJ, with separate chiplet and external I/O terms."""

    dram: float
    sram: float
    pu_compute: float
    chiplet: float
    dq: float

    @property
    def total(self) -> float:
        return self.dram + self.sram + self.pu_compute + self.chiplet + self.dq


@dataclass(frozen=True)
class GemmEstimate:
    """Mapping, latency, and energy for a GEMM on one channel."""

    operation: MatmulOperation
    mapping: GemmMapping
    latency: GemmLatency
    energy: GemmEnergy


def _ceil_div(size: int, step: int) -> int:
    return (size + step - 1) // step


def _map_gemm(
    op: MatmulOperation, channel: PimletConfig, element_width: int, *, N_tile: int,
) -> GemmMapping:
    """Map one channel's projection with N_tile active PU rows.

    Nominal tensor shapes for one GEMM product, in elements:

    Input (M, K):
        in_tile: (M_tile, K_tile)
        in_super_tile: (M_tile, T_K * K_tile)
        in_block: (M_tile, K_in_block)
        in_super_block: (M_tile, op.K)

    Weight (K, N), per bank:
        wgt_tile: (K_tile, N_tile)
        wgt_super_tile: (T_K * K_tile, N_tile)
        wgt_block: (K_in_block, ST_N * N_tile)
        wgt_super_block: (K_in_block, N_out_block)

    Output (M, N), per bank:
        out_tile: (M_tile, N_tile)
        out_super_tile: (M_tile, ST_N * N_tile)
        out_block: (M_tile, N_out_block)
        out_super_block: (M_tile, N_bank)

    Use the same ceiling-rounded N_bank for all banks. Clip partial tiles
    and blocks to their extents within the modeled bank. Capacity checks
    use bits and count the payload across all banks sharing GB-out.
    """
    topology = channel.topology
    # Buffer capacities are configured in DRAM rows. Convert them to bits.
    gb_in = topology.input_global_buffer_rows * topology.row_buffer_size
    gb_out = topology.output_global_buffer_rows * topology.row_buffer_size
    lb_wgt = topology.weight_local_buffer_rows * topology.row_buffer_size
    M_tile = min(op.M, topology.input_global_buffer_rows)
    # One internal transfer supplies this many FP16 elements along K.
    K_tile = topology.internal_io_width // element_width
    in_tile = M_tile * K_tile * element_width
    wgt_tile = K_tile * N_tile * element_width
    # GB-out holds one Out tile from each bank at the same N position.
    out_tile = M_tile * N_tile * element_width * topology.banks_per_pimlet

    # Pack whole Wgt tiles in a DRAM row when possible. A wider tile uses
    # multiple rows with T_K = 1 and must fit in LB-wgt after prefetch.
    T_K = min(max(topology.row_buffer_size // wgt_tile, 1), gb_in // in_tile)
    if T_K < 1:
        raise ValueError("GB-in must fit one In tile")

    in_super_tile = T_K * in_tile
    wgt_super_tile = T_K * wgt_tile
    # Count K super-tiles that fit in GB-in and in one LB-wgt slot for one N tile.
    ST_K = min(gb_in // in_super_tile, lb_wgt // wgt_super_tile)
    # Count N tile positions that fit across the banks sharing GB-out.
    OT_N = gb_out // out_tile
    if ST_K < 1 or OT_N < 1:
        raise ValueError("LB-wgt must fit one Wgt super-tile and GB-out one Out tile")

    # Each N tile needs ST_K Wgt super-tiles in LB-wgt and one Out tile in GB-out.
    ST_N = min(OT_N, lb_wgt // (ST_K * wgt_super_tile))
    # An Out super-tile holds ST_N Out tiles. Count how many fit in GB-out.
    OST_N = max(gb_out // (ST_N * out_tile), 1)
    K_in_block = ST_K * T_K * K_tile
    N_out_block = OST_N * ST_N * N_tile
    # Use the same ceiling-rounded output width on all banks.
    N_bank = _ceil_div(op.N, topology.banks_per_channel)
    # Round up each count to include the final partial group on that axis.
    IB_M = _ceil_div(op.M, M_tile)           # M super-blocks of input rows.
    IB_K = _ceil_div(op.K, K_in_block)       # In blocks along the K reduction axis.
    OB_N = _ceil_div(N_bank, N_out_block)    # Out blocks along N within one bank.

    return GemmMapping(
        N_bank, M_tile, K_tile, N_tile, T_K, ST_K, ST_N, OST_N,
        K_in_block, N_out_block, IB_M, IB_K, OB_N,
    )


def _estimate_gemm_latency(
    op: MatmulOperation,
    channel: PimletConfig,
    mapping: GemmMapping,
    element_width: int,
) -> GemmLatency:
    topology, timing = channel.topology, channel.timing
    B, M, K, N = op.B, op.M, op.K, op.N
    N_bank = mapping.N_bank
    banks_per_pu = topology.banks_per_pu
    # Host transfers are rounded to whole external bursts for each product.
    host_burst_elements = topology.external_io_width // element_width
    host_burst_time = topology.external_io_width / topology.external_bandwidth
    num_input_bursts = B * _ceil_div(M * K, host_burst_elements)
    num_output_bursts = B * _ceil_div(M * N, host_burst_elements)

    # Pack each bank's weight stream before rounding to an internal transfer.
    bursts_per_row = _ceil_div(topology.row_buffer_size, topology.internal_io_width)
    weight_load = B * mapping.IB_M * banks_per_pu * _ceil_div(K * N_bank, mapping.K_tile)
    weight_rows = _ceil_div(weight_load, bursts_per_row)
    weight_rows_per_bank = _ceil_div(weight_load // banks_per_pu, bursts_per_row)
    num_mode_switches = 2 * _ceil_div(weight_rows_per_bank, topology.weight_local_buffer_rows)

    # Double-buffered tile service exposes only compute time beyond weight loading.
    pu_rows = topology.num_gemm_rows
    feed_time = (mapping.M_tile + timing.reset_cycles) * timing.logic_cycle
    load_time = min(N_bank, pu_rows) * timing.tCCD
    num_pu_tiles = _ceil_div(weight_load, pu_rows)
    PU_compute_overhead = num_pu_tiles * max(0.0, feed_time - load_time)

    # An alternate bank can service one row of GEMM tiles during a row switch.
    tiles_per_row = _ceil_div(bursts_per_row, min(pu_rows, N_bank))
    alternate_bank_service = tiles_per_row * max(feed_time, load_time)
    row_switch_penalty = weight_rows * max(
        0.0, timing.tRowMissRR - alternate_bank_service * (banks_per_pu - 1)
    )

    # GB-in determines how many times PSUMs are saved and restored along K.
    input_gb_elements = topology.input_global_buffer_rows * topology.row_buffer_size // element_width
    num_psum_k_blocks = _ceil_div(K, input_gb_elements // mapping.M_tile)
    num_psum_transfers = B * topology.banks_per_pimlet * M * _ceil_div(N_bank, mapping.K_tile)

    # The output buffer holds PSUMs from every bank assigned to a PIMLET.
    output_gb_elements = topology.output_global_buffer_rows * topology.row_buffer_size // element_width
    output_span = max(1, output_gb_elements // (mapping.M_tile * topology.banks_per_pimlet))
    num_spilled_n_blocks = _ceil_div(N_bank, output_span) - 1
    num_spill_transfers = B * banks_per_pu * _ceil_div(M * N_bank, mapping.K_tile) * num_spilled_n_blocks
    spill_rows = _ceil_div(num_spill_transfers, bursts_per_row)
    spill_transfer_time = num_spill_transfers * timing.logic_cycle
    alternate_spill_service = spill_transfer_time * (banks_per_pu - 1)

    return GemmLatency(
        write_input_to_gb=num_input_bursts * host_burst_time,
        weight_load=weight_load * timing.tCCD,
        row_switch_penalty=row_switch_penalty,
        PU_compute_overhead=PU_compute_overhead,
        psum_gemm_to_gb=num_psum_transfers * num_psum_k_blocks * timing.logic_cycle,
        psum_gb_to_gemm=num_psum_transfers * (num_psum_k_blocks - 1) * timing.logic_cycle,
        output_gb_to_dram=spill_transfer_time + max(
            0.0, spill_rows * timing.tRowMissWR - alternate_spill_service
        ),
        output_dram_to_gb=spill_transfer_time + max(
            0.0, spill_rows * timing.tRowMissRR - alternate_spill_service
        ),
        mode_switch_penalty=num_mode_switches * timing.tMODCH,
        write_output_to_host=num_output_bursts * host_burst_time,
    )


def _estimate_gemm_energy(
    op: MatmulOperation,
    channel: PimletConfig,
    mapping: GemmMapping,
    element_width: int,
    *,
    latency_total: float,
) -> GemmEnergy:
    topology, coeff = channel.topology, channel.energy
    B, M, K, N = op.B, op.M, op.K, op.N
    banks_per_pu = topology.banks_per_pu
    num_pus = topology.banks_per_channel // banks_per_pu
    pimlets = topology.pimlets_per_channel

    # DRAM command energy (pJ).
    bursts_per_row = topology.row_buffer_size // topology.internal_io_width
    weight_bursts = B * mapping.IB_M * banks_per_pu * _ceil_div(K * mapping.N_bank, mapping.K_tile)
    weight_RD_PIM = weight_bursts * num_pus * topology.internal_io_width
    weight_ACT = _ceil_div(weight_bursts, bursts_per_row) * num_pus

    output_gb_elements = topology.output_global_buffer_rows * topology.row_buffer_size // element_width
    output_span = max(1, output_gb_elements // (mapping.M_tile * topology.banks_per_pimlet))
    num_spilled_n_blocks = _ceil_div(mapping.N_bank, output_span) - 1
    spill_bursts = B * banks_per_pu * _ceil_div(M * mapping.N_bank, mapping.K_tile) * num_spilled_n_blocks
    spill_transfer = spill_bursts * num_pus * topology.internal_io_width
    spill_ACT = 2 * _ceil_div(spill_bursts, bursts_per_row) * num_pus

    host_burst_elements = topology.external_io_width // element_width
    host_WR_GB = B * _ceil_div(M * K, host_burst_elements) * topology.external_io_width
    host_RD = B * _ceil_div(M * N, host_burst_elements) * topology.external_io_width
    # Charge completed host output as a DRAM read.
    dram_energy = (
        (weight_ACT + spill_ACT) * coeff.ACT
        + weight_RD_PIM * coeff.RD_PIM
        + spill_transfer * (coeff.RD_PIM + coeff.WR_PIM)
        + host_RD * coeff.RD
        + latency_total * pimlets * coeff.ACT_STBY
    )

    # SRAM energy (pJ). Input is broadcast once for each occupied row tile on a bank.
    input_size = B * M * K * element_width
    output_size = B * M * N * element_width
    num_n_tiles = _ceil_div(mapping.N_bank, min(topology.num_gemm_rows, mapping.N_bank))
    num_sram_write_bits_input_to_GB = input_size * pimlets
    num_bits_input_from_GB_to_PU = input_size * num_n_tiles * banks_per_pu * pimlets
    num_bits_psum_gemm_buffer = input_size * _ceil_div(N, mapping.K_tile)

    input_gb_elements = topology.input_global_buffer_rows * topology.row_buffer_size // element_width
    num_psum_k_blocks = _ceil_div(K, input_gb_elements // mapping.M_tile)
    num_bits_psum_gemm_to_gb = output_size * num_psum_k_blocks
    num_bits_psum_gb_to_gemm = output_size * (num_psum_k_blocks - 1)
    num_sram_bidirectional_bits = (
        weight_RD_PIM + num_bits_psum_gemm_buffer
        + num_bits_psum_gemm_to_gb + num_bits_psum_gb_to_gemm
    )
    num_sram_rd_bits = num_sram_bidirectional_bits + num_bits_input_from_GB_to_PU
    num_sram_wr_bits = num_sram_bidirectional_bits + num_sram_write_bits_input_to_GB
    sram_energy = num_sram_rd_bits * coeff.sram_RD + num_sram_wr_bits * coeff.sram_WR

    # PU, chiplet, and DQ energy (pJ).
    compute_pu_energy = op.macs * coeff.mac
    num_host_bits = host_WR_GB + host_RD
    chiplet_energy = (
        (weight_RD_PIM + spill_transfer + host_RD) * coeff.bank_center_RD
        + spill_transfer * coeff.bank_center_WR
        + num_host_bits * ((pimlets - 1) / 2) * coeff.center_to_center
    )
    if banks_per_pu == 1:
        chiplet_energy += (
            (num_bits_input_from_GB_to_PU + num_bits_psum_gb_to_gemm) * coeff.center_to_compute
            + num_bits_psum_gemm_to_gb * coeff.compute_to_center
        )
    dq_energy = num_host_bits * coeff.dq

    # Convert pJ to mJ.
    return GemmEnergy(
        dram=dram_energy / 1e9, sram=sram_energy / 1e9, pu_compute=compute_pu_energy / 1e9,
        chiplet=chiplet_energy / 1e9, dq=dq_energy / 1e9,
    )


def estimate_pimlet_gemm(
    op: MatmulOperation, channel: PimletConfig, *, element_width: int
) -> GemmEstimate:
    """Estimate one FP16 projection assigned to a GDDR channel."""
    if not isinstance(op, MatmulOperation) or op.kind != "gemm":
        raise ValueError("Expected a projection GEMM")
    if type(element_width) is not int or element_width != 16:
        raise ValueError("PIMLET projection GEMM requires 16-bit FP16 elements")

    topology = channel.topology
    N_bank = _ceil_div(op.N, topology.banks_per_channel)
    M_tile = min(op.M, topology.input_global_buffer_rows)
    gb_out = topology.output_global_buffer_rows * topology.row_buffer_size
    lb_wgt = topology.weight_local_buffer_rows * topology.row_buffer_size

    max_N_tile = min(
        topology.num_gemm_rows,
        N_bank,
        lb_wgt // topology.internal_io_width,  # One weight burst per output column.
        gb_out // (M_tile * element_width * topology.banks_per_pimlet),
    )
    if max_N_tile < 1:
        raise ValueError("LB-wgt must fit one Wgt tile and GB-out one Out tile")

    mapping = _map_gemm(op, channel, element_width, N_tile=max_N_tile)
    latency = _estimate_gemm_latency(op, channel, mapping, element_width)
    energy = _estimate_gemm_energy(
        op, channel, mapping, element_width, latency_total=latency.total,
    )
    return GemmEstimate(op, mapping, latency, energy)



@dataclass(frozen=True)
class GemmPerformance:
    """Partitioned GEMM with critical-channel latency and all-channel energy."""

    operation: MatmulOperation
    TP_K: int  # Partitions along the reduction axis.
    TP_N: int  # Partitions along the output axis.
    critical_channel: GemmEstimate
    energy: GemmEnergy

    @property
    def latency(self) -> GemmLatency:
        return self.critical_channel.latency


def evaluate_gemm_performance(
    op: MatmulOperation, channel: PimletConfig, *, TP: int, element_width: int
) -> GemmPerformance:
    """Split an FP16 projection across TP channels and evaluate their concurrent work.

    Every channel uses one equally sized K-by-N weight shard. Shard
    dimensions use integer division and energy scales by the channel count.
    Inter-channel partial-sum reduction is outside this estimate.
    """
    if not isinstance(op, MatmulOperation) or op.kind != "gemm":
        raise ValueError("Expected a projection GEMM")
    if type(TP) is not int or TP < 1 or channel.topology.num_channels % TP:
        raise ValueError("TP must be a positive divisor of num_channels")

    target_TP_N = sqrt(TP * op.N / op.K)
    candidates = (
        parts for parts in range(1, min(TP, op.N) + 1)
        if TP % parts == 0 and TP // parts <= op.K
    )
    TP_N = min(candidates, key=lambda parts: abs(parts - target_TP_N), default=0)
    if not TP_N:
        raise ValueError("TP cannot split this GEMM into nonempty channel shards")
    TP_K = TP // TP_N

    shard = replace(op, K=op.K // TP_K, N=op.N // TP_N)
    estimate = estimate_pimlet_gemm(shard, channel, element_width=element_width)
    energy = GemmEnergy(
        dram=TP * estimate.energy.dram,
        sram=TP * estimate.energy.sram,
        pu_compute=TP * estimate.energy.pu_compute,
        chiplet=TP * estimate.energy.chiplet,
        dq=TP * estimate.energy.dq,
    )
    return GemmPerformance(op, TP_K, TP_N, estimate, energy)



@dataclass(frozen=True)
class SegmentedGemmPerformance:
    """Sequential segments of one logical GEMM on the same channels."""

    name: str
    segments: tuple[GemmPerformance, ...]

    @property
    def latency_total(self) -> float:
        return sum(segment.latency.total for segment in self.segments)

    @property
    def energy(self) -> GemmEnergy:
        return GemmEnergy(
            dram=sum(segment.energy.dram for segment in self.segments),
            sram=sum(segment.energy.sram for segment in self.segments),
            pu_compute=sum(segment.energy.pu_compute for segment in self.segments),
            chiplet=sum(segment.energy.chiplet for segment in self.segments),
            dq=sum(segment.energy.dq for segment in self.segments),
        )

    @property
    def energy_total(self) -> float:
        return self.energy.total


def evaluate_segmented_gemm_performance(
    op: LayerGemm, channel: PimletConfig, *, TP: int, element_width: int,
) -> SegmentedGemmPerformance:
    """Run each segment across the same TP channels and retain its result."""
    if not op.segments:
        raise ValueError("A logical GEMM requires at least one segment")
    segments = tuple(
        evaluate_gemm_performance(segment, channel, TP=TP, element_width=element_width)
        for segment in op.segments
    )
    return SegmentedGemmPerformance(op.name, segments)
