"""Analytical HP and SP decode attention on one GDDR PIMLET device."""

from dataclasses import dataclass, fields, replace

from workload.workload import DecodeAttentionOperations, MatmulOperation, VectorOperation

from .pimlet_config import PimletConfig, PimletTopology


@dataclass(frozen=True)
class AttentionMatmulLatency:
    """QK or SV latency components on a single channel, in ns."""

    write_kv_to_dram: float
    write_input_to_gb: float
    weight_load: float
    row_switch_penalty: float
    PU_compute_overhead: float
    psum_gemm_to_gb: float
    psum_gb_to_gemm: float
    psum_gemm_to_dram: float
    psum_write_penalty: float
    psum_dram_to_gemm: float
    psum_read_penalty: float
    mode_switch_penalty: float
    reduce_partial_outputs: float
    write_output_to_host: float

    @property
    def total(self) -> float:
        return (
            self.write_kv_to_dram + self.write_input_to_gb
            + self.weight_load + self.row_switch_penalty + self.PU_compute_overhead
            + self.psum_gemm_to_gb + self.psum_gb_to_gemm
            + self.psum_gemm_to_dram + self.psum_write_penalty
            + self.psum_dram_to_gemm + self.psum_read_penalty
            + self.mode_switch_penalty + self.reduce_partial_outputs + self.write_output_to_host
        )


@dataclass(frozen=True)
class AttentionSoftmaxLatency:
    """Raw softmax time and exposed terms on the attention path, in ns."""

    total: float
    local_softmax: float
    non_overlap_time_qk: float
    non_overlap_time_sv: float
    max_gather: float
    max_scatter: float
    sum_gather: float
    sum_scatter: float

    @property
    def collectives(self) -> float:
        return self.max_gather + self.max_scatter + self.sum_gather + self.sum_scatter

    @property
    def non_overlap_local_softmax(self) -> float:
        return self.non_overlap_time_qk + self.non_overlap_time_sv

    @property
    def exposed(self) -> float:
        return self.non_overlap_local_softmax + self.collectives


@dataclass(frozen=True)
class AttentionEnergy:
    """Modeled phase energy in mJ."""

    dram: float
    sram: float
    pu_compute: float
    simd: float
    chiplet: float
    dq: float

    @property
    def total(self) -> float:
        return self.dram + self.sram + self.pu_compute + self.simd + self.chiplet + self.dq


@dataclass(frozen=True)
class AttentionMatmulEstimate:
    latency: AttentionMatmulLatency
    energy: AttentionEnergy


@dataclass(frozen=True)
class AttentionSoftmaxEstimate:
    latency: AttentionSoftmaxLatency
    energy: AttentionEnergy


_EXCLUDED_SOFTMAX = AttentionSoftmaxEstimate(
    latency=AttentionSoftmaxLatency(
        total=0, local_softmax=0, non_overlap_time_qk=0, non_overlap_time_sv=0,
        max_gather=0, max_scatter=0, sum_gather=0, sum_scatter=0,
    ),
    energy=AttentionEnergy(dram=0, sram=0, pu_compute=0, simd=0, chiplet=0, dq=0),
)


@dataclass(frozen=True)
class AttentionEstimate:
    """Critical-path latency and dynamic energy for attention on one channel."""

    channel_heads: int
    qk: AttentionMatmulEstimate
    softmax: AttentionSoftmaxEstimate
    sv: AttentionMatmulEstimate

    @property
    def latency_total(self) -> float:
        return self.qk.latency.total + self.softmax.latency.exposed + self.sv.latency.total

    @property
    def energy(self) -> AttentionEnergy:
        return _sum_energy(((1, self.qk.energy), (1, self.softmax.energy), (1, self.sv.energy)))


@dataclass(frozen=True)
class AttentionPerformance:
    """TP-level attention latency and energy for the selected mapping."""

    mapping: str
    TP: int
    active_channels: int
    critical_channel: AttentionEstimate
    qk: AttentionMatmulEstimate
    softmax: AttentionSoftmaxEstimate
    sv: AttentionMatmulEstimate
    candidate_latencies: tuple[tuple[str, float | None], ...] = ()
    buffer_fits: bool = True

    @property
    def critical_channel_heads(self) -> int:
        return self.critical_channel.channel_heads

    @property
    def latency_total(self) -> float:
        return self.critical_channel.latency_total

    @property
    def energy(self) -> AttentionEnergy:
        return _sum_energy(((1, self.qk.energy), (1, self.softmax.energy), (1, self.sv.energy)))


def _ceil_div(size: int, step: int) -> int:
    return (size + step - 1) // step


def _split_counts(size: int, parts: int) -> tuple[tuple[int, int], ...]:
    """Return (items per part, number of parts) for nonempty groups, busiest first."""
    base, extra = divmod(size, parts)
    return tuple((items, count) for items, count in ((base + 1, extra), (base, parts - extra))
                 if items and count)


def _sum_energy(estimates: tuple[tuple[int, AttentionEnergy], ...]) -> AttentionEnergy:
    return AttentionEnergy(**{
        term.name: sum(count * getattr(energy, term.name) for count, energy in estimates)
        for term in fields(AttentionEnergy)
    })


def _psum_block_counts(M, K, N_bank, topology: PimletTopology, element_width):
    """Return K and per-bank N block counts for PSUM service."""
    row_elements = topology.row_buffer_size // element_width
    resident_m = min(M, topology.input_global_buffer_rows)
    K_block = topology.input_global_buffer_rows * row_elements // resident_m
    N_block = topology.output_global_buffer_rows * row_elements // (resident_m * topology.banks_per_pimlet)
    if not K_block or not N_block:
        raise ValueError("Attention buffers must fit at least one element per resident row and bank")
    return _ceil_div(K, K_block), _ceil_div(N_bank, N_block)


def _estimate_attention_matmul_latency(
    op: MatmulOperation, config: PimletConfig, *, num_heads: int, scheduled_heads: int,
    local_length: int, active_pimlets: int, element_width: int,
) -> AttentionMatmulLatency:
    topology, timing = config.topology, config.timing
    M = op.M
    is_qk = op.kind == "qk"
    head_dim = op.K if is_qk else op.N
    banks = topology.banks_per_pimlet
    banks_per_pu = topology.banks_per_pu
    pim_burst_elements = topology.internal_io_width // element_width
    host_burst_elements = topology.external_io_width // element_width
    row_elements = topology.row_buffer_size // element_width
    row_transfers = row_elements // pim_burst_elements
    host_transfer_time = topology.external_io_width / topology.external_bandwidth

    K, N = (head_dim, local_length) if is_qk else (local_length, head_dim)
    N_bank = _ceil_div(N, banks)
    num_m_passes = _ceil_div(M, topology.input_global_buffer_rows)
    num_k_blocks, num_n_blocks = _psum_block_counts(M, K, N_bank, topology, element_width)

    # Cache loads on the PU path and double-buffer mode changes.
    weight_load = num_m_passes * scheduled_heads * banks_per_pu * _ceil_div(K * N, banks * pim_burst_elements)
    num_weight_rows = _ceil_div(_ceil_div(weight_load, banks_per_pu), row_transfers)
    num_prefetch_groups = _ceil_div(num_weight_rows, topology.weight_local_buffer_rows)

    # QK limits the tile by the number of key vectors that fit in one DRAM row.
    tile_N = min(topology.num_gemm_rows, N_bank)
    if is_qk:
        key_vectors_per_row = max(1, row_elements // head_dim)
        tile_N = min(tile_N, key_vectors_per_row)
        # Use the nominal row-limited width to estimate overlap with input feeding.
        load_N = min(topology.num_gemm_rows, key_vectors_per_row)
    else:
        load_N = tile_N
    load_time = load_N * timing.tCCD
    feed_time = (min(M, topology.input_global_buffer_rows) + timing.reset_cycles) * timing.logic_cycle
    tiles_per_row = _ceil_div(row_elements, pim_burst_elements * tile_N)
    row_read_time = tiles_per_row * max(load_time, feed_time)
    row_switch_time = max(0, timing.tRowMissRR - row_read_time * (banks_per_pu - 1))
    num_row_switches = _ceil_div(weight_load, row_transfers)
    num_pu_tiles = _ceil_div(weight_load, topology.num_gemm_rows)

    # Local accumulator traffic uses shared logic-cycle transfer slots.
    psum_transfers = scheduled_heads * banks * M * _ceil_div(N_bank, pim_burst_elements)
    spill_transfers = (
        scheduled_heads * banks_per_pu * _ceil_div(M * N_bank, pim_burst_elements) * (num_n_blocks - 1)
    )
    spill_time = spill_transfers * timing.logic_cycle
    spill_rows = _ceil_div(spill_transfers, row_transfers)
    hidden_spill_time = spill_time * (banks_per_pu - 1)

    vector_transfers = num_heads * _ceil_div(M * head_dim, host_burst_elements)
    return AttentionMatmulLatency(
        write_kv_to_dram=num_heads * _ceil_div(head_dim, host_burst_elements) * host_transfer_time,
        write_input_to_gb=vector_transfers * host_transfer_time if is_qk else 0,
        weight_load=weight_load * timing.tCCD,
        row_switch_penalty=num_row_switches * row_switch_time,
        PU_compute_overhead=num_pu_tiles * max(0, feed_time - load_time),
        psum_gemm_to_gb=psum_transfers * num_k_blocks * timing.logic_cycle,
        psum_gb_to_gemm=psum_transfers * (num_k_blocks - 1) * timing.logic_cycle,
        psum_gemm_to_dram=spill_time,
        psum_write_penalty=max(0, spill_rows * timing.tRowMissWR - hidden_spill_time),
        psum_dram_to_gemm=spill_time,
        psum_read_penalty=max(0, spill_rows * timing.tRowMissRR - hidden_spill_time),
        mode_switch_penalty=2 * num_prefetch_groups * timing.tMODCH,
        reduce_partial_outputs=(active_pimlets - 1) * vector_transfers * timing.tCCD if not is_qk else 0,
        write_output_to_host=vector_transfers * host_transfer_time if not is_qk else 0,
    )


def _estimate_attention_matmul_energy(
    op: MatmulOperation, num_heads: int, config: PimletConfig, mapping: str, element_width: int
) -> AttentionEnergy:
    """Price one channel's dynamic energy from at most two local work groups."""
    topology, coeff = config.topology, config.energy
    M = op.M
    is_qk = op.kind == "qk"
    L, head_dim = (op.N, op.K) if is_qk else (op.K, op.N)
    num_pimlets = topology.pimlets_per_channel
    banks = topology.banks_per_pimlet
    banks_per_pu = topology.banks_per_pu
    num_pus = banks // banks_per_pu
    pim_burst_elements = topology.internal_io_width // element_width
    host_burst_elements = topology.external_io_width // element_width
    row_transfers = topology.row_buffer_size // topology.internal_io_width
    num_m_passes = _ceil_div(M, topology.input_global_buffer_rows)
    if mapping == "sp":
        groups = tuple((num_heads, length, count) for length, count in _split_counts(L, num_pimlets))
        active_pimlets = min(L, num_pimlets)
        max_length = _ceil_div(L, num_pimlets)
    else:
        groups = tuple((heads, L, count) for heads, count in _split_counts(num_heads, num_pimlets))
        active_pimlets = min(num_heads, num_pimlets)
        max_length = L

    # DRAM activity sums the rounded commands across the active PUs.
    num_weight_loads = num_weight_acts = num_spill_transfers = num_spill_acts = 0
    for heads, length, count in groups:
        weight_loads = num_m_passes * heads * banks_per_pu * _ceil_div(
            head_dim * length, banks * pim_burst_elements
        )
        K, N = (head_dim, length) if is_qk else (length, head_dim)
        N_bank = _ceil_div(N, banks)
        _, num_n_blocks = _psum_block_counts(M, K, N_bank, topology, element_width)
        spill_transfers = heads * banks_per_pu * _ceil_div(M * N_bank, pim_burst_elements) * (num_n_blocks - 1)
        num_weight_loads += count * weight_loads * num_pus
        num_weight_acts += count * _ceil_div(weight_loads, row_transfers) * num_pus
        num_spill_transfers += count * spill_transfers * num_pus
        num_spill_acts += count * _ceil_div(spill_transfers, row_transfers) * num_pus

    kv_write_bits = num_heads * _ceil_div(head_dim, host_burst_elements) * topology.external_io_width
    weight_RD_PIM = num_weight_loads * topology.internal_io_width
    spill_bits = num_spill_transfers * topology.internal_io_width
    dram_energy = num_weight_acts * coeff.ACT + kv_write_bits * coeff.WR + weight_RD_PIM * coeff.RD_PIM
    if is_qk:
        # Charge QK spill commands in addition to base DRAM activity.
        dram_energy += 2 * num_spill_acts * coeff.ACT + spill_bits * (coeff.RD_PIM + coeff.WR_PIM)

    # Count SRAM accumulator traffic at sequence-vector granularity.
    vector_bits = num_heads * M * head_dim * element_width
    score_bits = num_heads * M * L * element_width
    if is_qk:
        sequence_counts = _split_counts(L, num_pimlets) if mapping == "sp" else ((L, 1),)
        num_n_tiles = sum(count * _ceil_div(_ceil_div(length, banks), topology.num_gemm_rows)
                          for length, count in sequence_counts)
        num_sram_write_bits_input_to_GB = vector_bits * (active_pimlets if mapping == "sp" else 1)
        num_bits_input_from_GB_to_PU = vector_bits * num_n_tiles * banks_per_pu
        num_bits_psum_gemm_buffer = vector_bits * sum(
            count * _ceil_div(length, pim_burst_elements) for length, count in sequence_counts
        )
        num_k_blocks, _ = _psum_block_counts(M, head_dim, _ceil_div(max_length, banks), topology, element_width)
        num_bits_psum_gemm_to_gb = score_bits * num_k_blocks
        num_bits_psum_gb_to_gemm = score_bits * (num_k_blocks - 1)
        num_bits_output_from_GB = 0
    else:
        N_bank = _ceil_div(head_dim, banks)
        num_sram_write_bits_input_to_GB = 0
        num_bits_input_from_GB_to_PU = score_bits * _ceil_div(N_bank, topology.num_gemm_rows) * banks_per_pu
        num_bits_psum_gemm_buffer = score_bits * _ceil_div(head_dim, pim_burst_elements)
        sequence_counts = _split_counts(L, num_pimlets) if mapping == "sp" else ((L, 1),)
        num_k_blocks = sum(
            count * _psum_block_counts(M, length, N_bank, topology, element_width)[0]
            for length, count in sequence_counts
        )
        num_bits_psum_gemm_to_gb = vector_bits * num_k_blocks
        num_bits_psum_gb_to_gemm = vector_bits * (num_k_blocks - sum(count for _, count in sequence_counts))
        # Read the local outputs participating in the SP reduction and host drain.
        num_bits_output_from_GB = vector_bits * (active_pimlets if mapping == "sp" else 1)

    bidirectional_bits = weight_RD_PIM + num_bits_psum_gemm_buffer + num_bits_psum_gemm_to_gb + num_bits_psum_gb_to_gemm
    sram_RD = bidirectional_bits + num_bits_input_from_GB_to_PU + num_bits_output_from_GB
    sram_WR = bidirectional_bits + num_sram_write_bits_input_to_GB
    sram_energy = sram_RD * coeff.sram_RD + sram_WR * coeff.sram_WR

    # One external Q ingress or final O drain per head, even when SP uses four shards.
    host_GB_bits = num_heads * _ceil_div(M * head_dim, host_burst_elements) * topology.external_io_width
    host_bits = kv_write_bits + host_GB_bits
    host_hops = (active_pimlets - 1) / 2
    reduction_link_bits = reduction_adds = 0
    if not is_qk and mapping == "sp":
        host_hops = 0
        reduction_link_bits = vector_bits * active_pimlets * (active_pimlets - 1) // 2
        reduction_adds = num_heads * M * head_dim * (active_pimlets - 1)
    chiplet_energy = (
        (weight_RD_PIM + spill_bits) * coeff.bank_center_RD
        + (kv_write_bits + spill_bits) * coeff.bank_center_WR
        + (host_bits * host_hops + reduction_link_bits) * coeff.center_to_center
    )
    if banks_per_pu == 1:
        # QK and SV both exchange inputs and PSUMs with the separate compute chiplets.
        chiplet_energy += (
            (num_bits_input_from_GB_to_PU + num_bits_psum_gb_to_gemm) * coeff.center_to_compute
            + num_bits_psum_gemm_to_gb * coeff.compute_to_center
        )
    return AttentionEnergy(
        dram=dram_energy / 1e9,
        sram=sram_energy / 1e9,
        pu_compute=(num_heads * M * L * head_dim * coeff.mac) / 1e9,
        simd=(reduction_adds * coeff.simd_ADD) / 1e9,
        chiplet=chiplet_energy / 1e9,
        dq=(host_bits * coeff.dq) / 1e9,
    )


@dataclass(frozen=True)
class _AttentionChannel:
    """The occupancy and mapping shared by the three attention stages."""

    channel_heads: int
    scheduled_heads: int
    local_length: int
    active_pimlets: int
    overlap: bool
    mapping: str


def _estimate_attention_matmul(
    op: MatmulOperation, config: PimletConfig, channel: _AttentionChannel, *, element_width: int,
) -> AttentionMatmulEstimate:
    latency = _estimate_attention_matmul_latency(
        op, config, num_heads=channel.channel_heads, scheduled_heads=channel.scheduled_heads,
        local_length=channel.local_length, active_pimlets=channel.active_pimlets,
        element_width=element_width,
    )
    energy = _estimate_attention_matmul_energy(
        op, channel.channel_heads, config, channel.mapping, element_width,
    )
    return AttentionMatmulEstimate(latency, energy)


def _estimate_attention_softmax(
    op: VectorOperation, config: PimletConfig, channel: _AttentionChannel, *,
    queries_per_kv_head: int, qk_latency: float, sv_latency: float, element_width: int,
) -> AttentionSoftmaxEstimate:
    """Estimate softmax service, overlap, and dynamic energy on one channel."""
    # Each query row uses five service passes. Paired local work can overlap GEMM.
    per_head = (
        5 * queries_per_kv_head * _ceil_div(channel.local_length, config.topology.simd_width)
        * config.timing.logic_cycle
    )
    local = channel.scheduled_heads * per_head
    non_overlap_qk, non_overlap_sv = local, 0
    if channel.overlap:
        tail_heads = channel.scheduled_heads % 2
        paired_time = (channel.scheduled_heads - tail_heads) * per_head
        non_overlap_qk = tail_heads * per_head + max(0, (paired_time - qk_latency) / 2)
        non_overlap_sv = max(0, (paired_time - sv_latency) / 2)
    collective_leg = (
        channel.scheduled_heads * queries_per_kv_head * (channel.active_pimlets - 1)
        * config.timing.logic_cycle
    )
    latency = AttentionSoftmaxLatency(
        total=local + 4 * collective_leg, local_softmax=local,
        non_overlap_time_qk=non_overlap_qk, non_overlap_time_sv=non_overlap_sv,
        max_gather=collective_leg, max_scatter=collective_leg, sum_gather=collective_leg,
        sum_scatter=collective_leg,
    )

    coeff = config.energy
    # All logical scores on the channel contribute energy, including overlapped work.
    num_vectors = channel.channel_heads * queries_per_kv_head
    scores = num_vectors * op.width
    # Charge three reads and two writes per score.
    sram_energy = scores * element_width * (3 * coeff.sram_RD + 2 * coeff.sram_WR)
    simd_energy = scores * (
        coeff.simd_MUL + coeff.simd_ADD + coeff.simd_DIV + coeff.simd_EXP + coeff.simd_COMP
    )
    num_collective_ops = num_vectors * (channel.active_pimlets - 1)
    simd_energy += num_collective_ops * (coeff.simd_COMP + coeff.simd_ADD)
    collective_link_bits = num_collective_ops * 2 * channel.active_pimlets * element_width
    energy = AttentionEnergy(
        dram=0,
        sram=sram_energy / 1e9,
        pu_compute=0,
        simd=simd_energy / 1e9,
        chiplet=collective_link_bits * coeff.center_to_center / 1e9,
        dq=0,
    )
    return AttentionSoftmaxEstimate(latency, energy)


def _estimate_attention_channel(
    ops: DecodeAttentionOperations, config: PimletConfig, channel: _AttentionChannel, *,
    element_width: int, include_softmax: bool,
) -> AttentionEstimate:
    """Estimate the complete attention path for one channel occupancy."""
    qk = _estimate_attention_matmul(ops.qk, config, channel, element_width=element_width)
    sv = _estimate_attention_matmul(ops.sv, config, channel, element_width=element_width)
    softmax = _EXCLUDED_SOFTMAX
    if include_softmax:
        softmax = _estimate_attention_softmax(
            ops.softmax, config, channel, queries_per_kv_head=ops.qk.M,
            qk_latency=qk.latency.total, sv_latency=sv.latency.total, element_width=element_width,
        )
    return AttentionEstimate(channel_heads=channel.channel_heads, qk=qk, softmax=softmax, sv=sv)


def _estimate_attention_candidate(
    ops: DecodeAttentionOperations, config: PimletConfig, *,
    TP: int, mapping: str, element_width: int, include_softmax: bool,
) -> AttentionPerformance | None:
    qk = ops.qk
    topology = config.topology
    num_pimlets = topology.pimlets_per_channel
    channel_counts = _split_counts(qk.B, TP)
    # Each occupancy is (heads on the channel, heads in one PIMLET's queue, channel count).
    if mapping == "hp":
        active_pimlets = 1  # Each KV head uses one PIMLET.
        local_length = qk.N
        occupancies = tuple((heads, _ceil_div(heads, num_pimlets), count) for heads, count in channel_counts)
    elif mapping == "sp":
        active_pimlets = min(qk.N, num_pimlets)
        local_length = _ceil_div(qk.N, num_pimlets)
        occupancies = tuple((heads, heads, count) for heads, count in channel_counts)
    else:
        raise ValueError(f"Unsupported attention mapping: {mapping!r}")

    score_elements = qk.M * local_length
    vector_elements = qk.M * qk.K
    buffer_elements = (
        min(topology.input_global_buffer_rows, topology.output_global_buffer_rows)
        * topology.row_buffer_size // element_width
    )
    buffer_fits = score_elements + vector_elements <= buffer_elements
    # Standalone softmax requires a resident score vector. QK and SV can spill partial sums.
    if include_softmax and not buffer_fits:
        return None
    overlap_fits = 2 * score_elements + vector_elements <= buffer_elements

    channel_estimates = tuple(
        (count, _estimate_attention_channel(
            ops, config,
            _AttentionChannel(
                channel_heads=heads, scheduled_heads=scheduled_heads,
                local_length=local_length, active_pimlets=active_pimlets,
                overlap=scheduled_heads >= 2 and overlap_fits, mapping=mapping,
            ),
            element_width=element_width, include_softmax=include_softmax,
        ))
        for heads, scheduled_heads, count in occupancies
    )

    # HP uses the busiest channel. SP checks both occupancies for an exposed odd tail.
    latency_estimates = tuple(estimate for _, estimate in channel_estimates)
    if mapping == "hp":
        latency_estimates = latency_estimates[:1]
    critical_channel = max(latency_estimates, key=lambda estimate: estimate.latency_total)

    # Report the maximum standalone stage times and the critical path's exposed softmax.
    qk_latency = max((estimate.qk.latency for estimate in latency_estimates), key=lambda latency: latency.total)
    sv_latency = max((estimate.sv.latency for estimate in latency_estimates), key=lambda latency: latency.total)
    softmax_latency = replace(
        critical_channel.softmax.latency, total=max(estimate.softmax.latency.total for estimate in latency_estimates),
    )

    qk_energy = _sum_energy(tuple((count, estimate.qk.energy) for count, estimate in channel_estimates))
    sv_energy = _sum_energy(tuple((count, estimate.sv.energy) for count, estimate in channel_estimates))
    softmax_energy = _sum_energy(tuple((count, estimate.softmax.energy) for count, estimate in channel_estimates))

    # Standby is charged for the configured TP group, including idle channels.
    standby_energy_per_ns = TP * num_pimlets * config.energy.ACT_STBY / 1e9
    qk_energy = replace(qk_energy, dram=qk_energy.dram + standby_energy_per_ns * qk_latency.total)
    sv_energy = replace(sv_energy, dram=sv_energy.dram + standby_energy_per_ns * sv_latency.total)
    if include_softmax:
        exposed_time = max(0, critical_channel.latency_total - qk_latency.total - sv_latency.total)
        softmax_energy = replace(softmax_energy, dram=standby_energy_per_ns * exposed_time)

    return AttentionPerformance(
        mapping=mapping, TP=TP, active_channels=min(qk.B, TP), critical_channel=critical_channel,
        qk=AttentionMatmulEstimate(qk_latency, qk_energy),
        softmax=AttentionSoftmaxEstimate(softmax_latency, softmax_energy),
        sv=AttentionMatmulEstimate(sv_latency, sv_energy), buffer_fits=buffer_fits,
    )


class AttentionCapacityError(ValueError):
    """The attention bundle exceeds the base global-buffer capacity."""


def evaluate_attention_performance(
    ops: DecodeAttentionOperations, config: PimletConfig, *, TP: int,
    element_width: int, mapping: str = "auto", include_softmax: bool = True,
) -> AttentionPerformance:
    """Estimate QK, softmax, and SV on one PIMLET device.

    Supply operations from the same decode context and element_width in bits.
    TP is the channel count. Select "hp" or "sp" to force a mapping, or use
    "auto" to select the lowest-latency mapping. Standalone softmax requires
    a resident score vector. QK and SV can spill partial sums.
    """
    if type(include_softmax) is not bool:
        raise ValueError("include_softmax must be a boolean")
    if type(TP) is not int or TP < 1 or config.topology.num_channels % TP:
        raise ValueError("TP must be a positive divisor of num_channels")
    if mapping not in ("hp", "sp", "auto"):
        raise ValueError("mapping must be 'hp', 'sp', or 'auto'")
    coeff = config.energy
    if None in (coeff.simd_MUL, coeff.simd_ADD, coeff.simd_DIV, coeff.simd_EXP, coeff.simd_COMP):
        raise ValueError("PIMLET attention requires FP16 SIMD energy coefficients")

    modes = ("hp", "sp") if mapping == "auto" else (mapping,)
    evaluations = [
        (mode, _estimate_attention_candidate(
            ops, config, TP=TP, mapping=mode, element_width=element_width,
            include_softmax=include_softmax,
        ))
        for mode in modes
    ]
    candidates = [candidate for _, candidate in evaluations if candidate is not None]
    if not candidates:
        raise AttentionCapacityError("Attention base global-buffer capacity exceeded")
    result = min(candidates, key=lambda candidate: candidate.latency_total)
    if mapping == "auto":
        result = replace(result, candidate_latencies=tuple(
            (mode, candidate.latency_total if candidate is not None else None)
            for mode, candidate in evaluations
        ))
    return result
