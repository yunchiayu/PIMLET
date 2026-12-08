"""Dedicated AttAcc QK and SV on HBM pseudo-channels."""

from dataclasses import dataclass, fields, replace
from typing import Literal

from workload.workload import DecodeAttentionOperations, MatmulOperation

from .config import HbmPimConfig
from .gemm import (
    HbmPimEnergy, HbmPimLatency, HbmPimTraffic, _ceil_div, _estimate_energy,
    _estimate_internal_latency, _extent_counts, _sum_energy, _validate_precision, _validate_tp,
)

AttentionMapping = Literal["hp", "sp"]


@dataclass(frozen=True)
class HbmPimAttentionStackEstimate:
    num_heads: int
    pch_occupancies: tuple[tuple[int, int, int], ...]  # heads per pCH, local tokens, pCH count
    traffic: HbmPimTraffic
    latency: HbmPimLatency
    energy: HbmPimEnergy


@dataclass(frozen=True)
class HbmPimAttentionPhase:
    stacks: tuple[tuple[HbmPimAttentionStackEstimate, int], ...]
    critical_stack: HbmPimAttentionStackEstimate
    energy: HbmPimEnergy

    @property
    def latency(self) -> HbmPimLatency:
        return self.critical_stack.latency


@dataclass(frozen=True)
class HbmPimAttentionPerformance:
    mapping: AttentionMapping
    qk: HbmPimAttentionPhase
    sv: HbmPimAttentionPhase
    buffer_fits: bool
    partial_sv_vectors: int
    final_sv_vectors: int
    candidate_latencies: dict[str, float]

    @property
    def latency_total(self) -> float:
        return self.qk.latency.total + self.sv.latency.total

    @property
    def energy_total(self) -> float:
        return self.qk.energy.total + self.sv.energy.total


def _estimate_pch(
    op: MatmulOperation, config: HbmPimConfig, element_width: int, heads: int, length: int,
) -> tuple[HbmPimLatency, HbmPimTraffic]:
    t = config.topology
    M = op.M
    K, N = (op.K, length) if op.kind == "qk" else (length, op.N)
    burst_elements = t.internal_io_width // element_width
    row_elements = t.row_buffer_size // element_width
    bursts_per_row = t.row_buffer_size // t.internal_io_width
    gb_elements = t.global_buffer_rows * row_elements
    M_resident = min(M, t.global_buffer_rows)
    N_bank = _ceil_div(N, t.num_banks_per_pch)
    num_k_blocks = _ceil_div(K, gb_elements // M_resident)
    num_n_blocks = _ceil_div(N_bank, gb_elements // (M_resident * t.num_banks_per_pch))

    weight_loads = (
        heads * _ceil_div(M, M_resident) * t.num_banks_per_pu
        * _ceil_div(K * N, t.num_banks_per_pch * burst_elements)
    )
    load_columns = min(t.num_pu_rows, N_bank, max(1, row_elements // K)) if op.kind == "qk" else min(t.num_pu_rows, N_bank)
    psum_transfers = heads * M * t.num_banks_per_pch * _ceil_div(N_bank, burst_elements)
    spill_transfers = heads * t.num_banks_per_pu * _ceil_div(M * N_bank, burst_elements) * (num_n_blocks - 1)
    latency = _estimate_internal_latency(
        config, M_resident=M_resident, weight_loads=weight_loads, load_columns=load_columns,
        psum_saves=psum_transfers * num_k_blocks, psum_reloads=psum_transfers * (num_k_blocks - 1),
        spill_transfers=spill_transfers,
    )

    bank_groups = t.num_banks_per_pch // t.num_banks_per_pu
    # Include both spill directions in DRAM energy as well as in latency.
    spill_rows = _ceil_div(spill_transfers, bursts_per_row)
    in_bits = heads * M * K * element_width
    gb_rd = in_bits * _ceil_div(N_bank, t.num_pu_rows) * t.num_banks_per_pu
    gb_wr = in_bits if op.kind == "qk" else 0
    psum_bits = in_bits * _ceil_div(N, burst_elements) + heads * M * N * element_width * (2 * num_k_blocks - 1)
    traffic = HbmPimTraffic(
        ACT=(_ceil_div(weight_loads, bursts_per_row) + 2 * spill_rows) * bank_groups,
        RD_PIM=(weight_loads + spill_transfers) * bank_groups,
        WR_PIM=spill_transfers * bank_groups,
        sram_RD=psum_bits + gb_rd, sram_WR=psum_bits + gb_wr,
    )
    return latency, traffic


def _estimate_stack(
    op: MatmulOperation, config: HbmPimConfig, element_width: int, heads: int,
    length: int, dimension: int, mapping: AttentionMapping,
) -> HbmPimAttentionStackEstimate:
    t = config.topology
    if mapping == "hp":
        occupancies = tuple((size, length, count) for size, count in _extent_counts(heads, t.num_pch_per_stack))
    else:
        occupancies = tuple((heads, size, count) for size, count in _extent_counts(length, t.num_pch_per_stack))
    work = tuple(
        (*_estimate_pch(op, config, element_width, local_heads, tokens), count)
        for local_heads, tokens, count in occupancies
    )
    latency = max((item[0] for item in work), key=lambda value: value.total)
    traffic = HbmPimTraffic(**{
        field.name: sum(getattr(item, field.name) * count for _, item, count in work)
        for field in fields(HbmPimTraffic)
    })

    kv_bits = heads * dimension * element_width
    query_bits = op.M * kv_bits
    bandwidth = t.external_bandwidth
    if op.kind == "qk":
        latency = replace(latency, write_key_vector_to_dram=kv_bits / bandwidth,
                          write_input_to_gb=query_bits / bandwidth)
        # Query heads sharing a KV head write one key vector to DRAM.
        traffic = replace(traffic, WR=kv_bits, WR_GB=query_bits)
    else:
        # Assume ideal stack-local SV reduction in SP. Partial vectors stay in the stack.
        # Charge stack I/O for one final vector per query head, with no extra reduction cost.
        latency = replace(latency, write_value_vector_to_dram=kv_bits / bandwidth,
                          write_output_to_host=query_bits / bandwidth)
        traffic = replace(traffic, WR=kv_bits, RD_GB=query_bits, sram_RD=traffic.sram_RD + query_bits)

    energy = _estimate_energy(traffic, heads * op.M * length * dimension, config)
    return HbmPimAttentionStackEstimate(heads, occupancies, traffic, latency, energy)


def _estimate_phase(
    op: MatmulOperation, config: HbmPimConfig, element_width: int, TP: int,
    length: int, dimension: int, mapping: AttentionMapping,
) -> HbmPimAttentionPhase:
    stacks = tuple(
        (_estimate_stack(op, config, element_width, heads, length, dimension, mapping), count)
        for heads, count in _extent_counts(op.B, TP)
    )
    critical = max((stack for stack, _ in stacks), key=lambda stack: stack.latency.total)
    return HbmPimAttentionPhase(
        stacks, critical, _sum_energy(tuple((stack.energy, count) for stack, count in stacks)),
    )


def evaluate_hbm_pim_attention_performance(
    ops: DecodeAttentionOperations, config: HbmPimConfig, *, TP: int,
    element_width: int = 16, mapping: Literal["auto", "hp", "sp"] = "auto",
) -> HbmPimAttentionPerformance:
    """Estimate dedicated QK and SV with head or sequence parallelism."""
    _validate_tp(config, TP)
    _validate_precision(element_width)
    if mapping not in ("auto", "hp", "sp"):
        raise ValueError("HBM-PIM attention mapping must be auto, hp, or sp")
    qk, sv = ops.qk, ops.sv
    if qk.kind != "qk" or sv.kind != "sv" or (qk.B, qk.M, qk.N, qk.K) != (sv.B, sv.M, sv.K, sv.N):
        raise ValueError("HBM-PIM attention requires matching QK and SV dimensions")
    length, dimension = qk.N, qk.K
    t = config.topology
    modes: tuple[AttentionMapping, ...] = ("hp", "sp") if mapping == "auto" else (mapping,)
    candidates = {
        mode: (_estimate_phase(qk, config, element_width, TP, length, dimension, mode),
               _estimate_phase(sv, config, element_width, TP, length, dimension, mode))
        for mode in modes
    }
    latencies = {mode: key.latency.total + value.latency.total for mode, (key, value) in candidates.items()}
    selected = min(candidates, key=latencies.__getitem__)
    qk_phase, sv_phase = candidates[selected]
    max_length = length if selected == "hp" else _ceil_div(length, t.num_pch_per_stack)
    final_vectors = qk.B * qk.M
    return HbmPimAttentionPerformance(
        selected, qk_phase, sv_phase,
        qk.M * (max_length + dimension) * element_width <= t.global_buffer_rows * t.row_buffer_size,
        final_vectors * (min(length, t.num_pch_per_stack) if selected == "sp" else 1),
        final_vectors, latencies,
    )
