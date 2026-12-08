"""Estimate decode attention on AiM with one whole KV head per placement."""

from dataclasses import dataclass, replace

from workload.workload import DecodeAttentionOperations, MatmulOperation

from .config import GddrPimConfig
from .gemm import (
    GddrPimChannelEstimate, GddrPimEnergy, GddrPimLatency, _estimate_channel, _partition_dimension, _resolve_tp,
)


@dataclass(frozen=True)
class GddrPimAttentionChannelGroup:
    heads: int
    num_channels: int
    estimate: GddrPimChannelEstimate


@dataclass(frozen=True)
class GddrPimAttentionPhase:
    """One attention stage's critical channel and full-device energy."""

    critical_channel: GddrPimChannelEstimate
    energy: GddrPimEnergy
    groups: tuple[GddrPimAttentionChannelGroup, ...]

    @property
    def latency(self) -> GddrPimLatency:
        return self.critical_channel.latency


@dataclass(frozen=True)
class GddrPimAttentionPerformance:
    qk: GddrPimAttentionPhase
    sv: GddrPimAttentionPhase
    buffer_fits: bool

    @property
    def latency_total(self) -> float:
        return self.qk.latency.total + self.sv.latency.total

    @property
    def energy_total(self) -> float:
        return self.qk.energy.total + self.sv.energy.total


def _evaluate_phase(
    op: MatmulOperation, config: GddrPimConfig, occupancies: tuple[tuple[int, int], ...], element_width: int,
) -> GddrPimAttentionPhase:
    groups = tuple(
        GddrPimAttentionChannelGroup(heads, count, _estimate_channel(replace(op, B=heads), config, element_width))
        for heads, count in occupancies
    )
    critical = max((group.estimate for group in groups), key=lambda estimate: estimate.latency.total)
    energy = GddrPimEnergy.sum_channels(tuple((group.estimate.energy, group.num_channels) for group in groups))
    return GddrPimAttentionPhase(critical, energy, groups)


def evaluate_gddr_pim_attention_performance(
    ops: DecodeAttentionOperations, config: GddrPimConfig, *, TP: int | None = None, element_width: int = 16,
) -> GddrPimAttentionPerformance:
    """Evaluate QK and SV across channels, with implicit zero-cost standalone softmax."""
    qk, sv = ops.qk, ops.sv
    if qk.kind != "qk" or sv.kind != "sv" or (qk.B, qk.M, qk.K, qk.N) != (sv.B, sv.M, sv.N, sv.K):
        raise ValueError("GDDR/LPDDR PIM attention requires matching QK and SV operations")
    occupancies = _partition_dimension(qk.B, _resolve_tp(config, TP))
    qk_phase = _evaluate_phase(qk, config, occupancies, element_width)
    sv_phase = _evaluate_phase(sv, config, occupancies, element_width)
    # This diagnostic describes live Q and scores. Modeled PSUM spills handle overflow.
    buffer_fits = qk.M * (qk.K + qk.N) * element_width <= config.topology.global_buffer_size
    return GddrPimAttentionPerformance(qk_phase, sv_phase, buffer_fits)
