"""Exact resident projection/FFN weight and reserved KV-cache capacity."""

from dataclasses import dataclass
from typing import overload

from .model import ModelSpec, MoeModelSpec
from .workload import DecodeWorkload


@dataclass(frozen=True)
class Capacity:
    """A nonnegative, byte-aligned bit count; one GiB is 2**30 bytes."""

    bits: int

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits < 0 or self.bits % 8:
            raise ValueError("bits must be a nonnegative, byte-aligned integer")

    @property
    def bytes(self) -> int:
        return self.bits // 8

    @property
    def gib(self) -> float:
        return self.bytes / (1 << 30)


@dataclass(frozen=True)
class TransformerBlockCapacity:
    """Parameter counts and storage for one block or a sum across layers."""

    attention_parameters: int
    ffn_parameters: int
    attention_weights: Capacity
    ffn_weights: Capacity
    kv_cache: Capacity
    router_parameters: int = 0
    router_weights: Capacity = Capacity(0)

    @property
    def modeled_parameters(self) -> int:
        return self.attention_parameters + self.ffn_parameters + self.router_parameters

    @property
    def weights(self) -> Capacity:
        return Capacity(self.attention_weights.bits + self.ffn_weights.bits + self.router_weights.bits)

    @property
    def total(self) -> Capacity:
        return Capacity(self.weights.bits + self.kv_cache.bits)


@dataclass(frozen=True)
class ModelCapacity:
    """Reserved KV positions per request, element bits, and block/layer storage."""

    max_seq_length: int
    element_bits: int
    per_block: TransformerBlockCapacity
    all_layers: TransformerBlockCapacity


@dataclass(frozen=True)
class LayerGroupCapacity:
    """Storage for a representative block and the number of identical layers."""

    name: str
    count: int
    per_block: TransformerBlockCapacity


@dataclass(frozen=True)
class MoeModelCapacity:
    """Storage by layer group and across the whole model."""

    max_seq_length: int
    element_bits: int
    layer_groups: tuple[LayerGroupCapacity, ...]
    all_layers: TransformerBlockCapacity


def _block_capacity(
    attention: int, ffn: int, router: int, kv_bits: int, element_bits: int,
) -> TransformerBlockCapacity:
    return TransformerBlockCapacity(
        attention_parameters=attention,
        ffn_parameters=ffn,
        attention_weights=Capacity(attention * element_bits),
        ffn_weights=Capacity(ffn * element_bits),
        kv_cache=Capacity(kv_bits),
        router_parameters=router,
        router_weights=Capacity(router * element_bits),
    )


def _estimate_moe_capacity(
    model: MoeModelSpec, workload: DecodeWorkload, max_seq_length: int,
) -> MoeModelCapacity:
    groups = []
    hidden = model.hidden_size
    element_bits = workload.element_bits
    for group in model.layer_groups:
        attention = group.attention
        copies = attention.kv_cache_storage_copies
        query_width = attention.num_attention_heads * attention.head_dim
        kv_width = attention.num_key_value_heads * attention.head_dim
        attention_parameters = hidden * (2 * query_width + copies * kv_width)
        # All expert weights are resident. Top-k only determines executed GEMMs.
        ffn_parameters = sum(
            3 * hidden * branch.intermediate_size * branch.num_experts for branch in group.ffn_branches
        )
        router_parameters = sum(
            hidden * branch.num_experts for branch in group.ffn_branches if branch.kind == "moe"
        )
        # Reserve the full context in each layer. The workload builder limits sliding-window reads.
        kv_bits = copies * workload.batch_size * max_seq_length * kv_width * element_bits
        groups.append(LayerGroupCapacity(
            group.name, group.count,
            _block_capacity(attention_parameters, ffn_parameters, router_parameters, kv_bits, element_bits),
        ))

    all_layers = _block_capacity(
        sum(group.count * group.per_block.attention_parameters for group in groups),
        sum(group.count * group.per_block.ffn_parameters for group in groups),
        sum(group.count * group.per_block.router_parameters for group in groups),
        sum(group.count * group.per_block.kv_cache.bits for group in groups),
        element_bits,
    )
    return MoeModelCapacity(max_seq_length, element_bits, tuple(groups), all_layers)


@overload
def estimate_memory_capacity(model: ModelSpec, workload: DecodeWorkload) -> ModelCapacity: ...


@overload
def estimate_memory_capacity(model: MoeModelSpec, workload: DecodeWorkload) -> MoeModelCapacity: ...


def estimate_memory_capacity(
    model: ModelSpec | MoeModelSpec, workload: DecodeWorkload,
) -> ModelCapacity | MoeModelCapacity:
    """Count attention, FFN, and router weights and reserved KV-cache storage.

    KV reserves context_length + max_gen_len - 1 token positions per request
    in every layer. This calculation uses tensor dimensions to count bits.
    """
    max_seq_length = workload.context_length + workload.max_gen_len - 1
    if isinstance(model, MoeModelSpec):
        return _estimate_moe_capacity(model, workload, max_seq_length)

    hidden_size = model.hidden_size
    attention_per_block = 2 * hidden_size * (model.query_projection_size + model.kv_projection_size)
    ffn_per_block = 3 * hidden_size * model.intermediate_size
    element_bits = workload.element_bits
    kv_bits = 2 * workload.batch_size * max_seq_length * model.kv_projection_size * element_bits

    return ModelCapacity(
        max_seq_length=max_seq_length,
        element_bits=element_bits,
        per_block=_block_capacity(attention_per_block, ffn_per_block, 0, kv_bits, element_bits),
        all_layers=_block_capacity(
            model.num_layers * attention_per_block, model.num_layers * ffn_per_block, 0,
            model.num_layers * kv_bits, element_bits,
        ),
    )
