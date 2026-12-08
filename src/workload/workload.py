"""Hardware-neutral shapes and counts for transformer prefill and decode."""

from dataclasses import dataclass
from typing import ClassVar

from .model import AttentionSpec, FfnBranchSpec, ModelSpec, MoeModelSpec, TransformerLayerGroup


def _positive_integer(field: str, value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")


@dataclass(frozen=True)
class DecodeWorkload:
    """Logical context and generation limit for a batch of decode requests.

    Generation length does not change the current-step operation inventory.
    Builders take a separate verification length for target verification.
    Only FP16 is supported. Counts are positive integers, excluding booleans.
    """

    batch_size: int
    context_length: int
    max_gen_len: int = 1
    precision: str = "fp16"

    def __post_init__(self) -> None:
        for field in ("batch_size", "context_length", "max_gen_len"):
            _positive_integer(field, getattr(self, field))
        if not isinstance(self.precision, str) or self.precision != "fp16":
            raise ValueError("precision must be 'fp16'")

    @property
    def element_bits(self) -> int:
        return 16


@dataclass(frozen=True)
class MatmulOperation:
    """Describe a logical batched matrix multiplication.

    B counts independent matrix products, M counts input rows, K is the
    reduction dimension, and N is the output width. A projection has B=1
    because requests share its weights; grouped attention batches KV heads
    across requests and puts the query heads sharing each KV head in M.
    """

    name: str
    kind: str
    B: int
    M: int
    K: int
    N: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in ("gemm", "qk", "sv"):
            raise ValueError("kind must be 'gemm', 'qk', or 'sv'")
        for field in ("B", "M", "K", "N"):
            _positive_integer(field, getattr(self, field))

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return (self.B, self.M, self.K)

    @property
    def weight_shape(self) -> tuple[int, int, int]:
        """Logical right operand: GEMM projection weights, QK transposed keys, SV values."""
        return (self.B, self.K, self.N)

    @property
    def output_shape(self) -> tuple[int, int, int]:
        return (self.B, self.M, self.N)

    @property
    def macs(self) -> int:
        return self.B * self.M * self.K * self.N

    @property
    def flops(self) -> int:
        return 2 * self.macs


@dataclass(frozen=True)
class VectorOperation:
    """Elementwise SiLU/Hadamard or softmax along each row's width.

    Work is reported in elements, without assigning nonlinear FLOPs.
    """

    name: str
    kind: str
    rows: int
    width: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in ("silu", "hadamard", "softmax"):
            raise ValueError("kind must be 'silu', 'hadamard', or 'softmax'")
        for field in ("rows", "width"):
            _positive_integer(field, getattr(self, field))

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.rows, self.width)

    @property
    def element_count(self) -> int:
        return self.rows * self.width


DecodeOperation = MatmulOperation | VectorOperation


@dataclass(frozen=True)
class DecodeAttentionOperations:
    """Matching QK, softmax, and SV operations for one decode context."""

    qk: MatmulOperation
    softmax: VectorOperation
    sv: MatmulOperation

    @classmethod
    def from_inventory(cls, operations: dict[str, DecodeOperation]) -> "DecodeAttentionOperations":
        qk, softmax, sv = (operations[name] for name in ("qk", "softmax", "sv"))
        if not (isinstance(qk, MatmulOperation) and qk.kind == "qk"
                and isinstance(softmax, VectorOperation) and softmax.kind == "softmax"
                and isinstance(sv, MatmulOperation) and sv.kind == "sv"):
            raise ValueError("Expected QK, softmax, and SV operations in the decode inventory")
        return cls(qk, softmax, sv)


@dataclass(frozen=True)
class PrefillWorkload:
    """Describe a uniform batch of FP16 prompts."""

    batch_size: int
    prompt_length: int
    precision: str = "fp16"

    def __post_init__(self) -> None:
        _positive_integer("batch_size", self.batch_size)
        _positive_integer("prompt_length", self.prompt_length)
        if not isinstance(self.precision, str) or self.precision != "fp16":
            raise ValueError("precision must be 'fp16'")

    @property
    def element_bits(self) -> int:
        return 16


@dataclass(frozen=True)
class FusedAttentionOperation:
    """Describe full causal prompt attention with separate keys and values.

    Tensor shapes use batch, head, prompt position, and head dimension.
    """

    name: ClassVar[str] = "fused_attention"
    batch_size: int
    prompt_length: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        for field in (
            "batch_size", "prompt_length", "num_attention_heads",
            "num_key_value_heads", "head_dim",
        ):
            _positive_integer(field, getattr(self, field))
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

    @property
    def queries_per_kv_head(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def query_shape(self) -> tuple[int, int, int, int]:
        return (
            self.batch_size, self.num_attention_heads, self.prompt_length, self.head_dim
        )

    @property
    def key_shape(self) -> tuple[int, int, int, int]:
        return (
            self.batch_size, self.num_key_value_heads, self.prompt_length, self.head_dim
        )

    @property
    def value_shape(self) -> tuple[int, int, int, int]:
        return self.key_shape

    @property
    def output_shape(self) -> tuple[int, int, int, int]:
        return self.query_shape


PrefillOperation = MatmulOperation | FusedAttentionOperation


def _build_projection_operations(
    model: ModelSpec, num_tokens: int
) -> tuple[MatmulOperation, ...]:
    """Describe the shared projection weights for num_tokens input rows."""
    hidden = model.hidden_size
    query_width = model.query_projection_size
    kv_width = model.kv_projection_size
    ffn_width = model.intermediate_size

    return (
        MatmulOperation("wq", "gemm", 1, num_tokens, hidden, query_width),
        MatmulOperation("wk", "gemm", 1, num_tokens, hidden, kv_width),
        MatmulOperation("wv", "gemm", 1, num_tokens, hidden, kv_width),
        MatmulOperation("wo", "gemm", 1, num_tokens, query_width, hidden),
        MatmulOperation("w1", "gemm", 1, num_tokens, hidden, ffn_width),
        MatmulOperation("w3", "gemm", 1, num_tokens, hidden, ffn_width),
        MatmulOperation("w2", "gemm", 1, num_tokens, ffn_width, hidden),
    )


def build_prefill_operations(
    model: ModelSpec, workload: PrefillWorkload
) -> tuple[PrefillOperation, ...]:
    """Return the prompt-prefill operation inventory for one transformer block."""
    if isinstance(model, MoeModelSpec):
        raise ValueError("Flat prefill requires a dense model. Use build_moe_prefill_operations for grouped shapes.")
    num_tokens = workload.batch_size * workload.prompt_length
    wq, wk, wv, *output_and_ffn = _build_projection_operations(model, num_tokens)
    attention = FusedAttentionOperation(
        batch_size=workload.batch_size,
        prompt_length=workload.prompt_length,
        num_attention_heads=model.num_attention_heads,
        num_key_value_heads=model.num_key_value_heads,
        head_dim=model.head_dim,
    )

    return (wq, wk, wv, attention, *output_and_ffn)


def build_decode_operations(
    model: ModelSpec, workload: DecodeWorkload, *, verification_length: int = 1,
) -> tuple[DecodeOperation, ...]:
    """Return one block's decode inventory for a token or a verification round."""
    _positive_integer("verification_length", verification_length)
    if isinstance(model, MoeModelSpec):
        raise ValueError("Flat decode requires a dense model. Use build_moe_decode_operations for grouped shapes.")
    batch = workload.batch_size
    token_rows = batch * verification_length
    # Conventional decode already includes the current KV position in context_length.
    verification_positions = verification_length if verification_length > 1 else 0
    context = workload.context_length + verification_positions
    ffn_width = model.intermediate_size
    head_dim = model.head_dim
    # Each request/KV-head pair owns one product with grouped query-head rows.
    attention_groups = batch * model.num_key_value_heads
    queries_per_group = model.queries_per_kv_head * verification_length

    return (
        *_build_projection_operations(model, token_rows),
        VectorOperation("silu", "silu", token_rows, ffn_width),
        VectorOperation("hadamard", "hadamard", token_rows, ffn_width),
        MatmulOperation("qk", "qk", attention_groups, queries_per_group, head_dim, context),
        MatmulOperation("sv", "sv", attention_groups, queries_per_group, context, head_dim),
        VectorOperation("softmax", "softmax", token_rows * model.num_attention_heads, context),
    )


@dataclass(frozen=True)
class LayerGemm:
    """One logical projection and its homogeneous GEMM segments."""

    name: str
    segments: tuple[MatmulOperation, ...]


@dataclass(frozen=True)
class LayerPrefillAttention:
    """Prompt attention geometry for a MoE layer group."""

    name: ClassVar[str] = "fused_attention"
    batch_size: int
    prompt_length: int
    kv_length: int
    attention: AttentionSpec

    @property
    def query_shape(self) -> tuple[int, int, int, int]:
        return self.batch_size, self.attention.num_attention_heads, self.prompt_length, self.attention.head_dim

    @property
    def key_shape(self) -> tuple[int, int, int, int]:
        return self.batch_size, self.attention.num_key_value_heads, self.kv_length, self.attention.head_dim

    @property
    def value_shape(self) -> tuple[int, int, int, int]:
        return self.key_shape

    @property
    def output_shape(self) -> tuple[int, int, int, int]:
        return self.query_shape


@dataclass(frozen=True)
class MoeDecodeLayerOperations:
    group: TransformerLayerGroup
    projections: tuple[LayerGemm, ...]
    ffn: tuple[LayerGemm, ...]
    attention: DecodeAttentionOperations


@dataclass(frozen=True)
class MoePrefillLayerOperations:
    group: TransformerLayerGroup
    projections: tuple[LayerGemm, ...]
    ffn: tuple[LayerGemm, ...]
    attention: LayerPrefillAttention


def _attention_extent(attention: AttentionSpec, context: int) -> int:
    if attention.sliding_window is None:
        return context
    return min(attention.sliding_window, context)


def _attention_projections(
    hidden: int, rows: int, attention: AttentionSpec,
) -> tuple[LayerGemm, ...]:
    query_width = attention.num_attention_heads * attention.head_dim
    kv_width = attention.num_key_value_heads * attention.head_dim
    shapes = [("wq", hidden, query_width), ("wk", hidden, kv_width)]
    if not attention.k_equals_v:
        shapes.append(("wv", hidden, kv_width))
    shapes.append(("wo", query_width, hidden))
    return tuple(LayerGemm(name, (MatmulOperation(name, "gemm", 1, rows, K, N),))
                 for name, K, N in shapes)


def _expert_shapes(
    branch: FfnBranchSpec, token_rows: int, *,
    prefill: bool, expert_token_grouping: str = "grouped",
) -> tuple[tuple[int, int], ...]:
    if branch.kind == "dense":
        return ((1, token_rows),)
    experts, top_k = branch.num_experts, branch.num_experts_per_token
    assignments = token_rows * top_k
    if not prefill and expert_token_grouping == "ungrouped":
        # Model one independent weight operand per routed token assignment.
        return ((assignments, 1),)

    expected = experts * (1 - (1 - top_k / experts) ** token_rows)
    active = min(experts, max(top_k, int(expected)))
    if prefill:
        # Prefill assigns the same ceiling-rounded row count to every active expert.
        return ((active, (assignments + active - 1) // active),)
    rows, extra = divmod(assignments, active)
    return tuple((count, size) for count, size in ((extra, rows + 1), (active - extra, rows)) if count)


def _ffn_projections(
    hidden: int, token_rows: int, group: TransformerLayerGroup, *,
    prefill: bool, expert_token_grouping: str = "grouped",
) -> tuple[LayerGemm, ...]:
    operations = []
    for branch in group.ffn_branches:
        segments = _expert_shapes(
            branch, token_rows, prefill=prefill, expert_token_grouping=expert_token_grouping,
        )
        width = branch.intermediate_size
        prefix = f"{branch.name}_" if len(group.ffn_branches) > 1 else ""
        for role, K, N in (("w1", hidden, width), ("w3", hidden, width), ("w2", width, hidden)):
            name = prefix + role
            operations.append(LayerGemm(name, tuple(MatmulOperation(name, "gemm", B, M, K, N)
                                                   for B, M in segments)))
    return tuple(operations)


def build_moe_decode_operations(
    model: MoeModelSpec, workload: DecodeWorkload, *,
    verification_length: int = 1, expert_token_grouping: str = "grouped",
) -> tuple[MoeDecodeLayerOperations, ...]:
    """Return one round's decode inventory with grouped or independent expert assignments."""
    _positive_integer("verification_length", verification_length)
    if expert_token_grouping not in ("grouped", "ungrouped"):
        raise ValueError("expert_token_grouping must be 'grouped' or 'ungrouped'")
    groups = []
    batch = workload.batch_size
    token_rows = batch * verification_length
    verification_positions = verification_length if verification_length > 1 else 0
    for group in model.layer_groups:
        attention = group.attention
        extent = _attention_extent(attention, workload.context_length) + verification_positions
        head_instances = batch * attention.num_key_value_heads
        query_rows = attention.queries_per_kv_head * verification_length
        head_dim = attention.head_dim
        groups.append(MoeDecodeLayerOperations(
            group=group,
            projections=_attention_projections(model.hidden_size, token_rows, attention),
            ffn=_ffn_projections(
                model.hidden_size, token_rows, group, prefill=False, expert_token_grouping=expert_token_grouping,
            ),
            attention=DecodeAttentionOperations(
                qk=MatmulOperation("qk", "qk", head_instances, query_rows, head_dim, extent),
                softmax=VectorOperation("softmax", "softmax", token_rows * attention.num_attention_heads, extent),
                sv=MatmulOperation("sv", "sv", head_instances, query_rows, extent, head_dim),
            ),
        ))
    return tuple(groups)


def build_moe_prefill_operations(
    model: MoeModelSpec, workload: PrefillWorkload,
) -> tuple[MoePrefillLayerOperations, ...]:
    """Return prefill shapes and effective KV extents for each MoE layer group."""
    rows = workload.batch_size * workload.prompt_length
    return tuple(MoePrefillLayerOperations(
        group=group,
        projections=_attention_projections(model.hidden_size, rows, group.attention),
        ffn=_ffn_projections(model.hidden_size, rows, group, prefill=True),
        attention=LayerPrefillAttention(
            batch_size=workload.batch_size, prompt_length=workload.prompt_length,
            kv_length=_attention_extent(group.attention, workload.prompt_length), attention=group.attention,
        ),
    ) for group in model.layer_groups)
