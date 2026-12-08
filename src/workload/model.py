"""Normalize supported dense and MoE configurations into immutable model facts."""

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal


_REQUIRED_KEYS = frozenset({
    "name", "model_type", "hidden_size", "num_hidden_layers",
    "num_attention_heads", "intermediate_size", "max_position_embeddings",
})
_OPTIONAL_KEYS = frozenset({"num_key_value_heads", "head_dim"})
_MODEL_TYPES = ("qwen3", "hf_olmo")
_QWEN3_EXTERNAL_FIELDS = frozenset({
    "architectures", "attention_bias", "attention_dropout", "bos_token_id", "eos_token_id",
    "hidden_act", "initializer_range", "max_window_layers", "rms_norm_eps", "rope_scaling",
    "rope_theta", "sliding_window", "tie_word_embeddings", "torch_dtype",
    "transformers_version", "use_cache", "use_sliding_window", "vocab_size",
})
_OLMO_REQUIRED_KEYS = frozenset({
    "name", "model_type", "d_model", "n_layers", "n_heads", "max_sequence_length",
    "activation_type",
})
_OLMO_OPTIONAL_KEYS = frozenset({
    "alibi", "alibi_bias_max", "architectures", "attention_dropout", "attention_layer_norm",
    "attention_layer_norm_with_affine", "auto_map", "bias_for_layer_norm", "block_group_size",
    "block_type", "embedding_dropout", "embedding_size", "eos_token_id", "flash_attention",
    "include_bias", "init_cutoff_factor", "init_device", "init_fn", "init_std",
    "layer_norm_type", "layer_norm_with_affine", "mlp_hidden_size", "mlp_ratio",
    "multi_query_attention", "pad_token_id", "precision", "residual_dropout", "rope",
    "rope_full_precision", "scale_logits", "transformers_version", "use_cache",
    "vocab_size", "weight_tying",
})


def _positive_integer(field: str, value: object) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


@dataclass(frozen=True)
class ModelSpec:
    """Validated model dimensions, independent of files and workloads."""

    name: str
    model_type: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string")
        if self.model_type not in _MODEL_TYPES:
            raise ValueError("model_type must be 'qwen3' or 'hf_olmo'")
        for field in (
            "hidden_size", "num_layers", "num_attention_heads",
            "num_key_value_heads", "head_dim", "intermediate_size",
            "max_position_embeddings",
        ):
            _positive_integer(field, getattr(self, field))
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

    @property
    def query_projection_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_projection_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def queries_per_kv_head(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


@dataclass(frozen=True)
class AttentionSpec:
    """Attention geometry for one layer group."""

    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    sliding_window: int | None = None
    k_equals_v: bool = False

    def __post_init__(self) -> None:
        for field in ("num_attention_heads", "num_key_value_heads", "head_dim"):
            _positive_integer(field, getattr(self, field))
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.sliding_window is not None:
            _positive_integer("sliding_window", self.sliding_window)
        if type(self.k_equals_v) is not bool:
            raise ValueError("k_equals_v must be a boolean")

    @property
    def queries_per_kv_head(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def kv_cache_storage_copies(self) -> int:
        return 1 if self.k_equals_v else 2


@dataclass(frozen=True)
class FfnBranchSpec:
    """One dense FFN branch or one set of routed experts."""

    name: str
    kind: Literal["dense", "moe"]
    intermediate_size: int
    num_experts: int = 1
    num_experts_per_token: int = 1
    activation: str = "silu"

    def __post_init__(self) -> None:
        if self.kind not in ("dense", "moe"):
            raise ValueError("FFN kind must be 'dense' or 'moe'")
        for field in ("intermediate_size", "num_experts", "num_experts_per_token"):
            _positive_integer(field, getattr(self, field))
        if self.num_experts_per_token > self.num_experts:
            raise ValueError("num_experts_per_token must not exceed num_experts")
        if self.kind == "dense" and (self.num_experts, self.num_experts_per_token) != (1, 1):
            raise ValueError("Dense FFN branches require one expert and top-k one")


@dataclass(frozen=True)
class TransformerLayerGroup:
    """Layers that share one attention geometry and FFN structure."""

    name: str
    count: int
    attention: AttentionSpec
    ffn_branches: tuple[FfnBranchSpec, ...]

    def __post_init__(self) -> None:
        _positive_integer("layer group count", self.count)
        names = {branch.name for branch in self.ffn_branches}
        if not names or len(names) != len(self.ffn_branches):
            raise ValueError("Layer groups require one or more distinct FFN branches")


@dataclass(frozen=True)
class MoeModelSpec:
    """Model-wide dimensions plus ordered layer group assignments."""

    name: str
    model_type: Literal["qwen3_moe", "gemma4"]
    hidden_size: int
    num_layers: int
    max_position_embeddings: int
    layer_groups: tuple[TransformerLayerGroup, ...]
    layer_group_order: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string")
        if self.model_type not in ("qwen3_moe", "gemma4"):
            raise ValueError("Unsupported MoE model type")
        for field in ("hidden_size", "num_layers", "max_position_embeddings"):
            _positive_integer(field, getattr(self, field))
        counts = {group.name: group.count for group in self.layer_groups}
        if (len(counts) != len(self.layer_groups) or len(self.layer_group_order) != self.num_layers
                or counts != Counter(self.layer_group_order)):
            raise ValueError("Layer group order and counts must account for every model layer")


def _validate_fields(raw: dict, required: frozenset[str], optional: frozenset[str]) -> None:
    missing = required.difference(raw.keys())
    unknown = raw.keys() - (required | optional)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    if unknown:
        raise ValueError(f"Unsupported fields: {sorted(map(str, unknown))}")


def _normalize_olmo(raw: dict) -> dict:
    _validate_fields(raw, _OLMO_REQUIRED_KEYS, _OLMO_OPTIONAL_KEYS)
    if raw.get("architectures", ["OLMoForCausalLM"]) != ["OLMoForCausalLM"]:
        raise ValueError("hf_olmo architectures must identify OLMoForCausalLM")
    if raw["activation_type"] != "swiglu" or raw.get("block_type", "sequential") != "sequential":
        raise ValueError("hf_olmo requires a sequential block with SwiGLU")
    if raw.get("multi_query_attention", False) is not False:
        raise ValueError("hf_olmo multi_query_attention must be false")

    hidden_size = _positive_integer("d_model", raw["d_model"])
    mlp_width = raw.get("mlp_hidden_size")
    if mlp_width is None:
        mlp_width = _positive_integer("mlp_ratio", raw.get("mlp_ratio")) * hidden_size
    else:
        mlp_width = _positive_integer("mlp_hidden_size", mlp_width)
    branch_width, remainder = divmod(mlp_width, 2)
    if remainder:
        raise ValueError("hf_olmo SwiGLU requires an even combined MLP width")

    # The input projection concatenates the two SwiGLU branches.
    return {
        "name": raw["name"],
        "model_type": raw["model_type"],
        "hidden_size": hidden_size,
        "num_hidden_layers": raw["n_layers"],
        "num_attention_heads": raw["n_heads"],
        "intermediate_size": branch_width,
        "max_position_embeddings": raw["max_sequence_length"],
    }


def _parse_qwen3_moe(raw: dict) -> MoeModelSpec:
    required = _REQUIRED_KEYS | {
        "num_key_value_heads", "head_dim", "moe_intermediate_size", "num_experts", "num_experts_per_tok",
    }
    _validate_fields(raw, required, frozenset({"mlp_only_layers", "decoder_sparse_step", "hidden_act"}))
    sparse_step = _positive_integer("decoder_sparse_step", raw.get("decoder_sparse_step", 1))
    if raw.get("mlp_only_layers", []) != [] or sparse_step != 1:
        raise ValueError("The Qwen3-MoE builder requires every layer to use routed experts")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError("qwen3_moe hidden_act must be 'silu'")
    layers = _positive_integer("num_hidden_layers", raw["num_hidden_layers"])
    _positive_integer("intermediate_size", raw["intermediate_size"])
    if _positive_integer("num_experts", raw["num_experts"]) < 2:
        raise ValueError("qwen3_moe requires multiple experts")
    group = TransformerLayerGroup(
        "default", layers,
        AttentionSpec(raw["num_attention_heads"], raw["num_key_value_heads"], raw["head_dim"]),
        (FfnBranchSpec("moe", "moe", raw["moe_intermediate_size"],
                       raw["num_experts"], raw["num_experts_per_tok"]),),
    )
    return MoeModelSpec(raw["name"], "qwen3_moe", raw["hidden_size"], layers,
                        raw["max_position_embeddings"], (group,), ("default",) * layers)


def _parse_gemma4(raw: dict) -> MoeModelSpec:
    _validate_fields(raw, frozenset({"name", "model_type", "text_config"}), frozenset())
    text = raw["text_config"]
    if not isinstance(text, dict):
        raise ValueError("Gemma 4 text_config must be an object")
    _validate_fields(
        text, frozenset({
            "model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "num_global_key_value_heads", "head_dim", "global_head_dim", "max_position_embeddings",
            "intermediate_size", "moe_intermediate_size", "num_experts", "top_k_experts", "hidden_activation",
            "layer_types", "attention_k_eq_v", "enable_moe_block", "sliding_window",
        }), frozenset({"num_kv_shared_layers", "hidden_size_per_layer_input", "use_double_wide_mlp"}),
    )
    if text["model_type"] != "gemma4_text" or text["enable_moe_block"] is not True:
        raise ValueError("Gemma 4 requires gemma4_text with enable_moe_block=true")
    if (text.get("num_kv_shared_layers", 0) != 0 or text.get("hidden_size_per_layer_input", 0) != 0
            or text.get("use_double_wide_mlp", False) is not False):
        raise ValueError("Gemma 4 cross-layer KV sharing, per-layer embeddings, and double-wide MLP are unsupported")
    if text["hidden_activation"] != "gelu_pytorch_tanh" or text["attention_k_eq_v"] is not True:
        raise ValueError("The Gemma 4 builder requires GELU and shared K/V in global attention")

    layers = _positive_integer("num_hidden_layers", text["num_hidden_layers"])
    window = _positive_integer("sliding_window", text["sliding_window"])
    kind_to_group = {"sliding_attention": "sliding", "full_attention": "global"}
    layer_types = text["layer_types"]
    if not isinstance(layer_types, list) or len(layer_types) != layers:
        raise ValueError("Gemma 4 layer_types length must equal num_hidden_layers")
    if any(not isinstance(kind, str) or kind not in kind_to_group for kind in layer_types):
        raise ValueError("Unsupported Gemma 4 layer_types entry")
    order = tuple(kind_to_group[kind] for kind in layer_types)
    counts = Counter(order)
    branches = (
        FfnBranchSpec("dense", "dense", text["intermediate_size"], activation=text["hidden_activation"]),
        FfnBranchSpec("moe", "moe", text["moe_intermediate_size"],
                      text["num_experts"], text["top_k_experts"], activation=text["hidden_activation"]),
    )
    groups = tuple(
        TransformerLayerGroup(name, counts[name], attention, branches)
        for name, attention in (
            ("sliding", AttentionSpec(text["num_attention_heads"], text["num_key_value_heads"],
                                      text["head_dim"], sliding_window=window)),
            ("global", AttentionSpec(text["num_attention_heads"], text["num_global_key_value_heads"],
                                     text["global_head_dim"], k_equals_v=True)),
        )
        if counts[name]
    )
    return MoeModelSpec(raw["name"], "gemma4", text["hidden_size"], layers,
                        text["max_position_embeddings"], groups, order)


def parse_model_config(raw: dict) -> ModelSpec | MoeModelSpec:
    """Read a supported dense or MoE model configuration.

    Explicit Qwen3 head_dim is independent of hidden_size. The fallback
    requires exact division of hidden_size by num_attention_heads.
    """
    if not isinstance(raw, dict):
        raise ValueError("model config must be a JSON object")

    model_type = raw.get("model_type")
    if model_type == "qwen3_moe":
        return _parse_qwen3_moe(raw)
    if model_type == "gemma4":
        return _parse_gemma4(raw)
    if "model_type" in raw and model_type not in _MODEL_TYPES:
        raise ValueError("model_type must be qwen3, hf_olmo, qwen3_moe, or gemma4")

    optional = _OPTIONAL_KEYS
    if model_type == "hf_olmo":
        raw = _normalize_olmo(raw)
    elif model_type == "qwen3" and "architectures" in raw:
        if raw["architectures"] != ["Qwen3ForCausalLM"]:
            raise ValueError("qwen3 architectures must identify Qwen3ForCausalLM")
        if raw.get("use_sliding_window", False) is not False or raw.get("sliding_window") is not None:
            raise ValueError("qwen3 sliding-window attention is unsupported")
        if raw.get("hidden_act", "silu") != "silu":
            raise ValueError("qwen3 hidden_act must be 'silu'")
        optional |= _QWEN3_EXTERNAL_FIELDS

    _validate_fields(raw, _REQUIRED_KEYS, optional)
    query_heads = raw["num_attention_heads"]
    if "head_dim" in raw:
        head_dim = raw["head_dim"]
    else:
        # Validate these inputs before arithmetic; ModelSpec does not exist yet.
        hidden = _positive_integer("hidden_size", raw["hidden_size"])
        heads = _positive_integer("num_attention_heads", query_heads)
        head_dim, remainder = divmod(hidden, heads)
        if remainder:
            raise ValueError(
                "Cannot infer head_dim: hidden_size must be divisible by "
                "num_attention_heads"
            )

    return ModelSpec(
        name=raw["name"],
        model_type=raw["model_type"],
        hidden_size=raw["hidden_size"],
        num_layers=raw["num_hidden_layers"],
        num_attention_heads=query_heads,
        num_key_value_heads=raw.get("num_key_value_heads", query_heads),
        head_dim=head_dim,
        intermediate_size=raw["intermediate_size"],
        max_position_embeddings=raw["max_position_embeddings"],
    )


def load_model_config(path: Path) -> ModelSpec | MoeModelSpec:
    """Read local JSON and parse it, preserving IO and JSON decoding errors."""
    with path.open(encoding="utf-8") as stream:
        return parse_model_config(json.load(stream))
