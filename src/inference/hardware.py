"""Backend-neutral hardware bindings and costs for inference."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from workload.capacity import Capacity
from workload.model import ModelSpec, MoeModelSpec
from workload.workload import DecodeAttentionOperations, LayerGemm, MatmulOperation, PrefillWorkload


class KernelUnavailableError(ValueError):
    """The backend cannot run this operation at the sampled workload."""


@dataclass(frozen=True)
class KernelCost:
    """Common totals with the native backend breakdown retained for inspection."""

    latency_ns: float
    energy_mj: float
    detail: object


PrefillEstimator = Callable[[ModelSpec | MoeModelSpec, PrefillWorkload], KernelCost]


@dataclass(frozen=True)
class MoePrefillPlacementDetail:
    """Grouped prefill result and capacity of its single-device deployment, if known."""

    selected_device: str
    estimate: object
    single_device_capacity: Capacity | None


@dataclass(frozen=True)
class DecodeBackend:
    """Bind a device's supported operations to its configured estimators."""

    gemm: Callable[[MatmulOperation, int], KernelCost] | None = None
    attention: Callable[[DecodeAttentionOperations, int], KernelCost] | None = None
    segmented_gemm: Callable[[LayerGemm, int], KernelCost] | None = None
    supports_moe_attention: bool = True  # Independent of segmented GEMM support.


@dataclass(frozen=True)
class DecodeSystem:
    """Named backends and ordered candidates for projections and attention."""

    hardware: Mapping[str, DecodeBackend]
    gemm: tuple[str, ...]
    attention: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.hardware, Mapping):
            raise ValueError("hardware must be a mapping of device IDs to backends")
        hardware = dict(self.hardware)
        for name, backend in hardware.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Hardware IDs must be nonblank strings")
            if not isinstance(backend, DecodeBackend):
                raise ValueError(f"Expected a decode backend for device {name!r}")
        for role in ("gemm", "attention"):
            names = getattr(self, role)
            if not isinstance(names, (list, tuple)) or not names:
                raise ValueError(f"{role} requires one or more eligible devices")
            for name in names:
                if not isinstance(name, str) or name not in hardware:
                    raise ValueError(f"{role} references unknown device {name!r}")
                if not callable(getattr(hardware[name], role)):
                    raise ValueError(f"Device {name!r} does not support {role}")
            if len(names) != len(set(names)):
                raise ValueError(f"{role} contains duplicate device IDs")
            object.__setattr__(self, role, tuple(names))
        object.__setattr__(self, "hardware", MappingProxyType(hardware))
