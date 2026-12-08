"""Resolve a single-device PIMLET YAML profile for GDDR channels."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml

from workload.capacity import Capacity


def _finite(value: object) -> bool:
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class PimletTopology:
    """Geometry of one device with identical GDDR channels."""

    banks_per_pimlet: int
    pimlets_per_channel: int
    banks_per_pu: int
    num_gemm_rows: int
    row_buffer_size: int  # bits per bank row
    input_global_buffer_rows: int  # capacity per PIMLET
    output_global_buffer_rows: int  # capacity per PIMLET
    weight_local_buffer_rows: int  # capacity per bank in one LB-wgt slot
    external_io_width: int        # bits per transfer
    external_io_datarate: float   # Gbps per external I/O lane
    internal_io_width: int        # bits per transfer
    num_channels: int = 1  # Channels per device.
    simd_width: int = 64  # Elements per local softmax service step.
    num_bank_rows: int | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "num_bank_rows" and value is None:
                continue
            if field.name == "external_io_datarate":
                if not _finite(value) or value <= 0:
                    raise ValueError("external_io_datarate must be finite and positive")
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")
        if self.banks_per_pu not in (1, 2) or self.banks_per_pimlet % self.banks_per_pu:
            raise ValueError("Each PIMLET must contain whole one- or two-bank PU groups")
        if self.external_io_width % 16 or self.internal_io_width % 16:
            raise ValueError("Transfer widths must contain whole FP16 elements")
        if self.row_buffer_size % self.internal_io_width:
            raise ValueError("row_buffer_size must contain whole internal transfers")

    @property
    def banks_per_channel(self) -> int:
        return self.banks_per_pimlet * self.pimlets_per_channel

    @property
    def device_capacity(self) -> Capacity | None:
        """Return the DRAM capacity of one device when its bank geometry is known."""
        if self.num_bank_rows is None:
            return None
        return Capacity(self.num_bank_rows * self.row_buffer_size * self.banks_per_channel * self.num_channels)

    @property
    def external_bandwidth(self) -> float:
        """Channel-wide host bandwidth in bits/ns, using 1 Gbps = 1 bit/ns per lane."""
        return self.external_io_width * self.external_io_datarate


@dataclass(frozen=True)
class PimletTiming:
    dram_cycle: float   # ns
    logic_cycle: float  # ns
    reset_cycles: int   # logic cycles
    nCCD: int           # DRAM cycles
    nMODCH: int
    nRTP: int
    nRP: int
    nRCDRD: int
    nWR: int

    def __post_init__(self) -> None:
        for name in ("dram_cycle", "logic_cycle"):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("reset_cycles", "nCCD", "nMODCH", "nRTP", "nRP", "nRCDRD", "nWR"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name == "nCCD" else 0):
                raise ValueError(f"Invalid cycle count for {name}")
        for name in ("nRowMissRR", "nRowMissWR"):
            if getattr(self, name) < 0:
                raise ValueError(f"Invalid cycle count for {name}")

    @property
    def nRowMissRR(self) -> int:
        """Extra DRAM cycles to switch rows after a read."""
        return self.nRTP + self.nRP + self.nRCDRD - self.nCCD

    @property
    def nRowMissWR(self) -> int:
        """Extra DRAM cycles to switch rows after a write."""
        return self.nWR + self.nRP + self.nRCDRD - self.nCCD

    @property
    def tCCD(self) -> float:
        """Time in ns per internal transfer on a shared bank path."""
        return self.nCCD * self.dram_cycle

    @property
    def tMODCH(self) -> float:
        """Time in ns for one mode switch."""
        return self.nMODCH * self.dram_cycle

    @property
    def tRowMissRR(self) -> float:
        """Row-miss delay in ns after a read."""
        return self.nRowMissRR * self.dram_cycle

    @property
    def tRowMissWR(self) -> float:
        """Row-miss delay in ns after a write."""
        return self.nRowMissWR * self.dram_cycle


@dataclass(frozen=True)
class PimletEnergyCoefficients:
    """Energy coefficients for DRAM, SRAM, compute, and communication.

    Transfers use pJ/bit, ACT uses pJ, ACT_STBY uses mW, mac uses pJ/MAC,
    and optional FP16 SIMD coefficients use pJ/op.
    """

    ACT: float
    ACT_STBY: float
    RD: float
    WR: float
    RD_PIM: float
    WR_PIM: float
    sram_RD: float
    sram_WR: float
    mac: float
    dq: float
    bank_center_RD: float
    bank_center_WR: float
    center_to_center: float
    simd_MUL: float | None = None
    simd_ADD: float | None = None
    simd_DIV: float | None = None
    simd_EXP: float | None = None
    simd_COMP: float | None = None
    center_to_compute: float = 0.0
    compute_to_center: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None and field.name.startswith("simd_"):
                continue
            if not _finite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")


@dataclass(frozen=True)
class PimletConfig:
    """Topology, timing, and energy coefficients for a PIMLET hardware profile."""

    topology: PimletTopology
    timing: PimletTiming
    energy: PimletEnergyCoefficients
    logic_process: str | None = None


def _read_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"{path.name} must contain a YAML mapping")
    return document


def _apply_overrides(pim: dict, overrides: dict | None) -> dict:
    if overrides is None:
        return pim
    if not isinstance(overrides, dict):
        raise ValueError("PIMLET overrides must contain a mapping")

    resolved = pim.copy()
    for section, values in overrides.items():
        if section not in ("topology", "gemm", "technology"):
            raise ValueError(f"Unknown PIMLET override: {section}")
        if not isinstance(values, dict):
            raise ValueError(f"PIMLET overrides.{section} must contain a mapping")
        unknown = values.keys() - pim[section].keys()
        if unknown:
            raise ValueError(f"Unknown PIMLET overrides.{section} fields: {sorted(map(str, unknown))}")
        resolved[section] = {**pim[section], **values}
    return resolved


def _read_timing(raw: dict, *, reset_cycles: int) -> PimletTiming:
    constants = raw["DRAM"]["timing_constants"]
    return PimletTiming(
        dram_cycle=raw["DRAM"]["cycle_time"],
        logic_cycle=raw["Logic"]["cycle_time"],
        reset_cycles=reset_cycles,
        nCCD=constants["nCCD"],
        nMODCH=constants["nMODCH"],
        nRTP=constants["nRTP"],
        nRP=constants["nRP"],
        nRCDRD=constants["nRCDRD"],
        nWR=constants["nWR"],
    )


def _read_energy(
    raw: dict, technology: dict, topology: PimletTopology, timing: PimletTiming,
) -> PimletEnergyCoefficients:
    dram = raw["DRAM"][technology["dram_process"]]
    internal_io_width = topology.internal_io_width
    dram_energy = {
        name: dram["energy_table"][name][internal_io_width]
        for name in ("ACT", "RD", "WR", "RD_PIM", "WR_PIM")
    }
    chiplet = raw["chiplet"]["energy_table"]
    # Only Partition A has separate center and compute chiplets.
    compute_links = {}
    if topology.banks_per_pu == 1:
        compute_links = {name: chiplet[name][internal_io_width]
                         for name in ("center_to_compute", "compute_to_center")}

    logic = technology["logic_process"]
    sram = raw["SRAM"][logic]["energy"]
    simd = raw["SIMD"][logic]["energy"]["fp16"][timing.logic_cycle]
    if any(not _finite(simd[name]) for name in ("MUL", "ADD", "DIV", "EXP", "COMP")):
        raise ValueError("SIMD energy coefficients must be finite numbers")

    return PimletEnergyCoefficients(
        **dram_energy,
        ACT_STBY=dram["power"]["ACT_STBY"], sram_RD=sram["RD"], sram_WR=sram["WR"],
        mac=raw["PU"][logic]["energy"]["fp16"][timing.logic_cycle],
        dq=raw["DQ"]["energy"],
        bank_center_RD=chiplet["bank_center_read"][internal_io_width],
        bank_center_WR=chiplet["bank_center_write"][internal_io_width],
        center_to_center=chiplet["center_to_center"][internal_io_width],
        simd_MUL=simd["MUL"], simd_ADD=simd["ADD"], simd_DIV=simd["DIV"],
        simd_EXP=simd["EXP"], simd_COMP=simd["COMP"], **compute_links,
    )


def load_pimlet_config(
    param_path: Path, *, overrides: dict | None = None,
) -> PimletConfig:
    """Resolve one PIMLET device's hardware and optional physical overrides."""
    param_path = Path(param_path).resolve()
    raw = _read_yaml(param_path)
    if raw.keys() != {"schema_version", "pim"} or raw["schema_version"] != "pimlet_device_v1":
        raise ValueError(f"{param_path.name} must define a pimlet_device_v1 hardware profile")

    pim = raw["pim"]
    if not isinstance(pim, dict) or pim.keys() != {"topology", "gemm", "technology", "inputs"}:
        raise ValueError("pim must define topology, gemm, technology, and inputs")
    sections = {
        "topology": {
            "row_buffer_size", "burst_size", "external_io_datarate", "pim_burst_size",
            "num_banks_per_pimlet", "num_global_buffer", "weight_buffer_rows_per_bank",
            "num_banks_per_pu", "num_pu_rows", "num_pimlets_per_channel", "num_channels", "simd_width",
        },
        "gemm": {"pu_double_buffer_reset_cycles"},
        "technology": {"logic_process", "dram_process"},
        "inputs": {"timing_config", "energy_config", "area_config"},
    }
    for section, required in sections.items():
        values = pim[section]
        if not isinstance(values, dict):
            raise ValueError(f"pim.{section} must contain a mapping")
        missing = required - values.keys()
        allowed = required | {"num_bank_rows", "num_gprs"} if section == "topology" else required
        unknown = values.keys() - allowed
        if missing or unknown:
            raise ValueError(f"Invalid pim.{section} fields: missing {sorted(missing)}, unknown {sorted(map(str, unknown))}")

    pim = _apply_overrides(pim, overrides)
    hardware = pim["topology"]
    topology = PimletTopology(
        banks_per_pimlet=hardware["num_banks_per_pimlet"],
        pimlets_per_channel=hardware["num_pimlets_per_channel"],
        banks_per_pu=hardware["num_banks_per_pu"],
        num_gemm_rows=hardware["num_pu_rows"],
        row_buffer_size=hardware["row_buffer_size"],
        input_global_buffer_rows=hardware["num_global_buffer"],
        output_global_buffer_rows=hardware["num_global_buffer"],
        weight_local_buffer_rows=hardware["weight_buffer_rows_per_bank"],
        external_io_width=hardware["burst_size"],
        external_io_datarate=hardware["external_io_datarate"],
        internal_io_width=hardware["pim_burst_size"],
        num_channels=hardware["num_channels"],
        simd_width=hardware["simd_width"],
        num_bank_rows=hardware.get("num_bank_rows"),
    )
    if "num_gprs" in hardware and (type(hardware["num_gprs"]) is not int or hardware["num_gprs"] <= 0):
        raise ValueError("num_gprs must be a positive integer")

    inputs = pim["inputs"]
    for name, value in inputs.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"pim.inputs.{name} must contain a file path")
    timing_path = param_path.parent / inputs["timing_config"]
    energy_path = param_path.parent / inputs["energy_config"]
    try:
        timing = _read_timing(
            _read_yaml(timing_path), reset_cycles=pim["gemm"]["pu_double_buffer_reset_cycles"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{param_path.name}: invalid {timing_path.name} or GEMM reset cycles: {error}") from error
    try:
        energy = _read_energy(_read_yaml(energy_path), pim["technology"], topology, timing)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{param_path.name}: invalid coefficients in {energy_path.name}: {error}") from error
    return PimletConfig(topology, timing, energy, logic_process=pim["technology"]["logic_process"])
