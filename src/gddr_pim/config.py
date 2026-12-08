"""Load the AiM and H2LLM bank-level PIM device profiles."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import yaml

from workload.capacity import Capacity


@dataclass(frozen=True)
class GddrPimTopology:
    """A bank-level PIM channel with one bank per processing unit. Widths are in bits."""

    num_channels: int
    banks_per_channel: int
    num_banks_per_pu: int
    num_pu_rows: int
    num_bank_rows: int
    row_buffer_size: int
    global_buffer_rows: int
    external_io_width: int
    internal_io_width: int
    external_io_datarate: float  # Gbps per external I/O lane.

    def __post_init__(self) -> None:
        if any(type(getattr(self, field.name)) is not int or getattr(self, field.name) <= 0
               for field in fields(self) if field.name != "external_io_datarate"):
            raise ValueError("AiM topology counts and widths must be positive integers")
        rate = self.external_io_datarate
        if type(rate) not in (int, float) or not isfinite(rate) or rate <= 0:
            raise ValueError("AiM external_io_datarate must be finite and positive")
        if self.num_banks_per_pu != 1:
            raise ValueError("Bank-level PIM requires one bank per PU")
        if self.internal_io_width % 16 or self.external_io_width % 16:
            raise ValueError("AiM I/O widths must contain whole FP16 elements")
        if self.row_buffer_size % self.internal_io_width:
            raise ValueError("AiM row_buffer_size must contain whole internal bursts")
        if self.row_buffer_size < 16 * self.banks_per_channel:
            raise ValueError("AiM global buffer must fit one FP16 output element per bank")

    @property
    def device_capacity(self) -> Capacity:
        """Return DRAM capacity across all channels of the device."""
        return Capacity(self.num_channels * self.banks_per_channel * self.num_bank_rows * self.row_buffer_size)

    @property
    def global_buffer_size(self) -> int:
        """Return the global-buffer capacity in bits per channel."""
        return self.global_buffer_rows * self.row_buffer_size


def _validate_nonnegative_numbers(record: object) -> None:
    for field in fields(record):
        value = getattr(record, field.name)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"AiM {field.name} must be a finite nonnegative number")


@dataclass(frozen=True)
class GddrPimTiming:
    """Clock periods in ns and DRAM command intervals in DRAM cycles."""

    dram_cycle: float
    logic_cycle: float
    nCCD: int
    nRTP: int
    nRP: int
    nRCDRD: int
    nWR: int
    reset_cycles: int = 0

    def __post_init__(self) -> None:
        _validate_nonnegative_numbers(self)
        if self.dram_cycle == 0 or self.logic_cycle == 0:
            raise ValueError("AiM clock periods must be positive")
        if type(self.reset_cycles) is not int:
            raise ValueError("PU reset cycles must be a nonnegative integer")
        intervals = (self.nCCD, self.nRTP, self.nRP, self.nRCDRD, self.nWR)
        if any(type(value) is not int or value <= 0 for value in intervals):
            raise ValueError("AiM DRAM command intervals must be positive integers")

    @property
    def tCCD(self) -> float:
        return self.nCCD * self.dram_cycle

    @property
    def tRowMissRR(self) -> float:
        return (self.nRTP + self.nRP + self.nRCDRD - self.nCCD) * self.dram_cycle

    @property
    def tRowMissWR(self) -> float:
        return (self.nWR + self.nRP + self.nRCDRD - self.nCCD) * self.dram_cycle


@dataclass(frozen=True)
class GddrPimEnergyCoefficients:
    """Energy in pJ per bit, except ACT (pJ per command) and PU_MAC (pJ per MAC)."""

    ACT: float
    RD: float
    WR: float
    RD_PIM: float
    WR_PIM: float
    sram_RD: float
    sram_WR: float
    PU_MAC: float
    dq: float

    def __post_init__(self) -> None:
        _validate_nonnegative_numbers(self)


@dataclass(frozen=True)
class GddrPimConfig:
    topology: GddrPimTopology
    timing: GddrPimTiming
    energy: GddrPimEnergyCoefficients


def _require_keys(value: object, keys: set[str], section: str) -> dict:
    if not isinstance(value, dict) or value.keys() != keys:
        raise ValueError(f"AiM {section} must define {', '.join(sorted(keys))}")
    return value


def _read_yaml(path: Path, keys: set[str]) -> dict:
    with path.open(encoding="utf-8") as stream:
        return _require_keys(yaml.safe_load(stream), keys, path.name)


def _read_topology(values: object) -> GddrPimTopology:
    raw = _require_keys(
        values,
        {"num_channels", "num_banks_per_channel", "num_banks_per_pu", "num_pu_rows",
         "num_bank_rows", "row_buffer_size", "num_global_buffer", "burst_size",
         "external_io_datarate", "pim_burst_size"},
        "pim.topology",
    )
    return GddrPimTopology(
        num_channels=raw["num_channels"],
        banks_per_channel=raw["num_banks_per_channel"],
        num_banks_per_pu=raw["num_banks_per_pu"],
        num_pu_rows=raw["num_pu_rows"],
        num_bank_rows=raw["num_bank_rows"],
        row_buffer_size=raw["row_buffer_size"],
        global_buffer_rows=raw["num_global_buffer"],
        external_io_width=raw["burst_size"],
        internal_io_width=raw["pim_burst_size"],
        external_io_datarate=raw["external_io_datarate"],
    )


def _read_timing(path: Path, *, reset_cycles: int) -> GddrPimTiming:
    raw = _read_yaml(path, {"Logic", "DRAM"})
    logic = _require_keys(raw["Logic"], {"cycle_time"}, "Logic")
    dram = _require_keys(raw["DRAM"], {"cycle_time", "timing_constants"}, "DRAM")
    constants = _require_keys(
        dram["timing_constants"], {"nCCD", "nRTP", "nRP", "nRCDRD", "nWR"}, "DRAM.timing_constants",
    )
    return GddrPimTiming(
        dram_cycle=dram["cycle_time"], logic_cycle=logic["cycle_time"],
        reset_cycles=reset_cycles, **constants,
    )


def _read_energy(
    path: Path, technology: dict, *, internal_io_width: int, logic_cycle: float,
) -> GddrPimEnergyCoefficients:
    raw = _read_yaml(path, {"DRAM", "SRAM", "PU", "DQ"})
    dram_process, logic_process = technology["dram_process"], technology["logic_process"]
    try:
        dram = _require_keys(raw["DRAM"][dram_process], {"energy"}, f"DRAM.{dram_process}")
        dram_energy = _require_keys(
            dram["energy"], {"ACT", "RD", "WR", "RD_PIM", "WR_PIM"}, f"DRAM.{dram_process}.energy",
        )
        sram = raw["SRAM"][logic_process]["energy"]
        pu_mac = raw["PU"][logic_process]["energy"]["fp16"][logic_cycle]
        dq = raw["DQ"]["energy"]
        return GddrPimEnergyCoefficients(**dram_energy, sram_RD=sram["RD"], sram_WR=sram["WR"], PU_MAC=pu_mac, dq=dq)
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"AiM {path.name} has no valid energy profile for DRAM {dram_process!r}, logic {logic_process!r}, "
            f"{internal_io_width}-bit internal I/O and {logic_cycle} ns logic cycle"
        ) from error


def _load_config(
    path: Path, *, schema: str, pu_rows: int, internal_io_width: int, has_gemm: bool,
) -> GddrPimConfig:
    path = Path(path)
    document = _read_yaml(path, {"schema_version", "pim"})
    if document["schema_version"] != schema:
        raise ValueError(f"schema_version must be {schema}")
    sections = {"topology", "technology", "inputs"}
    if has_gemm:
        sections.add("gemm")
    pim = _require_keys(document["pim"], sections, "pim")
    topology = _read_topology(pim["topology"])
    if topology.num_pu_rows != pu_rows or topology.internal_io_width != internal_io_width:
        raise ValueError(f"{schema} requires {pu_rows} PU rows and {internal_io_width}-bit internal I/O")

    reset_cycles = 0
    if has_gemm:
        gemm = _require_keys(pim["gemm"], {"pu_double_buffer_reset_cycles"}, "pim.gemm")
        reset_cycles = gemm["pu_double_buffer_reset_cycles"]
    technology = _require_keys(pim["technology"], {"logic_process", "dram_process"}, "pim.technology")
    inputs = _require_keys(pim["inputs"], {"timing_config", "energy_config"}, "pim.inputs")
    for name, value in inputs.items():
        if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
            raise ValueError(f"AiM {name} must be a relative path")
    timing = _read_timing(path.parent / inputs["timing_config"], reset_cycles=reset_cycles)
    energy = _read_energy(
        path.parent / inputs["energy_config"], technology,
        internal_io_width=topology.internal_io_width, logic_cycle=timing.logic_cycle,
    )
    return GddrPimConfig(topology, timing, energy)


def load_aim_config(path: Path) -> GddrPimConfig:
    """Load the one-row GDDR AiM device profile."""
    return _load_config(path, schema="aim_device_v1", pu_rows=1, internal_io_width=256, has_gemm=False)


def load_h2llm_config(path: Path) -> GddrPimConfig:
    """Load the four-row LPDDR H2LLM device profile."""
    return _load_config(path, schema="h2llm_device_v1", pu_rows=4, internal_io_width=512, has_gemm=True)
