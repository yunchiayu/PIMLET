"""Load HBM-PIM profiles and derive its physical hierarchy."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Literal

import yaml

from workload.capacity import Capacity


def _valid_number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class HbmPimTopology:
    num_stacks: int
    num_dies_per_stack: int
    num_pch_per_die: int
    num_banks_per_pch: int
    num_bank_rows: int
    row_buffer_size: int  # bits per bank row
    internal_io_width: int  # bits per internal burst
    burst_size: int  # bits per external burst
    external_io_width: int  # bits per stack interface
    external_io_datarate: float  # Gbps per external I/O lane
    global_buffer_rows: int  # rows per pCH and operand region
    num_banks_per_pu: int
    num_pu_rows: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "external_io_datarate":
                if not _valid_number(value) or value <= 0:
                    raise ValueError("external_io_datarate must be finite and positive")
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a positive integer")
        if any(width % 16 for width in (self.burst_size, self.internal_io_width, self.external_io_width)):
            raise ValueError("HBM-PIM I/O widths must contain whole FP16 elements")
        if self.row_buffer_size % self.internal_io_width:
            raise ValueError("row_buffer_size must contain whole internal bursts")
        if self.num_banks_per_pch % self.num_banks_per_pu:
            raise ValueError("Each pCH must contain whole PU bank groups")
        if self.row_buffer_size < self.num_banks_per_pch * 16:
            raise ValueError("The global buffer must fit one FP16 output per bank")

    @property
    def num_pch_per_stack(self) -> int:
        return self.num_dies_per_stack * self.num_pch_per_die

    @property
    def num_banks_per_stack(self) -> int:
        return self.num_pch_per_stack * self.num_banks_per_pch

    @property
    def device_capacity(self) -> Capacity:
        """Capacity represented by the modeled banks across the role's stacks."""
        return Capacity(self.num_stacks * self.num_banks_per_stack * self.num_bank_rows * self.row_buffer_size)

    @property
    def external_bandwidth(self) -> float:
        """Shared bandwidth of one stack, in bits/ns."""
        return self.external_io_width * self.external_io_datarate


@dataclass(frozen=True)
class HbmPimTiming:
    dram_cycle: float  # ns
    logic_cycle: float  # ns
    nCCD: int
    nRTP: int
    nRP: int
    nRCDRD: int
    nWR: int

    def __post_init__(self) -> None:
        if any(not _valid_number(value) or value <= 0 for value in (self.dram_cycle, self.logic_cycle)):
            raise ValueError("HBM-PIM clock periods must be finite and positive")
        if any(type(value) is not int or value <= 0
               for value in (self.nCCD, self.nRTP, self.nRP, self.nRCDRD, self.nWR)):
            raise ValueError("HBM-PIM DRAM timing constants must be positive integers")
        if min(self.tRowMissRR, self.tRowMissWR) < 0:
            raise ValueError("HBM-PIM row-miss times must be nonnegative")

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
class HbmPimEnergyCoefficients:
    """Energy in pJ/bit, except ACT in pJ/command and PU_MAC in pJ/MAC."""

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
        for field in fields(self):
            value = getattr(self, field.name)
            if not _valid_number(value) or value < 0:
                raise ValueError(f"{field.name} energy must be finite and nonnegative")


@dataclass(frozen=True)
class HbmPimConfig:
    topology: HbmPimTopology
    timing: HbmPimTiming
    energy: HbmPimEnergyCoefficients
    kernel_role: Literal["both", "gemm", "attention"] = "both"

    def __post_init__(self) -> None:
        if self.kernel_role not in ("both", "gemm", "attention"):
            raise ValueError("kernel_role must be 'both', 'gemm', or 'attention'")


def load_hbm_pim_config(path: Path) -> HbmPimConfig:
    """Read one HBM-PIM profile and its referenced timing and energy files."""
    path = Path(path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        if document["schema_version"] != "hbm_pim_device_v1":
            raise ValueError("schema_version must be hbm_pim_device_v1")
        pim = document["pim"]
        topology = HbmPimTopology(**pim["topology"])
        inputs = pim["inputs"]
        timing_path, energy_path = (Path(inputs[key]) for key in ("timing_config", "energy_config"))
        if timing_path.is_absolute() or energy_path.is_absolute():
            raise ValueError("HBM-PIM timing and energy paths must be relative")
        timing_yaml = yaml.safe_load((path.parent / timing_path).read_text(encoding="utf-8"))
        timing = HbmPimTiming(
            dram_cycle=timing_yaml["DRAM"]["cycle_time"],
            logic_cycle=timing_yaml["Logic"]["cycle_time"],
            **timing_yaml["DRAM"]["timing_constants"],
        )
        raw = yaml.safe_load((path.parent / energy_path).read_text(encoding="utf-8"))
        dram_process = pim["technology"]["dram_process"]
        logic_process = pim["technology"]["logic_process"]
        sram = raw["SRAM"][logic_process]["energy"]
        energy = HbmPimEnergyCoefficients(
            **raw["DRAM"][dram_process]["energy"],
            sram_RD=sram["RD"], sram_WR=sram["WR"],
            PU_MAC=raw["PU"][logic_process]["energy"]["fp16"][timing.logic_cycle],
            dq=raw["DQ"]["energy"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid HBM-PIM profile at {path}: {error}") from error
    return HbmPimConfig(topology, timing, energy, document.get("kernel_role", "both"))


load_attacc_config = load_hbm_pim_config
