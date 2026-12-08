"""Chiplet IO state and calibrated interface area models in mm²."""

from abc import ABC, abstractmethod
import math
from pathlib import Path
from typing import Any, Dict

import yaml

from ..technology.utils.vlsi_scaling import VlsiScaler

__all__ = [
    "IOBase",
    "IO_GDL_LogicSide",
    "IO_GDL_DramSide",
    "IO_CSL_L2M_LogicSide",
    "IO_CSL_L2M_DramSide",
    "IO_CSL_M2L_LogicSide",
    "IO_CSL_M2L_DramSide",
    "IO_Logic2Logic",
]


def _load_io_data(file_path: str) -> Dict[str, Any]:
    """Load the single interface-area calibration from the selected YAML file."""
    if file_path is None:
        file_path = (
            Path(__file__).resolve().parent.parent
            / 'technology'
            / 'data'
            / 'chiplet_interface.yml'
        )
    with open(file_path, 'r') as f:
        data = yaml.safe_load(f)

    return data['area']


class IOBase(ABC):
    reach = 2.0  # Reach in mm for the model's EM/UCIe assumptions.

    def __init__(
        self,
        name: str,
        chip_edge: str,
        min_interposer_pitch: float = 1.0e-3,
    ):
        # Minimum pitch in mm; the model assumes 1 um at 1 Gbps.
        self.min_interposer_pitch = min_interposer_pitch
        self.name = name
        self.process_node: int = None
        self.count: int = None
        self.chip_edge = chip_edge
        self.area_per_bit: float = None

        assert self.chip_edge in ["east", "west", "north", "south"], "Invalid chip edge"

    def set_cfg_and_run(self, process_node: int, count: int | float):
        self.process_node = process_node
        self.count = math.ceil(count)
        self._set_area_per_bit()

    @abstractmethod
    def _set_area_per_bit(self) -> float:
        ...

    def get_area_per_bit(self) -> float:
        return self.area_per_bit

    def get_interface_area(self) -> float:
        return self.area_per_bit * self.count

    def get_count(self) -> int:
        return self.count


class _ChipletIO(IOBase):
    """Own one area calibration and the common buffer/ESD scaling."""

    def __init__(
        self,
        name: str,
        chip_edge: str,
        file_path: str = None,
        min_interposer_pitch: float = 1.0e-3,
    ):
        super().__init__(name, chip_edge, min_interposer_pitch=min_interposer_pitch)
        self.io_data = _load_io_data(file_path)

    def _scaled_buffer_and_esd_area(self) -> tuple[float, float]:
        component_areas = self.io_data["component_area_mm2"]
        area_buf = component_areas["buffer"]
        area_esd = component_areas["esd"]
        area_buf_scaled = VlsiScaler.area_scaling(
            source_node=self.io_data["process_node_nm"],
            target_node=self.process_node,
            source_area=area_buf,
        )
        area_esd_scaled = VlsiScaler.area_scaling(
            source_node=self.io_data["process_node_nm"],
            target_node=self.process_node,
            source_area=area_esd,
            mode="metal_pitch",
        )
        return area_buf_scaled, area_esd_scaled


class IO_GDL_LogicSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # Bidirectional GDL logic-side area: two buffers and one ESD capacitor.
        area_ls = 0.0
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 0.0 + area_buf_scaled * 2.0 + area_esd_scaled

        self.area_per_bit = area_tot


class IO_GDL_DramSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # DRAM-side GDL adds one unscaled level shifter to two buffers and ESD.
        area_ls = self.io_data["component_area_mm2"]["level_shifter"]
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 1.0 + area_buf_scaled * 2.0 + area_esd_scaled

        self.area_per_bit = area_tot


# Column-select line, logic to memory.
class IO_CSL_L2M_LogicSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # The transmitting logic side contributes one buffer.
        area_ls = 0.0
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 0.0 + area_buf_scaled + area_esd_scaled * 0.0

        self.area_per_bit = area_tot


# Column-select line, logic to memory.
class IO_CSL_L2M_DramSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # The receiving DRAM side adds an unscaled level shifter, buffer, and ESD.
        area_ls = self.io_data["component_area_mm2"]["level_shifter"]
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 1.0 + area_buf_scaled + area_esd_scaled

        self.area_per_bit = area_tot


# Column-select line, memory to logic; Partition A routes CSL through DRAM dies.
class IO_CSL_M2L_LogicSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # The receiving logic side contributes one buffer and ESD capacitor.
        area_ls = 0.0
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 0.0 + area_buf_scaled + area_esd_scaled

        self.area_per_bit = area_tot


class IO_CSL_M2L_DramSide(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # The transmitting DRAM side contributes one buffer.
        area_ls = 0.0
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 0.0 + area_buf_scaled + area_esd_scaled * 0.0

        self.area_per_bit = area_tot


class IO_Logic2Logic(_ChipletIO):
    def _set_area_per_bit(self) -> float:
        # Bidirectional logic IO uses two buffers and ESD, without a level shifter.
        area_ls = 0.0
        area_ls_scaled = area_ls
        area_buf_scaled, area_esd_scaled = self._scaled_buffer_and_esd_area()

        area_tot = area_ls_scaled * 0.0 + area_buf_scaled * 2.0 + area_esd_scaled

        self.area_per_bit = area_tot
