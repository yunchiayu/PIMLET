"""Shared PIMLET floorplan geometry and material calibration."""

from abc import ABC, abstractmethod
from pathlib import Path

import yaml

try:
    from typing import override
except ImportError:  # Python 3.10 and 3.11: override is only a type-checking annotation.
    def override(method):
        return method

from ..models import FloorplanBlock
from ..paths import DEFAULT_CFG_DIR
from .writers import write_flp, write_ptrace


_MATERIALS = yaml.safe_load(
    (Path(DEFAULT_CFG_DIR) / "floorplan_materials.yml").read_text(encoding="utf-8")
)


class GenMpooiBase(ABC):
    def __init__(self,
                 logic_temp_C_max: float = 100.0,
                 mem_temp_C_max: float = 95.0,
                 hotspot_exe_path: str = "hotspot",
                 cfg_file_dir: str = "./",
                 input_file_dir: str = "./",
                 output_file_dir: str = "./",
                 chiplet_spacing: float = 0.1 * 1e-3,
                 interposer_spacing: float = 0.2 * 1e-3,
                 ptrace_steps: int = 4):
        self.logic_temp_C_max = logic_temp_C_max
        self.mem_temp_C_max = mem_temp_C_max
        self.hotspot_exe_path = hotspot_exe_path
        self.cfg_file_dir = cfg_file_dir
        self.input_file_dir = input_file_dir
        self.output_file_dir = output_file_dir
        self.chiplet_spacing = chiplet_spacing
        self.interposer_spacing = interposer_spacing
        self.ptrace_steps = ptrace_steps

        self.dummy_block_heat_capacity = _MATERIALS["dummy"]["heat_capacity_J_per_m3K"]
        self.dummy_block_resistivity = _MATERIALS["dummy"]["resistivity_mK_per_W"]
        self.silicon_heat_capacity = _MATERIALS["silicon"]["heat_capacity_J_per_m3K"]
        self.silicon_resistivity = 1 / _MATERIALS["silicon"]["conductivity_W_per_mK"]

        self.interposer_x = None
        self.interposer_y = None

    @abstractmethod
    def _compute_interposer_size(self) -> tuple[float, float]:
        ...

    def _compute_tim_size(self) -> tuple[float, float]:
        interposer_x, interposer_y = self._compute_interposer_size()
        return interposer_x, interposer_y * 2 + self.interposer_spacing

    def _silicon_block(self, name: str, x: float, y: float, left: float,
                       bottom: float, power: float) -> FloorplanBlock:
        return FloorplanBlock(
            name, x, y, left, bottom, power,
            apply_special_thermal=True,
            heat_capacity=self.silicon_heat_capacity,
            resistivity=self.silicon_resistivity,
        )

    def _dummy_block(self, name: str, x: float, y: float, left: float,
                     bottom: float) -> FloorplanBlock:
        return FloorplanBlock(
            name, x, y, left, bottom,
            apply_special_thermal=True,
            heat_capacity=self.dummy_block_heat_capacity,
            resistivity=self.dummy_block_resistivity,
        )

    def _get_interposer_blocks(self, prefix: str) -> list[FloorplanBlock]:
        interposer_x, interposer_y = self._compute_interposer_size()
        blocks = [
            FloorplanBlock(f"{prefix}0", interposer_x, interposer_y, 0.0, 0.0),
            FloorplanBlock(
                f"{prefix}1", interposer_x, interposer_y,
                0.0, interposer_y + self.interposer_spacing,
            ),
        ]
        if self.interposer_spacing > 0.0:
            blocks.append(self._dummy_block(
                f"{prefix}DUMMY_GAP", interposer_x, self.interposer_spacing,
                0.0, interposer_y,
            ))
        return blocks

    @abstractmethod
    def _get_chip_blocks(self) -> list[FloorplanBlock]:
        ...

    _write_flp = staticmethod(write_flp)

    @abstractmethod
    def get_power_area_info(self) -> dict:
        ...

    def gen_flp(self, output_dir: str | Path = ".") -> None:
        """Write all four layers into an existing directory, defaulting to cwd."""
        output_dir = Path(output_dir)
        self._write_flp(output_dir / "interposer.flp", self._get_interposer_blocks("INTERPOSER"))
        self._write_flp(output_dir / "microbump.flp", self._get_interposer_blocks("MICROBUMP"))
        self._write_flp(output_dir / "chip.flp", self._get_chip_blocks())
        tim_x, tim_y = self._compute_tim_size()
        self._write_flp(output_dir / "tim.flp", [FloorplanBlock("TIM0", tim_x, tim_y, 0.0, 0.0)])

    def gen_ptrace(self, output_dir: str | Path = ".") -> None:
        """Write power rows in chip-block order, rebuilding from current state."""
        chip_blocks = self._get_chip_blocks()
        write_ptrace(Path(output_dir) / "mpgddr.ptrace", chip_blocks, self.ptrace_steps)

    def run(self) -> dict:
        from ..runner import run_hotspot

        return run_hotspot(self)
