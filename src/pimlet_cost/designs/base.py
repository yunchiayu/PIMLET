"""Common technology inputs and geometry helpers for cost evaluation."""

from abc import ABC, abstractmethod
from typing import Any, Tuple

from .config import PimletCostConfig
from ..cost_calculator.assembly import SiliconSimultaneousBonding
from ..cost_calculator.wafer import (
    WaferBase,
    WaferLogic7nm,
    WaferLogic10nm,
    WaferLogic14nm,
    WaferLogic20nm,
    WaferDram1y,
    WaferInterposerSilicon,
)
from ..cost_calculator.chiplet_ios import IOBase
from ..technology.utils.dram_bank_scaling import DramBankScaler
from ..technology.utils.gddr6 import GDDR6PackagePin, AimInfo
from ..technology.utils.logic_chip_scaling import LogicChipScaler
from ..technology.utils.vlsi_scaling import VlsiScaler


WAFER_CFG_MAP = {
    7: WaferLogic7nm,
    10: WaferLogic10nm,
    14: WaferLogic14nm,
    20: WaferLogic20nm,
    "dram": WaferDram1y,
    "interposer": WaferInterposerSilicon,
}

VOLT_MAP = {
    7: 0.7,
    10: 0.75,
    14: 0.8,
    "dram": 1.25,
}


class CostBase(ABC):
    def __init__(self):
        self.cfg: PimletCostConfig = None
        self.asm_cfg = SiliconSimultaneousBonding()
        self.wafer_cfg_dram = WAFER_CFG_MAP["dram"]()
        self.wafer_cfg_interposer = WAFER_CFG_MAP["interposer"]()
        self.wafer_cfg_center_chiplet: WaferBase | None = None
        self.wafer_cfg_compute_chiplet: WaferBase | None = None

        self._dram_bank_scaler = DramBankScaler()
        self._logic_chip_scaler = LogicChipScaler()
        self._gddr6_package_pin = GDDR6PackagePin
        self._aim_die_info = AimInfo

    def _get_dram_bank_size_mm(self) -> Tuple[float, float]:
        # The area table gives scale factors in height, length order.
        scaling_y, scaling_x = self._dram_bank_scaler.get_bank_scaling_area(
            org_gdl_num=self._aim_die_info["gdl_per_bank"],
            target_gdl_num=self.cfg.dram_bank_gdl_num,
        )
        aim_y = self._aim_die_info["bank_y_ext"]
        aim_x = self._aim_die_info["bank_x"]

        dram_bank_x = aim_x * scaling_x
        dram_bank_y = aim_y * scaling_y

        return dram_bank_x, dram_bank_y

    def _get_center_chiplet_area_mm2(self) -> float:
        cs_area_org_mm2 = self._aim_die_info["cs_x"] * self._aim_die_info["cs_y"]
        # Estimate the DRAM center stripe area at the target node by averaging
        # the metal pitch and gate area scaling estimates.
        cs_area_scaled_mm2_metal_pitch = VlsiScaler.area_scaling(
            source_area=cs_area_org_mm2,
            source_node=self._aim_die_info["equivalent_process_node_nm"],
            target_node=self.cfg.center_chiplet_process_node,
            mode='metal_pitch',
        )
        cs_area_scaled_mm2_gate_area = VlsiScaler.area_scaling(
            source_area=cs_area_org_mm2,
            source_node=self._aim_die_info["equivalent_process_node_nm"],
            target_node=self.cfg.center_chiplet_process_node,
            mode='gate_area',
        )
        cs_area_scaled_mm2 = (cs_area_scaled_mm2_metal_pitch + cs_area_scaled_mm2_gate_area) / 2

        gemm_area_mm2 = self._logic_chip_scaler.get_gemm_unit_area_mm2(
            num_mac=self.cfg.center_chiplet_num_mac_gemm,
            frequency_MHz=self.cfg.center_chiplet_frequency_MHz,
            node=self.cfg.center_chiplet_process_node,
        )
        vec_unit_area_mm2 = self._logic_chip_scaler.get_vec_unit_area_mm2(
            num_tap=self.cfg.center_chiplet_tab_vec,
            frequency_MHz=self.cfg.center_chiplet_frequency_MHz,
            node=self.cfg.center_chiplet_process_node,
        )
        sram_area_mm2 = self._logic_chip_scaler.get_buffer_area_mm2(
            buffer_size_KB=self.cfg.center_chiplet_sram_size_KB,
            frequency_MHz=self.cfg.center_chiplet_frequency_MHz,
            node=self.cfg.center_chiplet_process_node,
            area_efficiency=self.cfg.center_chiplet_sram_area_efficiency,
        )

        tot_area_mm2 = cs_area_scaled_mm2 + (
            gemm_area_mm2 + vec_unit_area_mm2 + sram_area_mm2
        ) / self.cfg.logic_die_utilization

        return tot_area_mm2

    def _get_compute_chiplet_area_mm2(self) -> float:
        gemm_area_mm2 = self._logic_chip_scaler.get_gemm_unit_area_mm2(
            num_mac=self.cfg.compute_chiplet_num_mac_gemm,
            frequency_MHz=self.cfg.compute_chiplet_frequency_MHz,
            node=self.cfg.compute_chiplet_process_node,
        )
        vec_unit_area_mm2 = self._logic_chip_scaler.get_vec_unit_area_mm2(
            num_tap=self.cfg.compute_chiplet_tab_vec,
            frequency_MHz=self.cfg.compute_chiplet_frequency_MHz,
            node=self.cfg.compute_chiplet_process_node,
        )
        sram_area_mm2 = self._logic_chip_scaler.get_buffer_area_mm2(
            buffer_size_KB=self.cfg.compute_chiplet_sram_size_KB,
            frequency_MHz=self.cfg.compute_chiplet_frequency_MHz,
            node=self.cfg.compute_chiplet_process_node,
            area_efficiency=self.cfg.compute_chiplet_sram_area_efficiency,
        )
        tot_area_mm2 = gemm_area_mm2 + vec_unit_area_mm2 + sram_area_mm2
        tot_area_mm2 /= self.cfg.logic_die_utilization
        return tot_area_mm2

    def _configure_ios(
        self, ios: list[IOBase], counts: tuple[int, ...], process_node: int
    ) -> None:
        """Configure the existing interfaces in their topology's construction order."""
        for index, count in enumerate(counts):
            ios[index].set_cfg_and_run(process_node=process_node, count=count)

    def set_config(self, cfg: PimletCostConfig):
        self.cfg = cfg
        if self.cfg.center_chiplet_process_node is not None:
            self.wafer_cfg_center_chiplet = WAFER_CFG_MAP[self.cfg.center_chiplet_process_node]()
        if self.cfg.compute_chiplet_process_node is not None:
            self.wafer_cfg_compute_chiplet = WAFER_CFG_MAP[self.cfg.compute_chiplet_process_node]()

    @abstractmethod
    def _build(self):
        # Construct the chiplets, interposer, and package components.
        ...

    @abstractmethod
    def _run(self):
        # Configure the components and evaluate the current design.
        ...

    @abstractmethod
    def eval_cost_1package(self) -> float:
        ...

    @abstractmethod
    def analyze(self):
        ...

    @abstractmethod
    def run_thermal_sim(self):
        ...

    @abstractmethod
    def _calc_peak_power(self) -> Any:
        ...
