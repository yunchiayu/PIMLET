"""Mutable inputs shared by the AiM and PIMLET cost evaluators."""

from dataclasses import dataclass


@dataclass
class PimletCostConfig:
    num_pimlet_per_mpooi: int = None
    dram_bank_gdl_num: int = None  # GDLs per bank (256 in baseline AiM).

    logic_die_utilization: float = 0.7
    chiplet_io_voltage: float = 0.7

    chiplet_io_wirelength_mm: float = None

    center_chiplet_process_node: int = None  # nm, e.g. 7, 10, 14.
    center_chiplet_frequency_MHz: float = None  # e.g. 1000.0 MHz.
    center_chiplet_num_mac_gemm: int = None
    center_chiplet_tab_vec: int = None  # Vector taps on the center die.
    center_chiplet_sram_size_KB: int = None
    center_chiplet_sram_area_efficiency: float = 0.65

    compute_chiplet_process_node: int = None
    compute_chiplet_frequency_MHz: float = None
    compute_chiplet_num_mac_gemm: int = None  # MACs per compute die.
    compute_chiplet_tab_vec: int = None  # Vector taps per compute die.
    compute_chiplet_sram_size_KB: int = None
    compute_chiplet_sram_area_efficiency: float = 0.65
