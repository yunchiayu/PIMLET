"""Partition B topology, power, manufacturing cost, and thermal adaptation."""

from .base import CostBase, VOLT_MAP
from ..cost_calculator.chiplet import Chiplet
from ..cost_calculator.interposer import Interposer
from ..technology.utils.interface_energy import (
    calc_interposer_energy_per_bit_pJ,
    calc_level_shifter_energy_per_bit_pJ,
)
from ..cost_calculator.chiplet_ios import (
    IOBase, IO_GDL_LogicSide, IO_GDL_DramSide,
    IO_CSL_L2M_DramSide, IO_CSL_L2M_LogicSide,
    IO_Logic2Logic,
)
from ..thermal_simulator import Chiplet as ThermalSimChiplet, GenMpooiParB, design_run_paths


class PimletBCostEval(CostBase):
    def __init__(self):
        super().__init__()
        # Chiplet and interposer objects are created by _build().
        self.center_chiplet_io_list: list[IOBase] | None = None
        self.dram_chiplet_edge_io_list: list[IOBase] | None = None

        self.built_center_chiplet: Chiplet | None = None
        self.built_dram_chiplet_edge: Chiplet | None = None

        self.built_interposer: Interposer | None = None

        self._build()

        # Energy per bit for PIM access.
        self.energy_per_bit_org_pJ: float

        # Total PIM read energy per bit, including interface overhead.
        self.energy_per_bit_pim_read_pJ: float
        self.energy_per_bit_pim_read_overhead_pJ: float  # Read interface overhead.

        # Total PIM write energy per bit, including interface overhead.
        self.energy_per_bit_pim_write_pJ: float
        self.energy_per_bit_pim_write_overhead_pJ: float  # Write interface overhead.

        # Inter-PIMLET communication energy (e.g., synchronization).
        self.energy_per_bit_center_to_center_pJ: float

        self.cost_package_pins: float

    def _build(self):
        # Center chiplet IOs.
        self.center_chiplet_io_list = [
            # GDL connections to the north and south DRAM chiplets.
            IO_GDL_LogicSide(
                name="databus_north",
                chip_edge="north",
            ),
            IO_GDL_LogicSide(
                name="databus_south",
                chip_edge="south",
            ),
            # CSL connections to the north and south DRAM chiplets.
            IO_CSL_L2M_LogicSide(
                name="csl_north",
                chip_edge="north",
            ),
            IO_CSL_L2M_LogicSide(
                name="csl_south",
                chip_edge="south",
            ),
            # Inter-PIMLET IOs.
            IO_Logic2Logic(
                name="inter_pimlet_west",
                chip_edge="west",
            ),
            IO_Logic2Logic(
                name="inter_pimlet_east",
                chip_edge="east",
            ),
        ]

        # DRAM chiplet IOs.
        self.dram_chiplet_edge_io_list = [
            # GDL connection to the center chiplet.
            IO_GDL_DramSide(
                name="gdl_south",
                chip_edge="south",
            ),
            # CSL connection to the center chiplet.
            IO_CSL_L2M_DramSide(
                name="csl_south",
                chip_edge="south",
            ),
        ]

        # Create the chiplets.
        self.built_center_chiplet = Chiplet(
            name="logic_center_chiplet",
        )

        self.built_dram_chiplet_edge = Chiplet(
            name="mem_dram_chiplet_edge",
        )

        self.built_interposer = Interposer(
            name="interposer",
        )

    def _calc_peak_power(self) -> dict:
        gdl_num_per_bank = self.cfg.dram_bank_gdl_num
        csl_num_per_bank = self._aim_die_info["page_size_b"] // self.cfg.dram_bank_gdl_num
        bank_num_x = self._aim_die_info["bank_num_x"]
        tccdl_freq = 1 / self._aim_die_info["tccdl_ns"] * 1e9
        ls_energy_per_bit_pJ = calc_level_shifter_energy_per_bit_pJ(
            VDDL=self.cfg.chiplet_io_voltage,
        )
        bank_energy_scaling = self._dram_bank_scaler.get_bank_scaling_energy(
            org_gdl_num=self._aim_die_info["gdl_per_bank"],
            target_gdl_num=gdl_num_per_bank,
        )

        # Estimate peak compute and DRAM access power.
        # Edge DRAM: CSL level shifting and GDL driving energy.
        wire_length_mm = (
            self.built_dram_chiplet_edge.microbump_depth['south']
            + self.built_center_chiplet.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        ls_energy_pJ = ls_energy_per_bit_pJ * csl_num_per_bank * bank_num_x
        gdl_energy_overhead_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * gdl_num_per_bank * bank_num_x
        gdl_energy_pim_pJ = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * gdl_num_per_bank * bank_num_x
            * bank_energy_scaling
        )
        peak_power_W_edge_dram_chiplet = (
            (ls_energy_pJ + gdl_energy_overhead_pJ + gdl_energy_pim_pJ) * tccdl_freq * 1e-12
        )

        # Center logic: GEMM power and CSL driving.
        wire_length_mm = (
            self.built_dram_chiplet_edge.microbump_depth['south']
            + self.built_center_chiplet.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        csl_energy_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=False,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * csl_num_per_bank * bank_num_x
        gemm_pwr_W = self._logic_chip_scaler.get_gemm_unit_pwr_W(
            num_mac=self.cfg.center_chiplet_num_mac_gemm,
            frequency_MHz=self.cfg.center_chiplet_frequency_MHz,
            node=self.cfg.center_chiplet_process_node,
        )
        # Account for the north and south interfaces.
        peak_power_W_center_chiplet = (
            2 * csl_energy_pJ * tccdl_freq * 1e-12
            + gemm_pwr_W
        )

        # Energy per bit for PIM access.
        wire_length_mm = (
            self.built_dram_chiplet_edge.microbump_depth['south']
            + self.built_center_chiplet.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        csl_ls_energy_overhead_pJ = ls_energy_per_bit_pJ * csl_num_per_bank  # Level shifter.
        csl_energy_overhead_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=False,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * csl_num_per_bank  # CSL
        gdl_energy_overhead_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * gdl_num_per_bank  # GDL driving overhead.
        gdl_ls_energy_overhead_pJ = (
            ls_energy_per_bit_pJ * gdl_num_per_bank
        )  # GDL level shifter overhead.
        gdl_energy_pim_pJ = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * gdl_num_per_bank * bank_energy_scaling
        )

        self.energy_per_bit_org_pJ = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * bank_energy_scaling
        )
        self.energy_per_bit_pim_read_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_overhead_pJ
            + gdl_energy_pim_pJ
        ) / gdl_num_per_bank
        self.energy_per_bit_pim_read_overhead_pJ = (
            (csl_ls_energy_overhead_pJ + csl_energy_overhead_pJ + gdl_energy_overhead_pJ)
            / gdl_num_per_bank
        )
        self.energy_per_bit_pim_write_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_overhead_pJ
            + gdl_energy_pim_pJ
            + gdl_ls_energy_overhead_pJ
        ) / gdl_num_per_bank
        self.energy_per_bit_pim_write_overhead_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_overhead_pJ
            + gdl_ls_energy_overhead_pJ
        ) / gdl_num_per_bank

        # Energy per bit for inter-PIMLET communication.
        # the interface does not change in PIMLET design. The wire length is an estimation of microbump depth.
        wire_length_mm = 0.3 + 0.3 + self.asm_cfg.die_separation
        self.energy_per_bit_center_to_center_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        )

        return {
            "edge_dram_chiplet": peak_power_W_edge_dram_chiplet,
            "center_chiplet": peak_power_W_center_chiplet,
        }

    def _run(self, power_ground_ubump_aware=True):
        # Compute chiplet core dimensions.
        # DRAM banks determine chiplet width; logic area determines height.
        page_size = self._aim_die_info["page_size_b"]
        dram_bank_x, dram_bank_y = self._get_dram_bank_size_mm()
        center_chiplet_area_mm2 = self._get_center_chiplet_area_mm2()

        num_dram_banks_x = self._aim_die_info["bank_num_x"]
        num_dram_banks_y = self._aim_die_info["bank_num_y"]
        chiplet_width = (
            dram_bank_x * num_dram_banks_x
            + self._aim_die_info["bank_spacing_x"] * (num_dram_banks_x - 1)
        )

        dram_chiplet_x = center_chiplet_x = chiplet_width
        center_chiplet_y = center_chiplet_area_mm2 / center_chiplet_x
        dram_chiplet_y = dram_bank_y * 2
        # Configure chiplet IOs.
        num_gdl_ios_1edge = num_dram_banks_x * self.cfg.dram_bank_gdl_num
        num_csl_1bank = page_size // self.cfg.dram_bank_gdl_num
        num_csl_ios_1edge = num_dram_banks_x * num_csl_1bank
        num_inter_pimlet_io = self._aim_die_info["gdl_per_bank"]
        # Center: bank GDL north/south, bank CSL north/south, inter-PIMLET west/east.
        self._configure_ios(
            self.center_chiplet_io_list,
            (
                num_gdl_ios_1edge, num_gdl_ios_1edge,
                num_csl_ios_1edge, num_csl_ios_1edge,
                num_inter_pimlet_io, num_inter_pimlet_io,
            ),
            self.cfg.center_chiplet_process_node,
        )
        # Edge DRAM: bank GDL/CSL.
        self._configure_ios(
            self.dram_chiplet_edge_io_list,
            (num_gdl_ios_1edge, num_csl_ios_1edge),
            self._aim_die_info["equivalent_process_node_nm"],
        )

        # Configure chiplet geometry.
        # External pads are treated as a minor area contribution and omitted.
        self.built_center_chiplet.set_cfg_and_run(
            count=self.cfg.num_pimlet_per_mpooi,
            core_x=center_chiplet_x,
            core_y=center_chiplet_y,
            external_pad_count=0,
            voltage=VOLT_MAP[self.cfg.center_chiplet_process_node],
            peak_power=0.0,
            io_expand_mode="yx",
            wafer_cfg=self.wafer_cfg_center_chiplet,
            assembly_cfg=self.asm_cfg,
            chiplet_io_cfgs=self.center_chiplet_io_list,
        )

        self.built_dram_chiplet_edge.set_cfg_and_run(
            count=self.cfg.num_pimlet_per_mpooi * 2,
            core_x=dram_chiplet_x,
            core_y=dram_chiplet_y,
            external_pad_count=0,
            voltage=VOLT_MAP['dram'],
            peak_power=0.0,
            io_expand_mode="yx",
            wafer_cfg=self.wafer_cfg_dram,
            assembly_cfg=self.asm_cfg,
            chiplet_io_cfgs=self.dram_chiplet_edge_io_list,
        )
        # Estimate peak power using the initial chiplet geometry.
        peak_power_dict = self._calc_peak_power()
        if power_ground_ubump_aware:
            # Recompute geometry with power/ground microbump requirements.
            self.built_center_chiplet.set_cfg_and_run(
                count=self.cfg.num_pimlet_per_mpooi,
                core_x=center_chiplet_x,
                core_y=center_chiplet_y,
                external_pad_count=0,
                voltage=VOLT_MAP[self.cfg.center_chiplet_process_node],
                peak_power=peak_power_dict['center_chiplet'],
                io_expand_mode="yx",
                wafer_cfg=self.wafer_cfg_center_chiplet,
                assembly_cfg=self.asm_cfg,
                chiplet_io_cfgs=self.center_chiplet_io_list,
            )
            self.built_dram_chiplet_edge.set_cfg_and_run(
                count=self.cfg.num_pimlet_per_mpooi * 2,
                core_x=dram_chiplet_x,
                core_y=dram_chiplet_y,
                external_pad_count=0,
                voltage=VOLT_MAP['dram'],
                peak_power=peak_power_dict['edge_dram_chiplet'],
                io_expand_mode="yx",
                wafer_cfg=self.wafer_cfg_dram,
                assembly_cfg=self.asm_cfg,
                chiplet_io_cfgs=self.dram_chiplet_edge_io_list,
            )
        # Size the interposer from the final die dimensions and spacing.
        chiplet_spacing_mm = self.asm_cfg.die_separation

        center_chiplet_actual_x = self.built_center_chiplet.die_x
        center_chiplet_actual_y = self.built_center_chiplet.die_y

        dram_chiplet_edge_actual_x = self.built_dram_chiplet_edge.die_x
        dram_chiplet_edge_actual_y = self.built_dram_chiplet_edge.die_y
        interposer_x = (
            max(center_chiplet_actual_x, dram_chiplet_edge_actual_x) * self.cfg.num_pimlet_per_mpooi
            + chiplet_spacing_mm * (self.cfg.num_pimlet_per_mpooi - 1)
        )
        interposer_y = (
            center_chiplet_actual_y
            + dram_chiplet_edge_actual_y * 2
            + chiplet_spacing_mm * 2
        )

        self.built_interposer.set_cfg_and_run(
            size_x=interposer_x,
            size_y=interposer_y,
            wafer_cfg=self.wafer_cfg_interposer,
            assembly_cfg=self.asm_cfg,
            stacked_chiplets=[
                self.built_center_chiplet,
                self.built_dram_chiplet_edge,
            ],
        )

    def eval_cost_1package(self, power_ground_ubump_aware=True) -> float:
        # Evaluate chiplet and interposer cost.
        self._run(power_ground_ubump_aware)
        # Add package pin cost.
        pin_cost = self.asm_cfg.package_ball_cost
        tot_pin_count = (
            (self._gddr6_package_pin["power_balls"] + self._gddr6_package_pin["ground_balls"])
            * self.cfg.num_pimlet_per_mpooi
            + (
                self._gddr6_package_pin["ck_cmd_addr_A"]
                + self._gddr6_package_pin["ck_cmd_addr_B"]
                + self._gddr6_package_pin["ck_cmd_addr_shared"]
            )
            + (self._gddr6_package_pin["data_A"] + self._gddr6_package_pin["data_B"])
        )
        package_pin_cost = tot_pin_count * pin_cost
        self.cost_package_pins = package_pin_cost
        tot_cost = package_pin_cost + self.built_interposer.overall_cost * 2

        return tot_cost

    def analyze(self):
        print(f"****************Pimlet B Cost Analysis Results****************")
        print(f"Center chiplet results:")
        print(self.built_center_chiplet.get_results())
        print(f"Dram chiplet results:")
        print(self.built_dram_chiplet_edge.get_results())
        print(f"Interposer results:")
        print(self.built_interposer.get_results())
        print(f"Total package cost: {self.eval_cost_1package():.2f}")
        print(f"****************Pimlet B Cost Analysis Results****************")

    def run_thermal_sim(self):
        # Cost geometry is in mm; the thermal model takes meters and Watts.

        # Estimate peak compute and DRAM access power.
        # Edge DRAM: CSL level shifting and GDL driving energy.
        thermal_chiplet_edge_dram = ThermalSimChiplet(
            name="edge_dram_chiplet",
            power=self.built_dram_chiplet_edge.peak_power,
            x=self.built_dram_chiplet_edge.die_x * 1e-3,
            y=self.built_dram_chiplet_edge.die_y * 1e-3,
        )
        # Center logic: GEMM power and CSL driving.
        thermal_chiplet_center_dram = ThermalSimChiplet(
            name="center_chiplet",
            power=self.built_center_chiplet.peak_power,
            x=self.built_center_chiplet.die_x * 1e-3,
            y=self.built_center_chiplet.die_y * 1e-3,
        )

        print(f"******************* Thermal Info for Pimlet B ******************")
        print(ThermalSimChiplet.header())
        print(thermal_chiplet_edge_dram)
        print(thermal_chiplet_center_dram)

        # Run thermal simulation.
        suffix = (
            f"_parB_#pimlet{self.cfg.num_pimlet_per_mpooi}"
            f"_#node{self.cfg.center_chiplet_process_node}"
            f"_#gdl{self.cfg.dram_bank_gdl_num}"
            f"_#mac{self.cfg.center_chiplet_num_mac_gemm}"
        )
        thermal_sim = GenMpooiParB(
            merge_factor=self.cfg.num_pimlet_per_mpooi,
            mem_chiplet=thermal_chiplet_edge_dram,
            center_chiplet=thermal_chiplet_center_dram,
            logic_temp_C_max=100.0,
            mem_temp_C_max=95.0,
            **design_run_paths(suffix),
        )

        try:
            result = thermal_sim.run()
            print(f"Thermal simulation: {result}")
            return result
        except Exception as e:
            print(f"Thermal simulation failed with error: {e}")
            return {
                "result": False,
            }
