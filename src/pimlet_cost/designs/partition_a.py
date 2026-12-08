"""Partition A topology, power, manufacturing cost, and thermal adaptation."""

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
    IO_CSL_M2L_DramSide, IO_CSL_M2L_LogicSide, IO_Logic2Logic,
)
from ..thermal_simulator import Chiplet as ThermalSimChiplet, GenMpooiParA, design_run_paths


class PimletACostEval(CostBase):
    def __init__(self):
        super().__init__()
        # Chiplet and interposer objects are created by _build().
        self.compute_chiplet_io_list: list[IOBase] | None = None
        self.center_chiplet_io_list: list[IOBase] | None = None
        self.dram_chiplet_center_io_list: list[IOBase] | None = None
        self.dram_chiplet_edge_io_list: list[IOBase] | None = None

        self.built_compute_chiplet: Chiplet | None = None
        self.built_center_chiplet: Chiplet | None = None
        self.built_dram_chiplet_center: Chiplet | None = None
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

        self.energy_per_bit_compute_to_center_pJ: float
        self.energy_per_bit_center_to_compute_pJ: float

        # Inter-PIMLET communication energy (e.g., synchronization).
        self.energy_per_bit_center_to_center_pJ: float

        self.cost_package_pins: float

    def _build(self):
        # Build the top half of PIMLET A; the bottom half is symmetric.
        self.compute_chiplet_io_list = [
            # GDL connections to the two DRAM chiplets.
            IO_GDL_LogicSide(
                name="gdl_north",
                chip_edge="north",
            ),
            IO_GDL_LogicSide(
                name="gdl_south",
                chip_edge="south",
            ),
            # CSL connections to the two DRAM chiplets.
            IO_CSL_L2M_LogicSide(
                name="csl_north",
                chip_edge="north",
            ),
            IO_CSL_L2M_LogicSide(
                name="csl_south",
                chip_edge="south",
            ),
            # Logic-to-logic data bus through DRAM.
            IO_GDL_LogicSide(
                name="databus_south",
                chip_edge="south",
            ),
            # CSL through DRAM.
            IO_CSL_M2L_LogicSide(
                name="csl_south_with_center",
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

        # Center chiplet IOs.
        self.center_chiplet_io_list = [
            # Logic-to-logic data bus through DRAM.
            IO_GDL_LogicSide(
                name="databus_north",
                chip_edge="north",
            ),
            IO_GDL_LogicSide(
                name="databus_south",
                chip_edge="south",
            ),
            # CSL through DRAM.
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

        # Center DRAM relays signals between compute and center chiplets.
        self.dram_chiplet_center_io_list = [
            # GDL connection to the compute chiplet.
            IO_GDL_DramSide(
                name="gdl_north",
                chip_edge="north",
            ),
            # CSL connection to the compute chiplet.
            IO_CSL_L2M_DramSide(
                name="csl_north",
                chip_edge="north",
            ),
            # Logic-to-logic data bus through DRAM.
            IO_GDL_DramSide(
                name="databus_north",
                chip_edge="north",
            ),
            IO_GDL_DramSide(
                name="databus_south",
                chip_edge="south",
            ),
            # CSL through DRAM.
            IO_CSL_L2M_DramSide(
                name="csl_north",
                chip_edge="north",
            ),
            IO_CSL_M2L_DramSide(
                name="csl_south",
                chip_edge="south",
            ),
        ]

        # Edge DRAM interfaces only with the compute chiplet.
        self.dram_chiplet_edge_io_list = [
            # GDL connection to the compute chiplet.
            IO_GDL_DramSide(
                name="gdl_south",
                chip_edge="south",
            ),
            # CSL connection to the compute chiplet.
            IO_CSL_L2M_DramSide(
                name="csl_south",
                chip_edge="south",
            ),
        ]

        # Create the chiplets.
        self.built_compute_chiplet = Chiplet(
            name="logic_compute_chiplet",
        )

        self.built_center_chiplet = Chiplet(
            name="logic_center_chiplet",
        )

        self.built_dram_chiplet_center = Chiplet(
            name="mem_dram_chiplet_center",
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
        ls_energy_per_bit = calc_level_shifter_energy_per_bit_pJ(self.cfg.chiplet_io_voltage)
        bank_energy_scaling = self._dram_bank_scaler.get_bank_scaling_energy(
            org_gdl_num=self._aim_die_info["gdl_per_bank"],
            target_gdl_num=self.cfg.dram_bank_gdl_num,
        )
        # Estimate peak compute and DRAM access power.
        # Edge DRAM: CSL level shifting and GDL driving energy.
        wire_length_mm = (
            self.built_compute_chiplet.microbump_depth['north']
            + self.built_dram_chiplet_edge.microbump_depth['south']
            + self.asm_cfg.die_separation
        )
        # CSL level shifting occurs on the DRAM side.
        csl_ls_energy_pJ = ls_energy_per_bit * csl_num_per_bank * bank_num_x
        gdl_energy_pJ_overhead = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * gdl_num_per_bank * bank_num_x
        gdl_energy_pim = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * gdl_num_per_bank * bank_num_x
            * bank_energy_scaling
        )
        peak_power_W_edge_dram_chiplet = (
            (csl_ls_energy_pJ + gdl_energy_pim + gdl_energy_pJ_overhead) * tccdl_freq * 1e-12
        )
        # Center DRAM also relays signals between compute and center chiplets.
        intra_pimlet_bus_bits = gdl_num_per_bank + csl_num_per_bank
        databus_intra_pimlet_ls_energy_pJ = ls_energy_per_bit * intra_pimlet_bus_bits
        wire_length_mm = (
            self.built_compute_chiplet.microbump_depth['south']
            + self.built_dram_chiplet_center.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        databus_intra_pimlet_gdl_energy0_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * intra_pimlet_bus_bits
        peak_power_W_center_dram_chiplet = (
            peak_power_W_edge_dram_chiplet
            + (databus_intra_pimlet_ls_energy_pJ + databus_intra_pimlet_gdl_energy0_pJ) * tccdl_freq
            * 1e-12
        )

        # Center logic: driving power for intra-PIMLET IOs.
        wire_length_mm = (
            self.built_center_chiplet.microbump_depth['north']
            + self.built_dram_chiplet_center.microbump_depth['south']
            + self.asm_cfg.die_separation
        )
        databus_intra_pimlet_gdl_energy1_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * intra_pimlet_bus_bits
        # Account for the north and south interfaces.
        peak_power_W_center_chiplet = (
            2 * databus_intra_pimlet_gdl_energy1_pJ * tccdl_freq * 1e-12
        )

        # Compute logic: GEMM power and CSL driving.
        wire_length0_mm = (
            self.built_compute_chiplet.microbump_depth['north']
            + self.built_dram_chiplet_edge.microbump_depth['south']
            + self.asm_cfg.die_separation
        )
        csl0_energy_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length0_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=False,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * csl_num_per_bank * bank_num_x
        wire_length1_mm = (
            self.built_compute_chiplet.microbump_depth['south']
            + self.built_dram_chiplet_center.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        csl1_energy_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length1_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=False,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * csl_num_per_bank * bank_num_x

        gemm_pwr_W = self._logic_chip_scaler.get_gemm_unit_pwr_W(
            num_mac=self.cfg.compute_chiplet_num_mac_gemm,
            frequency_MHz=self.cfg.compute_chiplet_frequency_MHz,
            node=self.cfg.compute_chiplet_process_node,
        )
        peak_power_W_compute_chiplet = (
            (csl0_energy_pJ + csl1_energy_pJ) * tccdl_freq * 1e-12
            + gemm_pwr_W
        )

        # Energy per bit for PIM read/write.
        wire_length_mm = (
            self.built_compute_chiplet.microbump_depth['south']
            + self.built_dram_chiplet_center.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        csl_ls_energy_overhead_pJ = ls_energy_per_bit * csl_num_per_bank  # Level shifter.
        csl_energy_overhead_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=False,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * csl_num_per_bank
        gdl_energy_overhead_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        ) * gdl_num_per_bank
        gdl_ls_energy_overhead_pJ = ls_energy_per_bit * gdl_num_per_bank
        gdl_energy_pim_pJ = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * gdl_num_per_bank * bank_energy_scaling
        )

        self.energy_per_bit_org_pJ = (
            self._aim_die_info["energy_per_bit_pim_pJ"] * bank_energy_scaling
        )
        self.energy_per_bit_pim_read_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_pim_pJ
            + gdl_energy_overhead_pJ
        ) / gdl_num_per_bank
        self.energy_per_bit_pim_read_overhead_pJ = (
            (csl_ls_energy_overhead_pJ + csl_energy_overhead_pJ + gdl_energy_overhead_pJ)
            / gdl_num_per_bank
        )

        self.energy_per_bit_pim_write_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_pim_pJ
            + gdl_energy_overhead_pJ
            + gdl_ls_energy_overhead_pJ
        ) / gdl_num_per_bank
        self.energy_per_bit_pim_write_overhead_pJ = (
            csl_ls_energy_overhead_pJ
            + csl_energy_overhead_pJ
            + gdl_energy_overhead_pJ
            + gdl_ls_energy_overhead_pJ
        ) / gdl_num_per_bank

        # Energy per bit for intra-PIMLET compute-to-center transfers.
        wire_length0_mm = (
            self.built_compute_chiplet.microbump_depth['south']
            + self.built_dram_chiplet_center.microbump_depth['north']
            + self.asm_cfg.die_separation
        )
        wire_length1_mm = (
            self.built_center_chiplet.microbump_depth['north']
            + self.built_dram_chiplet_center.microbump_depth['south']
            + self.asm_cfg.die_separation
        )

        energy_per_bit_compute_to_center0_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length0_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        )
        energy_per_bit_compute_to_center1_pJ = calc_interposer_energy_per_bit_pJ(
            wire_length_mm=wire_length1_mm,
            VDDL=self.cfg.chiplet_io_voltage,
            bi_dir=True,
            override_wire_length_mm=self.cfg.chiplet_io_wirelength_mm,
        )
        self.energy_per_bit_compute_to_center_pJ = (
            energy_per_bit_compute_to_center0_pJ
            + energy_per_bit_compute_to_center1_pJ
            + ls_energy_per_bit
        )
        self.energy_per_bit_center_to_compute_pJ = (
            energy_per_bit_compute_to_center0_pJ
            + energy_per_bit_compute_to_center1_pJ
            + ls_energy_per_bit
        )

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
            "center_dram_chiplet": peak_power_W_center_dram_chiplet,
            "center_chiplet": peak_power_W_center_chiplet,
            "compute_chiplet": peak_power_W_compute_chiplet
        }

    def _run(self, power_ground_ubump_aware=True):
        # Compute chiplet core dimensions.
        # DRAM banks determine chiplet width; logic area determines height.
        page_size = self._aim_die_info["page_size_b"]
        num_inter_pimlet_io = self._aim_die_info["gdl_per_bank"]
        dram_bank_x, dram_bank_y = self._get_dram_bank_size_mm()
        center_chiplet_area_mm2 = self._get_center_chiplet_area_mm2()
        compute_chiplet_area_mm2 = self._get_compute_chiplet_area_mm2()

        num_dram_banks_x = self._aim_die_info["bank_num_x"]
        num_dram_banks_y = self._aim_die_info["bank_num_y"]
        chiplet_width = (
            dram_bank_x * num_dram_banks_x
            + self._aim_die_info["bank_spacing_x"] * (num_dram_banks_x - 1)
        )

        dram_chiplet_x = center_chiplet_x = compute_chiplet_x = chiplet_width
        center_chiplet_y = center_chiplet_area_mm2 / center_chiplet_x
        compute_chiplet_y = compute_chiplet_area_mm2 / compute_chiplet_x
        dram_chiplet_y = dram_bank_y
        # Configure chiplet IOs.
        # The top and bottom compute chiplets have symmetric IOs.
        num_gdl_ios_1edge = num_dram_banks_x * self.cfg.dram_bank_gdl_num
        num_csl_1bank = page_size // self.cfg.dram_bank_gdl_num
        num_csl_ios_1edge = num_dram_banks_x * num_csl_1bank
        num_databus_intra_pimletA = self.cfg.dram_bank_gdl_num

        # Inter-PIMLET IOs are assigned to the center chiplet.
        num_inter_pimlet_io_compute_chiplet = 0
        num_inter_pimlet_io_center_chiplet = num_inter_pimlet_io

        # Compute: bank GDL/CSL north/south, relay data/CSL,
        # and inter-PIMLET IOs west/east.
        self._configure_ios(
            self.compute_chiplet_io_list,
            (
                num_gdl_ios_1edge, num_gdl_ios_1edge,
                num_csl_ios_1edge, num_csl_ios_1edge,
                num_databus_intra_pimletA, num_csl_1bank,
                num_inter_pimlet_io_compute_chiplet, num_inter_pimlet_io_compute_chiplet,
            ),
            self.cfg.compute_chiplet_process_node,
        )
        # Center: relay data north/south, relay CSL north/south, inter-PIMLET west/east.
        self._configure_ios(
            self.center_chiplet_io_list,
            (
                num_databus_intra_pimletA, num_databus_intra_pimletA,
                num_csl_1bank, num_csl_1bank,
                num_inter_pimlet_io_center_chiplet, num_inter_pimlet_io_center_chiplet,
            ),
            self.cfg.center_chiplet_process_node,
        )
        # Center DRAM: bank GDL/CSL, relay data north/south, relay CSL north/south.
        self._configure_ios(
            self.dram_chiplet_center_io_list,
            (
                num_gdl_ios_1edge, num_csl_ios_1edge,
                num_databus_intra_pimletA, num_databus_intra_pimletA,
                num_csl_1bank, num_csl_1bank,
            ),
            self._aim_die_info["equivalent_process_node_nm"],
        )
        # Edge DRAM: bank GDL/CSL.
        self._configure_ios(
            self.dram_chiplet_edge_io_list,
            (num_gdl_ios_1edge, num_csl_ios_1edge),
            self._aim_die_info["equivalent_process_node_nm"],
        )

        # Configure chiplet geometry.
        # External pads are treated as a minor area contribution and omitted.
        self.built_compute_chiplet.set_cfg_and_run(
            count=self.cfg.num_pimlet_per_mpooi * 2,
            core_x=compute_chiplet_x,
            core_y=compute_chiplet_y,
            external_pad_count=0,
            voltage=VOLT_MAP[self.cfg.compute_chiplet_process_node],
            peak_power=0.0,
            io_expand_mode="yx",
            wafer_cfg=self.wafer_cfg_compute_chiplet,
            assembly_cfg=self.asm_cfg,
            chiplet_io_cfgs=self.compute_chiplet_io_list,
        )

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

        self.built_dram_chiplet_center.set_cfg_and_run(
            count=self.cfg.num_pimlet_per_mpooi * 2,
            core_x=dram_chiplet_x,
            core_y=dram_chiplet_y,
            external_pad_count=0,
            voltage=VOLT_MAP['dram'],
            peak_power=0.0,
            io_expand_mode="yx",
            wafer_cfg=self.wafer_cfg_dram,
            assembly_cfg=self.asm_cfg,
            chiplet_io_cfgs=self.dram_chiplet_center_io_list,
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
            self.built_compute_chiplet.set_cfg_and_run(
                count=self.cfg.num_pimlet_per_mpooi * 2,
                core_x=compute_chiplet_x,
                core_y=compute_chiplet_y,
                external_pad_count=0,
                voltage=VOLT_MAP[self.cfg.compute_chiplet_process_node],
                peak_power=peak_power_dict['compute_chiplet'],
                io_expand_mode="yx",
                wafer_cfg=self.wafer_cfg_compute_chiplet,
                assembly_cfg=self.asm_cfg,
                chiplet_io_cfgs=self.compute_chiplet_io_list,
            )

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

            self.built_dram_chiplet_center.set_cfg_and_run(
                count=self.cfg.num_pimlet_per_mpooi * 2,
                core_x=dram_chiplet_x,
                core_y=dram_chiplet_y,
                external_pad_count=0,
                voltage=VOLT_MAP['dram'],
                peak_power=peak_power_dict['center_dram_chiplet'],
                io_expand_mode="yx",
                wafer_cfg=self.wafer_cfg_dram,
                assembly_cfg=self.asm_cfg,
                chiplet_io_cfgs=self.dram_chiplet_center_io_list,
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

        compute_chiplet_actual_x = self.built_compute_chiplet.die_x
        compute_chiplet_actual_y = self.built_compute_chiplet.die_y

        center_chiplet_actual_x = self.built_center_chiplet.die_x
        center_chiplet_actual_y = self.built_center_chiplet.die_y

        dram_chiplet_center_actual_x = self.built_dram_chiplet_center.die_x
        dram_chiplet_center_actual_y = self.built_dram_chiplet_center.die_y

        dram_chiplet_edge_actual_x = self.built_dram_chiplet_edge.die_x
        dram_chiplet_edge_actual_y = self.built_dram_chiplet_edge.die_y
        interposer_x = (
            max(
                compute_chiplet_actual_x,
                center_chiplet_actual_x,
                dram_chiplet_center_actual_x,
                dram_chiplet_edge_actual_x,
            )
            * self.cfg.num_pimlet_per_mpooi
            + chiplet_spacing_mm * (self.cfg.num_pimlet_per_mpooi - 1)
        )
        interposer_y = (
            compute_chiplet_actual_y * 2
            + center_chiplet_actual_y
            + dram_chiplet_center_actual_y * 2
            + dram_chiplet_edge_actual_y * 2
            + chiplet_spacing_mm * 6
        )

        self.built_interposer.set_cfg_and_run(
            size_x=interposer_x,
            size_y=interposer_y,
            wafer_cfg=self.wafer_cfg_interposer,
            assembly_cfg=self.asm_cfg,
            stacked_chiplets=[
                self.built_center_chiplet,
                self.built_compute_chiplet,
                self.built_dram_chiplet_center,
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
        print(f"******************* Analysis Results for Pimlet A ******************")
        print(f"compute chiplet:")
        print(self.built_compute_chiplet.get_results())
        print(f"center chiplet:")
        print(self.built_center_chiplet.get_results())
        print(f"dram chiplet center:")
        print(self.built_dram_chiplet_center.get_results())
        print(f"dram chiplet edge:")
        print(self.built_dram_chiplet_edge.get_results())
        print(f"interposer:")
        print(self.built_interposer.get_results())
        print(f"Total package cost: {self.eval_cost_1package():.2f}")
        print(f"******************* Analysis Results for Pimlet A ******************")

    def run_thermal_sim(self) -> dict:
        # Cost geometry is in mm; the thermal model takes meters and Watts.
        # DRAM power includes CSL level shifting and GDL driving.
        thermal_chiplet_edge_dram = ThermalSimChiplet(
            name="edge_dram_chiplet",
            power=self.built_dram_chiplet_edge.peak_power,
            x=self.built_dram_chiplet_edge.die_x * 1e-3,
            y=self.built_dram_chiplet_edge.die_y * 1e-3,
        )

        thermal_chiplet_center_dram = ThermalSimChiplet(
            name="center_dram_chiplet",
            power=self.built_dram_chiplet_center.peak_power,
            x=self.built_dram_chiplet_center.die_x * 1e-3,
            y=self.built_dram_chiplet_center.die_y * 1e-3,
        )
        # Use the evaluated center logic power.
        thermal_chiplet_center_logic = ThermalSimChiplet(
            name="center_logic_chiplet",
            power=self.built_center_chiplet.peak_power,
            x=self.built_center_chiplet.die_x * 1e-3,
            y=self.built_center_chiplet.die_y * 1e-3,
        )
        # Compute logic: GEMM power and CSL driving.
        thermal_chiplet_compute = ThermalSimChiplet(
            name="compute_chiplet",
            power=self.built_compute_chiplet.peak_power,
            x=self.built_compute_chiplet.die_x * 1e-3,
            y=self.built_compute_chiplet.die_y * 1e-3,
        )

        print(f"******************* Thermal Info for Pimlet A ******************")
        print(ThermalSimChiplet.header())
        print(thermal_chiplet_edge_dram)
        print(thermal_chiplet_center_dram)
        print(thermal_chiplet_center_logic)
        print(thermal_chiplet_compute)

        # Run thermal simulation.
        suffix = (
            f"_parA__#pimlet{self.cfg.num_pimlet_per_mpooi}"
            f"_#node{self.cfg.compute_chiplet_process_node}"
            f"_#gdl{self.cfg.dram_bank_gdl_num}"
            f"_#mac{self.cfg.compute_chiplet_num_mac_gemm}"
        )
        thermal_sim = GenMpooiParA(
            merge_factor=self.cfg.num_pimlet_per_mpooi,
            mem_chiplet_edge=thermal_chiplet_edge_dram,
            mem_chiplet_inner=thermal_chiplet_center_dram,
            compute_chiplet=thermal_chiplet_compute,
            center_chiplet=thermal_chiplet_center_logic,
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
