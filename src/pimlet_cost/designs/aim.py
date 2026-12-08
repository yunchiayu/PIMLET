"""AiM die and package manufacturing-cost evaluation."""

from .base import CostBase
from ..cost_calculator.chiplet import Chiplet


class AiMCostEval(CostBase):
    def __init__(self):
        super().__init__()
        self.built_dram_chiplet_center: Chiplet

        self._build()

        self.cost_package_pins: float

    def _build(self):
        self.built_dram_chiplet_center = Chiplet(name="aim")

    def _run(self):
        die_x = self._aim_die_info["die_x"]
        die_y = self._aim_die_info["die_y"]

        self.built_dram_chiplet_center.set_cfg_and_run(
            count=1,
            core_x=die_x,
            core_y=die_y,
            external_pad_count=0,
            voltage=1.25,
            peak_power=1.8,
            io_expand_mode="yx",
            wafer_cfg=self.wafer_cfg_dram,
            assembly_cfg=self.asm_cfg,
            chiplet_io_cfgs=[],
        )

    def eval_cost_1package(self) -> float:
        self._run()

        pin_cost = self.asm_cfg.package_ball_cost
        tot_pin_count = (
            (self._gddr6_package_pin["power_balls"] + self._gddr6_package_pin["ground_balls"])
            + (
                self._gddr6_package_pin["ck_cmd_addr_A"]
                + self._gddr6_package_pin["ck_cmd_addr_B"]
                + self._gddr6_package_pin["ck_cmd_addr_shared"]
            )
            + (self._gddr6_package_pin["data_A"] + self._gddr6_package_pin["data_B"])
        )
        package_pin_cost = tot_pin_count * pin_cost
        self.cost_package_pins = package_pin_cost
        tot_cost = package_pin_cost + (self.built_dram_chiplet_center.cost * 2)

        return tot_cost

    def analyze(self):
        print(self.built_dram_chiplet_center.get_results())
        print(f"Total package cost: {self.eval_cost_1package():.2f}")

    def run_thermal_sim(self):
        pass
