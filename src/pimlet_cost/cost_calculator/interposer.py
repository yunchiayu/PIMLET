"""Interposer geometry, assembly yield, and aggregated manufacturing cost."""

import math

from .wafer import WaferBase
from .assembly import AssemblyBase
from .chiplet import Chiplet
from .formulas import (
    compute_die_yield,
    compute_die_cost,
    compute_assembly_cost,
    compute_assembly_yield,
)


class Interposer:
    def __init__(self, name: str):
        self.name: str = name
        self.size_x: float = None
        self.size_y: float = None
        self.wafer_cfg: WaferBase = None
        self.stacked_chiplets: list[Chiplet] = None
        self.assembly_cfg: AssemblyBase = None

        # Derived geometry, yields, and manufacturing costs.
        self.die_area: float = None
        self.aspect_ratio: float = None
        self.num_chiplets: int = None
        self.num_microbumps: int = None
        self.num_tsvs: int = None

        self.interposer_stitching_yield: float = None
        self.interposer_die_yield: float = None
        self.interposer_asm_yield: float = None

        self.chiplet_logic_cost: float = None
        self.chiplet_mem_cost: float = None
        self.interposer_die_cost: float = None
        self.interposer_assembly_cost: float = None
        self.overall_cost: float = None

    def _run(self):
        # Dimensions are in mm; bump/TSV totals include each chiplet's count.
        self.die_area = self.size_x * self.size_y
        self.aspect_ratio = self.size_x / self.size_y
        self.num_chiplets = self._get_num_chiplets()
        self.num_microbumps = self._get_num_microbumps()
        self.num_tsvs = self._get_num_tsvs()

        self.interposer_stitching_yield = self.compute_interposer_stitching_yield()
        self.interposer_die_yield = self.compute_interposer_die_yield()
        self.interposer_asm_yield = self.compute_interposer_asm_yield()

        # Charge each cost component for assembly losses before summing in USD.
        self.chiplet_logic_cost, self.chiplet_mem_cost = self.compute_chiplet_cost()
        self.chiplet_logic_cost = self.chiplet_logic_cost / self.interposer_asm_yield
        self.chiplet_mem_cost = self.chiplet_mem_cost / self.interposer_asm_yield
        self.interposer_die_cost = (
            self.compute_interposer_die_cost() / self.interposer_asm_yield
        )
        self.interposer_assembly_cost = (
            self.compute_interposer_assembly_cost() / self.interposer_asm_yield
        )
        self.overall_cost = self.compute_overall_cost()

    def set_cfg_and_run(
        self,
        size_x: float,
        size_y: float,
        wafer_cfg: WaferBase,
        stacked_chiplets: list[Chiplet],
        assembly_cfg: AssemblyBase,
    ):
        self.size_x = size_x
        self.size_y = size_y
        self.wafer_cfg = wafer_cfg
        self.stacked_chiplets = stacked_chiplets
        self.assembly_cfg = assembly_cfg

        self._run()

    def _get_num_chiplets(self) -> int:
        total_chiplets = 0
        for chiplet in self.stacked_chiplets:
            total_chiplets += chiplet.count
        return total_chiplets

    def _get_num_microbumps(self) -> int:
        total_signals = 0
        for chiplet in self.stacked_chiplets:
            total_signals += chiplet.tot_num_signal * chiplet.count
        return total_signals

    def _get_num_tsvs(self) -> int:
        tsv_count = 0
        for chiplet in self.stacked_chiplets:
            tsv_count += chiplet.tot_num_tsv * chiplet.count
        return tsv_count

    def _get_num_stiches(self) -> int:
        # The model permits reticle stitching only along the longer x dimension.
        reticle_size_long = max(self.wafer_cfg.reticle_x, self.wafer_cfg.reticle_y)
        reticle_size_short = min(self.wafer_cfg.reticle_x, self.wafer_cfg.reticle_y)

        if self.size_x > reticle_size_short or self.size_y > reticle_size_short:
            assert (
                self.size_x > self.size_y and self.size_y <= reticle_size_short
            ), (
                f"{self.name}: Currently only support interposer larger in x dimension. "
                f"Interposer size: ({self.size_x:.2f} mm, {self.size_y:.2f} mm), "
                f"Reticle size: ({self.wafer_cfg.reticle_x:.2f} mm, "
                f"{self.wafer_cfg.reticle_y:.2f} mm)"
            )

        num_splits_long = math.ceil(self.size_x / reticle_size_long)
        return num_splits_long - 1

    def compute_interposer_stitching_yield(self) -> float:
        n_stitches = self._get_num_stiches()
        stitch_yield = self.wafer_cfg.stiching_yield ** n_stitches
        return stitch_yield

    def compute_interposer_die_yield(self) -> float:
        die_yield = compute_die_yield(self.wafer_cfg, self.die_area)
        return die_yield

    def compute_interposer_asm_yield(self) -> float:
        asm_yield = compute_assembly_yield(
            cfg_assembly=self.assembly_cfg,
            n_chips=self.num_chiplets,
            n_bonds=self.num_microbumps,
            n_tsvs=self.num_tsvs,
        )
        return asm_yield

    def compute_chiplet_cost(self) -> tuple[float:, float]:
        # Keep logic and memory costs separate for the result breakdown.
        chiplet_cost_logic = 0.0
        chiplet_cost_mem = 0.0
        for chiplet in self.stacked_chiplets:
            if "logic" in chiplet.name.lower():
                chiplet_cost_logic += chiplet.compute_cost() * chiplet.count
            elif "mem" in chiplet.name.lower():
                chiplet_cost_mem += chiplet.compute_cost() * chiplet.count
            else:
                raise ValueError(
                    f"Unknown chiplet type in name: {chiplet.name}. "
                    "Please include 'logic' or 'mem' in the chiplet name "
                    "to indicate its type."
                )
        return chiplet_cost_logic, chiplet_cost_mem

    def compute_interposer_die_cost(self) -> float:
        die_cost_perfect_yield = compute_die_cost(
            self.size_x, self.size_y, self.wafer_cfg
        )
        die_cost = die_cost_perfect_yield / (
            self.interposer_die_yield * self.interposer_stitching_yield
        )

        return die_cost

    def compute_interposer_assembly_cost(self) -> float:
        asm_cost = compute_assembly_cost(
            cfg_assembly=self.assembly_cfg, n_chips=self.num_chiplets
        )
        return asm_cost

    def compute_overall_cost(self) -> float:
        overall_cost = (
            self.chiplet_logic_cost
            + self.chiplet_mem_cost
            + self.interposer_die_cost
            + self.interposer_assembly_cost
        )
        return overall_cost

    def get_results(self) -> dict:
        results = {
            "name": self.name,
            "size_x": self.size_x,
            "size_y": self.size_y,
            "die_area": self.die_area,
            "aspect_ratio": self.aspect_ratio,
            "num_chiplets": self.num_chiplets,
            "num_microbumps": self.num_microbumps,
            "num_tsvs": self.num_tsvs,
            "interposer_stitching_yield": self.interposer_stitching_yield,
            "interposer_die_yield": self.interposer_die_yield,
            "interposer_asm_yield": self.interposer_asm_yield,
            "chiplet_logic_cost": self.chiplet_logic_cost,
            "chiplet_mem_cost": self.chiplet_mem_cost,
            "interposer_die_cost": self.interposer_die_cost,
            "interposer_assembly_cost": self.interposer_assembly_cost,
            "overall_cost": self.overall_cost,
        }
        return results
