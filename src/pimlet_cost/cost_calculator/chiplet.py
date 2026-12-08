"""Mutable chiplet geometry, manufacturing yield, and cost in mm and USD."""

import math

from .wafer import WaferBase
from .assembly import AssemblyBase
from .formulas import compute_die_yield, compute_die_cost, compute_microbump_size
from .chiplet_ios import IOBase


class Chiplet:
    def __init__(self, name: str):
        self.name: str = name
        self.count: int = None  # Number of identical chiplets on the interposer.
        self.core_x: float = None
        self.core_y: float = None
        self.external_pad_count: int = None
        self.voltage: float = None
        self.peak_power: float = None
        self.io_expand_mode: str = None  # "x_only", "y_only", "yx"
        self.wafer_cfg: WaferBase = None
        self.chiplet_io_cfgs: list[IOBase | None] = None
        self.assembly_cfg: AssemblyBase = None

        # Derived geometry, constraint flags, and manufacturing results.
        self.flag_bump_limited = False
        self.flag_interposer_pitch_limited = False

        self.core_area: float = None
        self.aspect_ratio: float = None
        self.io_area: float = None
        self.io_count_on_edges: int = None
        self.tot_num_signal: int = None
        self.tot_num_tsv: int = None
        self.tsv_area: float = None

        self.microbump_area: float = None
        self.microbump_depth: dict[str, float] = None
        self.die_x: float = None
        self.die_y: float = None
        self.io_pitch_on_edges: dict[str, float] = None
        self.die_area: float = None

        self.die_yield: float = None
        self.cost: float = None

    def _run(self):
        # Reset constraint flags before rebuilding the geometry.
        self.flag_bump_limited = False
        self.flag_interposer_pitch_limited = False

        self.core_area = self.core_x * self.core_y
        self.aspect_ratio = self.core_x / self.core_y
        self.io_area = sum(
            [io_cfg.get_interface_area() for io_cfg in self.chiplet_io_cfgs]
        )
        self.io_count_on_edges = self._compute_io_count_on_edges()
        # Signal count includes chiplet interfaces, power delivery, and external IO.
        self.tot_num_signal = self._get_signal_count_total()
        # TSVs serve external IO and power delivery; PG pads also consume bump area.
        self.tot_num_tsv = (
            self._get_signal_count_external_io()
            + self._get_signal_count_power_delivery()
        )
        self.tot_num_pgpad = self._get_signal_count_power_delivery()
        self.tsv_area = self._get_tsv_area()

        # Expand core dimensions for IO/TSV area before applying placement limits.
        self.die_x, self.die_y = self._compute_die_dimensions()
        assert (
            abs(
                self.die_x * self.die_y
                - (self.core_area + self.io_area + self.tsv_area)
            )
            < 1e-6
        ), (
            f"Die area calculation error: die_area={self.die_area}, "
            f"core_area={self.core_area}, io_area={self.io_area}, "
            f"tsv_area={self.tsv_area}"
        )

        self.die_x, self.die_y = self._update_die_dimensions_for_ubump()
        self.die_x, self.die_y = self._update_die_dimensions_for_pitch()
        self.io_pitch_on_edges = self._compute_io_pitch_on_edges()
        self.die_area = self.die_x * self.die_y

        self.die_yield = self.compute_yield()
        self.cost = self.compute_cost()

    def set_cfg_and_run(
        self,
        count: int,
        core_x: float,
        core_y: float,
        external_pad_count: int,
        voltage: float,
        peak_power: float,
        io_expand_mode: str,
        wafer_cfg: WaferBase,
        chiplet_io_cfgs: list[IOBase],
        assembly_cfg: AssemblyBase,
    ):
        self.count = count
        self.core_x = core_x
        self.core_y = core_y
        self.external_pad_count = external_pad_count
        self.voltage = voltage
        self.peak_power = peak_power
        self.io_expand_mode = io_expand_mode
        self.wafer_cfg = wafer_cfg
        self.chiplet_io_cfgs = chiplet_io_cfgs
        self.assembly_cfg = assembly_cfg

        self._run()

    def _compute_io_count_on_edges(self) -> dict[str, int]:
        io_count = {"east": 0, "west": 0, "north": 0, "south": 0}
        for io_cfg in self.chiplet_io_cfgs:
            io_count[io_cfg.chip_edge] += io_cfg.get_count()
        return io_count

    def _compute_io_pitch_on_edges(self) -> dict[str, float]:
        io_pitch = {}
        for edge in ["east", "west", "north", "south"]:
            if self.io_count_on_edges[edge] > 0:
                if edge in ["east", "west"]:
                    io_pitch[edge] = self.die_y / (self.io_count_on_edges[edge] + 1)
                else:
                    io_pitch[edge] = self.die_x / (self.io_count_on_edges[edge] + 1)
            else:
                io_pitch[edge] = 1e9  # Sentinel for an edge without IO.
        return io_pitch

    def _compute_die_dimensions(self) -> tuple[float, float]:
        # Expand dimensions for IO on the assigned edges; lengths are in mm.
        die_x = self.core_x
        die_y = self.core_y
        if self.io_expand_mode == "yx":
            # First increase height, then use that height when increasing width.
            for io in self.chiplet_io_cfgs:
                if io.chip_edge in ["north", "south"]:
                    die_y += io.get_interface_area() / die_x
            for io in self.chiplet_io_cfgs:
                if io.chip_edge in ["east", "west"]:
                    die_x += io.get_interface_area() / die_y
            die_x += self.tsv_area / die_y

        elif self.io_expand_mode == "x_only":
            for io in self.chiplet_io_cfgs:
                die_x += io.get_interface_area() / die_y
            die_x += self.tsv_area / die_y

        elif self.io_expand_mode == "y_only":
            for io in self.chiplet_io_cfgs:
                die_y += io.get_interface_area() / die_x
            die_y += self.tsv_area / die_x
        else:
            raise ValueError(f"Invalid io_expand_mode: {self.io_expand_mode}")

        return die_x, die_y

    def _get_signal_count_chiplet_interface(self) -> int:
        chiplet_interface_count = sum(self.io_count_on_edges.values())
        return chiplet_interface_count

    def _get_signal_count_power_delivery(self) -> int:
        # Pad area is in mm²; current density is in A/mm² and voltage is in V.
        pad_area = math.pi * (self.assembly_cfg.bonding_pitch / 4) ** 2
        current_per_pad = self.assembly_cfg.max_pad_current_density * pad_area
        power_per_pad = current_per_pad * self.voltage
        # Count both power and ground pads after rounding the power-pad demand.
        num_power_delivery_pads = math.ceil(self.peak_power / power_per_pad) * 2
        return num_power_delivery_pads

    def _get_signal_count_external_io(self) -> int:
        return self.external_pad_count

    def _get_signal_count_total(self) -> int:
        return (
            self._get_signal_count_chiplet_interface()
            + self._get_signal_count_power_delivery()
            + self._get_signal_count_external_io()
        )

    def _get_tsv_area(self) -> float:
        return self.tot_num_tsv * self.assembly_cfg.tsv_area

    def _update_die_dimensions_for_pitch(self) -> tuple[float, float]:
        current_x, current_y = self.die_x, self.die_y
        required_north, required_south, required_east, required_west = 0.0, 0.0, 0.0, 0.0
        # Sum required edge lengths in mm, then satisfy both opposing edges.
        for io_cfg in self.chiplet_io_cfgs:
            edge = io_cfg.chip_edge
            if edge == "north":
                required_north += io_cfg.get_count() * io_cfg.min_interposer_pitch
            elif edge == "south":
                required_south += io_cfg.get_count() * io_cfg.min_interposer_pitch
            elif edge == "east":
                required_east += io_cfg.get_count() * io_cfg.min_interposer_pitch
            elif edge == "west":
                required_west += io_cfg.get_count() * io_cfg.min_interposer_pitch

        required_x = max(required_north, required_south)
        required_y = max(required_east, required_west)

        if required_x > current_x:
            current_x = required_x
            self.flag_interposer_pitch_limited = True
        if required_y > current_y:
            current_y = required_y
            self.flag_interposer_pitch_limited = True
        return current_x, current_y

    def _update_die_dimensions_for_ubump(self) -> tuple[float, float]:
        # PIMLET placement heuristic: reserve west/east strips, fit north/south
        # bumps in the remaining width, then append power/ground bump rows.
        # All pitch, reach, spacing, and depth values below are in mm.
        bump_pitch = self.assembly_cfg.bonding_pitch
        reach = IOBase.reach
        die_spacing = self.assembly_cfg.die_separation

        max_edge_depth = (reach - die_spacing) / 2.0
        if max_edge_depth <= 0:
            raise ValueError(
                "Die separation is too large for the given IO reach. "
                "No bumps can be placed!"
            )

        current_x, current_y = self.die_x, self.die_y

        required_x = current_x  # Keep the die width fixed for bump placement.

        microbump_area_tot = 0.0
        microbump_depth = {'west': 0.0, 'east': 0.0, 'north': 0.0, 'south': 0.0}

        inter_pimlet_depth_budget = 0.3  # Fixed model assumption, in mm.
        assert inter_pimlet_depth_budget <= max_edge_depth

        required_y_left = compute_microbump_size(
            self.io_count_on_edges["west"],
            pitch=bump_pitch,
            fix_depth=inter_pimlet_depth_budget,
        )
        required_y_right = compute_microbump_size(
            self.io_count_on_edges["east"],
            pitch=bump_pitch,
            fix_depth=inter_pimlet_depth_budget,
        )
        required_y0 = max(required_y_left, required_y_right)

        # North/south IOs use the width remaining between the west/east strips.
        intra_pimlet_width_budget = current_x - inter_pimlet_depth_budget * 2
        assert intra_pimlet_width_budget > 0
        required_y_top = compute_microbump_size(
            self.io_count_on_edges["north"],
            pitch=bump_pitch,
            fix_width=intra_pimlet_width_budget,
        )
        required_y_bottom = compute_microbump_size(
            self.io_count_on_edges["south"],
            pitch=bump_pitch,
            fix_width=intra_pimlet_width_budget,
        )
        assert (
            required_y_top < max_edge_depth and required_y_bottom < max_edge_depth
        ), (
            f"required_y_top: {required_y_top}, "
            f"required_y_bottom: {required_y_bottom}, max_edge_depth: {max_edge_depth}"
        )
        required_y1 = required_y_top + required_y_bottom

        required_y = max(required_y0, required_y1)

        self.flag_bump_limited = required_y > current_y

        current_x, current_y = max(current_x, required_x), max(current_y, required_y)
        # Power/ground rows span the full width after signal bumps are placed.
        required_y_pg = compute_microbump_size(
            self.tot_num_pgpad, pitch=bump_pitch, fix_width=current_x
        )
        current_y += required_y_pg

        microbump_depth['west'] = inter_pimlet_depth_budget
        microbump_depth['east'] = inter_pimlet_depth_budget
        microbump_depth['north'] = required_y_top
        microbump_depth['south'] = required_y_bottom
        self.microbump_area = (
            (required_y_left + required_y_right) * inter_pimlet_depth_budget
            + (required_y_top + required_y_bottom) * required_x
            + required_y_pg * current_x
        )
        self.microbump_depth = microbump_depth
        return max(current_x, required_x), max(current_y, required_y)

    def compute_yield(self) -> float:
        die_yield = compute_die_yield(self.wafer_cfg, self.die_area)
        return die_yield

    def compute_cost(self, debug: bool = False) -> float:
        die_cost_perfect_yield = compute_die_cost(self.die_x, self.die_y, self.wafer_cfg)
        die_cost = die_cost_perfect_yield / self.die_yield
        return die_cost

    def get_results(self) -> dict:
        results = {
            "name": self.name,
            "count": self.count,
            "die_x": self.die_x,
            "die_y": self.die_y,
            "die_area": self.die_area,
            "core_x": self.core_x,
            "core_y": self.core_y,
            "core_area": self.core_area,
            "io_area": self.io_area,
            "tsv_area": self.tsv_area,
            "io_on_edges": self.io_count_on_edges,
            "total_signal_count": self.tot_num_signal,
            "total_tsv_count": self.tot_num_tsv,
            "microbump_area": self.microbump_area,
            "microbump_depth": self.microbump_depth,
            "yield": self.die_yield,
            "cost": self.cost,
            "flag_bump_limited": self.flag_bump_limited,
            "flag_interposer_pitch_limited": self.flag_interposer_pitch_limited,
        }
        return results
