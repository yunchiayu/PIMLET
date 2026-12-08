"""PIMLET Partition A thermal geometry and power accounting."""

from .base import GenMpooiBase, override
from ..models import Chiplet, FloorplanBlock


class GenMpooiParA(GenMpooiBase):
    def __init__(self,
                 merge_factor: int,
                 mem_chiplet_edge: Chiplet,
                 mem_chiplet_inner: Chiplet,
                 compute_chiplet: Chiplet,
                 center_chiplet: Chiplet,
                 logic_temp_C_max: float =  100.0,
                 mem_temp_C_max: float = 95.0,
                 hotspot_exe_path: str = "hotspot",
                 cfg_file_dir: str = "./",
                 input_file_dir: str = "./",
                 output_file_dir: str = "./",
                 chiplet_spacing: float = 0.1 * 1e-3,
                 interposer_spacing: float = 0.2 * 1e-3,
                 ptrace_steps: int = 4):
        super().__init__(
            chiplet_spacing=chiplet_spacing, interposer_spacing=interposer_spacing, ptrace_steps=ptrace_steps,
            logic_temp_C_max=logic_temp_C_max, mem_temp_C_max=mem_temp_C_max, hotspot_exe_path=hotspot_exe_path,
            input_file_dir=input_file_dir, output_file_dir=output_file_dir, cfg_file_dir=cfg_file_dir
        )

        self.merge_factor = merge_factor
        self.mem_chiplet_edge = mem_chiplet_edge
        self.mem_chiplet_inner = mem_chiplet_inner
        self.compute_chiplet = compute_chiplet
        self.center_chiplet = center_chiplet


        assert abs(self.mem_chiplet_inner.x - self.center_chiplet.x) / max(self.mem_chiplet_inner.x, self.center_chiplet.x) < 0.05, "For this implementation, the mem and logic chiplets must have the similar x dimension."
        used_x = (self.mem_chiplet_inner.x + self.center_chiplet.x) / 2.0

        self.chiplet_x_for_all = used_x
        self.mem_chiplet_inner.x = used_x
        self.center_chiplet.x = used_x
        self.mem_chiplet_edge.x = used_x
        self.compute_chiplet.x = used_x

    def _compute_interposer_size(self) -> tuple[float, float]:
        if self.interposer_x is None or self.interposer_y is None:
            # compute the x, y size of the interposer based on the chiplet sizes and spacing
            x_size = self.chiplet_x_for_all * self.merge_factor + self.chiplet_spacing * (self.merge_factor - 1)
            y_size = self.center_chiplet.y + self.compute_chiplet.y * 2 + self.mem_chiplet_inner.y * 2 + self.mem_chiplet_edge.y * 2 + self.chiplet_spacing * 6
            self.interposer_x = x_size
            self.interposer_y = y_size
            return self.interposer_x, self.interposer_y
        return self.interposer_x, self.interposer_y

    def _get_chip_blocks(self) -> list[FloorplanBlock]:
        center_x, center_y = self.center_chiplet.x, self.center_chiplet.y
        compute_x, compute_y = self.compute_chiplet.x, self.compute_chiplet.y
        mem_edge_x, mem_edge_y = self.mem_chiplet_edge.x, self.mem_chiplet_edge.y
        mem_inner_x, mem_inner_y = self.mem_chiplet_inner.x, self.mem_chiplet_inner.y

        chiplet_x = self.chiplet_x_for_all

        interposer_x, interposer_y = self._compute_interposer_size()
        offset_y = interposer_y + self.interposer_spacing
        blocks = []



        for channel, base_y in ((0, 0.0), (1, offset_y)):
            prefix = f"CH{channel}"
            # place chiplets
            for i in range(self.merge_factor): # for all chiplets in the same channel
                xpos = self.chiplet_spacing * i + chiplet_x * i
                blocks.append(
                    self._silicon_block(
                        f"{prefix}MEM_EDGE_TOP{i}",
                        mem_edge_x,
                        mem_edge_y,
                        xpos,
                        base_y + self.chiplet_spacing * 6 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y + compute_y,
                        self.mem_chiplet_edge.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}LOGIC_TOP{i}",
                        compute_x,
                        compute_y,
                        xpos,
                        base_y + self.chiplet_spacing * 5 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y,
                        self.compute_chiplet.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}MEM_INNER_TOP{i}",
                        mem_inner_x,
                        mem_inner_y,
                        xpos,
                        base_y + self.chiplet_spacing * 4 + mem_edge_y + compute_y + mem_inner_y + center_y,
                        self.mem_chiplet_inner.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}LOGIC_CENTER{i}",
                        center_x,
                        center_y,
                        xpos,
                        base_y + self.chiplet_spacing * 3 + mem_edge_y + compute_y + mem_inner_y,
                        self.center_chiplet.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}MEM_INNER_BOTTOM{i}",
                        mem_inner_x,
                        mem_inner_y,
                        xpos,
                        base_y + self.chiplet_spacing * 2 + mem_edge_y + compute_y,
                        self.mem_chiplet_inner.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}LOGIC_BOTTOM{i}",
                        compute_x,
                        compute_y,
                        xpos,
                        base_y + self.chiplet_spacing * 1 + mem_edge_y,
                        self.compute_chiplet.power,
                    )
                )

                blocks.append(
                    self._silicon_block(
                        f"{prefix}MEM_EDGE_BOTTOM{i}",
                        mem_edge_x,
                        mem_edge_y,
                        xpos,
                        base_y + self.chiplet_spacing * 0,
                        self.mem_chiplet_edge.power,
                    )
                )


            # place dummy blocks for gaps between chiplets
            if self.chiplet_spacing > 0.0:
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H0",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 5 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y + compute_y,
                    )
                )
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H1",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 4 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y,
                    )
                )
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H2",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 3 + mem_edge_y + compute_y + mem_inner_y + center_y,
                    )
                )
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H3",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 2 + mem_edge_y + compute_y + mem_inner_y,
                    )
                )
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H4",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 1 + mem_edge_y + compute_y,
                    )
                )
                blocks.append(
                    self._dummy_block(
                        f"{prefix}DUMMY_GAP_H5",
                        interposer_x,
                        self.chiplet_spacing,
                        0.0,
                        base_y + self.chiplet_spacing * 0 + mem_edge_y,
                    )
                )


                for i in range(self.merge_factor - 1):
                    xgap = chiplet_x * (i + 1) + self.chiplet_spacing * i
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V0{i}",
                            self.chiplet_spacing,
                            mem_edge_y,
                            xgap,
                            base_y + self.chiplet_spacing * 6 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y + compute_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V1{i}",
                            self.chiplet_spacing,
                            compute_y,
                            xgap,
                            base_y + self.chiplet_spacing * 5 + mem_edge_y + compute_y + mem_inner_y + center_y + mem_inner_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V2{i}",
                            self.chiplet_spacing,
                            mem_inner_y,
                            xgap,
                            base_y + self.chiplet_spacing * 4 + mem_edge_y + compute_y + mem_inner_y + center_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V3{i}",
                            self.chiplet_spacing,
                            center_y,
                            xgap,
                            base_y + self.chiplet_spacing * 3 + mem_edge_y + compute_y + mem_inner_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V4{i}",
                            self.chiplet_spacing,
                            mem_inner_y,
                            xgap,
                            base_y + self.chiplet_spacing * 2 + mem_edge_y + compute_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V5{i}",
                            self.chiplet_spacing,
                            compute_y,
                            xgap,
                            base_y + self.chiplet_spacing * 1 + mem_edge_y,
                        )
                    )
                    blocks.append(
                        self._dummy_block(
                            f"{prefix}DUMMY_GAP_V6{i}",
                            self.chiplet_spacing,
                            mem_edge_y,
                            xgap,
                            base_y + self.chiplet_spacing * 0,
                        )
                    )
        # place interposer gap dummy block
        if self.interposer_spacing > 0.0:
            blocks.append(
                self._dummy_block(
                    "CHDUMMY_GAP_BETWEEN_INTERPOSERS",
                    interposer_x,
                    self.interposer_spacing,
                    0.0,
                    interposer_y,
                )
            )

        return blocks


    @override
    def get_power_area_info(self) -> dict:
        n_ch = 2
        dram_power = n_ch * (self.mem_chiplet_edge.power * 2 + self.mem_chiplet_inner.power * 2) * self.merge_factor
        dram_area = n_ch * (self.mem_chiplet_edge.x * self.mem_chiplet_edge.y * 2 + self.mem_chiplet_inner.x * self.mem_chiplet_inner.y * 2) * self.merge_factor
        compute_power = n_ch * self.compute_chiplet.power * 2 * self.merge_factor
        compute_area = n_ch * self.compute_chiplet.x * self.compute_chiplet.y * 2 * self.merge_factor
        center_power = n_ch * self.center_chiplet.power * self.merge_factor
        center_area = n_ch * self.center_chiplet.x * self.center_chiplet.y * self.merge_factor
        interposer_area = self._compute_interposer_size()[0] * self._compute_interposer_size()[1]
        tot_power = dram_power + compute_power + center_power
        tot_area = dram_area + compute_area + center_area
        return {
            "DRAM": {"power_W": dram_power, "area_cm2": dram_area * 1e4},
            "Compute": {"power_W": compute_power, "area_cm2": compute_area * 1e4},
            "Center": {"power_W": center_power, "area_cm2": center_area * 1e4},
            "Interposer Total": {"power_W": 0.0, "area_cm2": interposer_area * 1e4},
            "TIM": {"size_x_mm": self._compute_tim_size()[0] * 1e3, "size_y_mm": self._compute_tim_size()[1] * 1e3, "area_cm2": (self._compute_tim_size()[0] * self._compute_tim_size()[1]) * 1e4},
            "Chiplet Total": {"power_W": tot_power, "area_cm2": tot_area * 1e4, "power density W/cm2": tot_power / (tot_area * 1e4), "size_x_mm": self._compute_interposer_size()[0] * 1e3, "size_y_mm": self._compute_interposer_size()[1] * 1e3},
        }
