"""Wafer process assumptions and per-area cost estimates."""

import math


# https://www.tomshardware.com/news/tsmcs-wafer-prices-revealed-300mm-wafer-at-5nm-is-nearly-dollar17000
# https://github.com/nanocad-lab/CATCH/blob/main/layer_definitions.xml
# https://github.com/Yinxiao-Feng/chiplet-actuary/blob/dac2022/parameter.ini
# https://github.com/ASU-VDA-Lab/ECO-CHIP/blob/main/tech_params/defect_density.json


class WaferBase:
    def __init__(self):
        self.wafer_diameter = 300
        self.edge_exclusion = 0.1
        self.wafer_process_yield = 1.0
        self.dicing_distance = 0.13
        self.reticle_x = 33
        self.reticle_y = 26
        self.stiching_yield = 1.0

        self.wafer_cost = 0.0
        self.cost_per_mm2 = 0.0
        self.defect_density = 0.0  # defects per mm^2
        self.critical_area_ratio = 0.0
        self.clustering_factor = 0.0
        self.nre_cost = 0.0

    def _calc_cost_per_mm2(self, cost_per_wafer: float) -> float:
        radius = self.wafer_diameter / 2
        # Per-area cost uses the full wafer area without edge exclusion.
        effective_radius = radius
        effective_area = math.pi * effective_radius * effective_radius
        return cost_per_wafer / effective_area


class WaferLogic7nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 9346
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.002
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 29.8e7


class WaferLogic10nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 5992
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.0011
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 17.4e7


class WaferLogic14nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 3984
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.0009
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 10.6e7


class WaferLogic20nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 3677
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.0008  # 22nm reference
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 7e7


class WaferLogic28nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 2891
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.0007
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 5.1e7


class WaferLogic40nm(WaferBase):
    def __init__(self):
        super().__init__()
        self.wafer_cost = 2274
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        # Assume 40nm lies between 28nm (0.0007) and 65nm (0.0005).
        self.defect_density = 0.0006
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 3.8e7


class WaferDram1y(WaferBase):
    # Assume the same cost per mm^2 as 28nm logic, with lower defect density.
    def __init__(self):
        super().__init__()
        self.wafer_cost = 2891
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        self.defect_density = 0.0007 / 1.5
        self.critical_area_ratio = 1.0
        self.clustering_factor = 10
        self.nre_cost = 5.1e7


class WaferInterposerSilicon(WaferBase):
    def __init__(self):
        super().__init__()
        # From "Silicon vs. Organic Interposer: PPA and Reliability Tradeoffs
        # in Heterogeneous 2.5D Chiplet Integration".
        self.wafer_cost = 700
        self.cost_per_mm2 = self._calc_cost_per_mm2(self.wafer_cost)
        # Assume 0.25 * 65nm logic defect density, from:
        # https://github.com/ASU-VDA-Lab/ECO-CHIP/blob/main/tech_params/defect_density.json
        self.defect_density = 0.0005 / 4
        self.critical_area_ratio = 0.7
        self.clustering_factor = 10.0
        self.nre_cost = 0.0


if __name__ == "__main__":
    pass
