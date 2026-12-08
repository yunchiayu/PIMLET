import yaml
from pathlib import Path
from typing import Any, Dict

__all__ = ['LogicChipScaler']

class LogicChipScaler:
    def __init__(self, file_path: str = None):
        self.file_path = file_path
        self.data = self._load_chip_units()

    def _load_chip_units(self):
        data = {}
        if self.file_path is None:
            current_file = Path(__file__).resolve()
            current_dir = current_file.parent.parent
            self.file_path = current_dir / 'data' / 'logic_chip_units.yml'
        with open(self.file_path, 'r') as f:
            data = yaml.safe_load(f)

        return data

    def _extract_data(self, type: str, node: int, frequency_MHz: float) -> Dict[str, Any]:
        if type not in self.data:
            raise ValueError(
                f"Unknown unit type '{type}'. Available types: {list(self.data.keys())}"
            )

        unit_data = self.data[type]

        node_list = unit_data["node_nm"]
        freq_list = unit_data["freq_mhz"]
        area_list = unit_data["area_um2"]
        energy_list = unit_data["energy_pj"]

        for n, f, a, e in zip(node_list, freq_list, area_list, energy_list):
            if node is not None and frequency_MHz is not None:
                if n == node and f == frequency_MHz:
                    return {
                        "area_um2": a,
                        "energy_pj": e
                    }
            elif node is not None:
                if n == node:
                    return {
                        "area_um2": a,
                        "energy_pj": e
                    }

        raise ValueError(
            f"No matching data for type='{type}', node={node}nm, "
            f"frequency={frequency_MHz}MHz. "
            f"Available pairs: {list(zip(node_list, freq_list))}"
        )

    def get_gemm_unit_area_mm2(self, num_mac: int, node: int, frequency_MHz: float) -> float:
        if num_mac <= 0:
            return 0.0
        entry = self._extract_data("mac_fp16", node, frequency_MHz)
        return num_mac * entry["area_um2"] / 1e6

    def get_gemm_unit_pwr_W(self, num_mac: int, node: int, frequency_MHz: float) -> float:
        if num_mac <= 0:
            return 0.0
        entry = self._extract_data("mac_fp16", node, frequency_MHz)
        return num_mac * (entry["energy_pj"] / 1e12) * (frequency_MHz * 1e6)  # convert pj to J and MHz to Hz

    def get_buffer_area_mm2(self, buffer_size_KB: int, node: int, frequency_MHz: float, area_efficiency: float = None) -> float:
        if buffer_size_KB <= 0:
            return 0.0
        entry = self._extract_data("sram_cell", node, None) # we assume SRAM cell area only depends on the process node, not the frequency

        # 1 KB = 1024 Bytes = 8192 bits
        num_bits = buffer_size_KB * 1024 * 8
        cell_area_um2 = entry["area_um2"]

        if area_efficiency is None:
            area_efficiency = self.data["sram_cell"].get("area_efficiency", 0.65)

        total_area_um2 = num_bits * cell_area_um2 / area_efficiency
        return total_area_um2 / 1e6

    def get_vec_unit_area_mm2(self, num_tap: int, node: int, frequency_MHz: float) -> float:
        if num_tap <= 0:
            return 0.0
        entry = self._extract_data("simd_fp16", node, frequency_MHz)
        return num_tap * entry["area_um2"] / 1e6

    def get_vec_unit_pwr_W(self, num_tap: int, node: int, frequency_MHz: float) -> float:
        if num_tap <= 0:
            return 0.0
        entry = self._extract_data("simd_fp16", node, frequency_MHz)
        return num_tap * (entry["energy_pj"] / 1e12) * (frequency_MHz * 1e6)  # convert pj to J and MHz to Hz


if __name__ == "__main__":
    pass