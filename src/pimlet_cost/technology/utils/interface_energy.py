from pathlib import Path

import yaml

__all__ = ["calc_level_shifter_energy_per_bit_pJ", "calc_interposer_energy_per_bit_pJ"]

_INTERFACE_DATA = yaml.safe_load(
    (Path(__file__).parent.parent / "data" / "chiplet_interface.yml").read_text(encoding="utf-8")
)

_ENERGY_DATA = _INTERFACE_DATA["energy"]
# Keep the existing mutable runtime mapping and its calibrated-energy lookup.
RESULTS = {
    "interposer_cap_fF_per_mm": _ENERGY_DATA["capacitance"]["interposer_wire_fF_per_mm"],
    "esd_cap_fF": _ENERGY_DATA["capacitance"]["esd_fF"],
    "microbump_cap_fF": _ENERGY_DATA["capacitance"]["microbump_fF"],
    "level_shifter_to1p25V_energy_fJ_45nm": _ENERGY_DATA["level_shifter"]["energy_fJ_per_bit_by_input_voltage_V"],
}

def calc_level_shifter_energy_per_bit_pJ(VDDL):
    energy_level_shifter_fJ = RESULTS["level_shifter_to1p25V_energy_fJ_45nm"][VDDL]

    return energy_level_shifter_fJ * 1e-3  # convert fJ to pJ


def calc_interposer_energy_per_bit_pJ(wire_length_mm, VDDL, bi_dir, override_wire_length_mm=None):
    # only overhead, not including the default pim bank access energy
    assert wire_length_mm >= 0 and wire_length_mm <= 2, f"wire_length_mm should be between 0 and 2 for reasonable estimation, but got {wire_length_mm}"

    if override_wire_length_mm is not None:
        wire_length_mm = override_wire_length_mm
    if bi_dir:
        esp_cap_fF = RESULTS["esd_cap_fF"] * 2
    else:
        esp_cap_fF = RESULTS["esd_cap_fF"]

    cap_fF = RESULTS["interposer_cap_fF_per_mm"] * wire_length_mm + esp_cap_fF + RESULTS["microbump_cap_fF"] * 2
    energy_interposer_fJ = 0.5 * cap_fF * (VDDL ** 2)  # fJ

    return energy_interposer_fJ * 1e-3  # convert fJ to pJ




if __name__ == "__main__":
    pass
