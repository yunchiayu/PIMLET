"""Assembly assumptions and machine rates used by the manufacturing model."""

__all__ = ["AssemblyBase", "SiliconSimultaneousBonding"]

# refer to: https://github.com/nanocad-lab/CATCH.git

class AssemblyBase:
    def __init__(self):
        self.materials_cost_per_mm2 = None
        self.picknplace_machine_cost = None
        self.picknplace_machine_lifetime = None
        self.picknplace_machine_uptime = None
        self.picknplace_technician_yearly_cost = None
        self.picknplace_time = None
        self.picknplace_group = None

        self.bonding_machine_cost = None
        self.bonding_machine_lifetime = None
        self.bonding_machine_uptime = None
        self.bonding_technician_yearly_cost = None
        self.bonding_time = None
        self.bonding_group = None

        self.die_separation = None
        self.edge_exclusion = None
        self.max_pad_current_density = None

        self.bonding_pitch = None
        self.alignment_yield = None
        self.bonding_yield = None

        self.dielectric_bond_defect_density = None

        self.tsv_area = None
        self.tsv_yield = None
        self.tsv_pitch = None

        self.picknplace_cost_per_second = None
        self.bonding_cost_per_second = None

        self.package_ball_cost = 0.002  # $0.002 per ball for package pin cost

    def _compute_picknplace_cost_per_second(self) -> float:
        machine_cost_per_year = (
            self.picknplace_machine_cost / self.picknplace_machine_lifetime
        )
        technician_cost_per_year = self.picknplace_technician_yearly_cost
        picknplace_cost_per_year = machine_cost_per_year + technician_cost_per_year
        picknplace_cost_per_second = (
            picknplace_cost_per_year
            / (365 * 24 * 60 * 60)
            * self.picknplace_machine_uptime
        )
        return picknplace_cost_per_second

    def _compute_bonding_cost_per_second(self) -> float:
        machine_cost_per_year = (
            self.bonding_machine_cost / self.bonding_machine_lifetime
        )
        technician_cost_per_year = self.bonding_technician_yearly_cost
        bonding_cost_per_year = machine_cost_per_year + technician_cost_per_year
        bonding_cost_per_second = (
            bonding_cost_per_year
            / (365 * 24 * 60 * 60)
            * self.bonding_machine_uptime
        )
        return bonding_cost_per_second


class SiliconSimultaneousBonding(AssemblyBase):
    def __init__(self):
        super().__init__()
        self.materials_cost_per_mm2 = 0.0
        self.picknplace_machine_cost = 1_800_000
        self.picknplace_machine_lifetime = 5  # years
        self.picknplace_machine_uptime = 0.9
        self.picknplace_technician_yearly_cost = 100_000
        self.picknplace_time = 10  # seconds per cycle
        self.picknplace_group = 1

        self.bonding_machine_cost = 1_800_000
        self.bonding_machine_lifetime = 5  # years
        self.bonding_machine_uptime = 0.9
        self.bonding_technician_yearly_cost = 100_000
        self.bonding_time = 20  # seconds per cycle
        self.bonding_group = 64

        self.die_separation = 0.100
        self.edge_exclusion = 0.100
        self.max_pad_current_density = 200.0  # A/mm^2

        self.bonding_pitch = 0.032  # mm
        self.alignment_yield = 0.999
        self.bonding_yield = 0.999999

        self.dielectric_bond_defect_density = 0.0

        self.tsv_area = 0.0001  # mm^2
        self.tsv_yield = 0.999999
        self.tsv_pitch = 0.045  # mm

        self.picknplace_cost_per_second = self._compute_picknplace_cost_per_second()
        self.bonding_cost_per_second = self._compute_bonding_cost_per_second()
