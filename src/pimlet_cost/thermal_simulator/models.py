"""Thermal chiplet and floorplan records; dimensions are in meters."""

from dataclasses import dataclass


@dataclass
class Chiplet:
    x: float
    y: float
    power: float
    name: str = ""

    def __str__(self) -> str:
        return (
            f"{self.name:<20}"      # left-aligned, width 20
            f"{self.power:>10.2f}"  # right-aligned, width 10, 2 decimals
            f"{self.x * 1e3:>10.4f}"
            f"{self.y * 1e3:>10.4f}"
        )
    @staticmethod
    def header() -> str:
        return (
            f"{'Name':<20}"
            f"{'Power(W)':>10}"
            f"{'SizeX(mm)':>10}"
            f"{'SizeY(mm)':>10}"
        )

@dataclass
class FloorplanBlock:
    name: str
    x: float
    y: float
    left: float
    bottom: float
    power: float = 0.0
    apply_special_thermal: bool = False
    heat_capacity: float = -1.0 # J/(m^3K)
    resistivity: float = -1.0 # (m-K)/W
