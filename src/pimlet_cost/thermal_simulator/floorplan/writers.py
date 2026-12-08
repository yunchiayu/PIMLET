"""Write HotSpot floorplan and power trace formats without changing row order."""

from pathlib import Path

from ..models import FloorplanBlock


def write_flp(path: str | Path, blocks: list[FloorplanBlock]) -> None:
    with open(path, "w") as f:
        for block in blocks:
            if block.apply_special_thermal:
                f.write(
                    f"{block.name}\t{block.x}\t{block.y}\t{block.left}\t{block.bottom}\t{block.heat_capacity}\t{block.resistivity}\n"
                )
            else:
                f.write(
                    f"{block.name}\t{block.x}\t{block.y}\t{block.left}\t{block.bottom}\n"
                )


def write_ptrace(path: str | Path, blocks: list[FloorplanBlock], steps: int) -> None:
    with open(path, "w") as f:
        f.write("\t".join(block.name for block in blocks))
        f.write("\n")
        power_row = "\t".join(str(block.power) for block in blocks)
        for _ in range(steps):
            f.write(f"{power_row}\n")
