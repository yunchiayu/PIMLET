"""Manufacturing yield, wafer packing, assembly, and bump geometry formulas."""

import math

from .wafer import WaferBase
from .assembly import AssemblyBase


def compute_die_yield(wafer_cfg: WaferBase, die_area: float) -> float:
    defect_yield = (
        1
        + (wafer_cfg.defect_density * die_area * wafer_cfg.critical_area_ratio)
        / wafer_cfg.clustering_factor
    ) ** (-1 * wafer_cfg.clustering_factor)
    return defect_yield


def compute_grid_dies_per_wafer(
    x_dim,
    y_dim,
    usable_wafer_diameter,
    dicing_distance,
) -> int:
    # Count dies on a grid, varying the initial row block to maximize the count.
    x_dim_eff = x_dim + dicing_distance
    y_dim_eff = y_dim + dicing_distance
    best_dies_per_wafer = 0
    best_die_locations = []
    left_column_height = 1
    first_row_height = y_dim_eff / 2
    r = usable_wafer_diameter / 2
    first_column_dist = r - math.sqrt(r**2 - first_row_height**2)
    crossover_column_height = math.sqrt(
        r**2 - (r - first_column_dist - x_dim_eff) ** 2
    )
    while left_column_height * y_dim_eff / 2 < crossover_column_height:
        dies_per_wafer = 0
        die_locations = []
        # Place the initial row or block of rows.
        row_chord_height = (left_column_height * y_dim_eff / 2) - dicing_distance / 2
        chord_length = math.sqrt(r**2 - row_chord_height**2) * 2
        num_dies_in_row = math.floor((chord_length + dicing_distance) / x_dim_eff)
        dies_per_wafer += num_dies_in_row * left_column_height
        for j in range(num_dies_in_row):
            x = j * x_dim_eff - chord_length / 2
            for i in range(left_column_height):
                y = y_dim_eff * i - row_chord_height
                die_locations.append((x, y))
        row_chord_height += y_dim_eff

        # Add correction for the far side of the wafer.
        end_of_rows = num_dies_in_row * x_dim_eff - chord_length / 2
        for i in range(left_column_height):
            y = y_dim_eff * i - row_chord_height + y_dim_eff
            if (
                (end_of_rows + x_dim_eff) ** 2 + y**2 <= r**2
                and (end_of_rows + x_dim_eff) ** 2 + (y + y_dim_eff) ** 2 <= r**2
            ):
                dies_per_wafer += 1
                die_locations.append((end_of_rows, y))

        starting_distance_from_left = (usable_wafer_diameter - chord_length) / 2
        while row_chord_height < usable_wafer_diameter / 2:
            chord_length = math.sqrt(r**2 - row_chord_height**2) * 2

            # Align the next row to the initial grid within the wafer chord.
            location_of_first_fit_candidate = (usable_wafer_diameter - chord_length) / 2
            starting_location = (
                math.ceil(
                    (location_of_first_fit_candidate - starting_distance_from_left)
                    / x_dim_eff
                )
                * x_dim_eff
                + starting_distance_from_left
            )
            effective_cord_length = chord_length - (
                starting_location - location_of_first_fit_candidate
            )
            dies_per_wafer += 2 * math.floor(effective_cord_length / x_dim_eff)
            for j in range(math.floor(effective_cord_length / x_dim_eff)):
                x = starting_location + j * x_dim_eff - usable_wafer_diameter / 2
                y = row_chord_height - y_dim_eff
                die_locations.append((x, y))
                die_locations.append((x, -1 * y - y_dim_eff))
            row_chord_height += y_dim_eff

        if dies_per_wafer > best_dies_per_wafer:
            best_dies_per_wafer = dies_per_wafer
            best_die_locations = die_locations
        left_column_height = left_column_height + 1

    return best_dies_per_wafer


def compute_dies_per_wafer(
    x_dim,
    y_dim,
    usable_wafer_diameter,
    dicing_distance,
    simple_equation_flag=False,
):
    if simple_equation_flag:
        # A simplified analytical equation for estimating dies per wafer.
        num_squares = (
            usable_wafer_diameter
            * math.pi
            * (
                (
                    usable_wafer_diameter
                    / (4 * (y_dim + dicing_distance) * (x_dim + dicing_distance))
                )
                - (
                    1
                    / math.sqrt(
                        2 * (y_dim + dicing_distance) * (x_dim + dicing_distance)
                    )
                )
            )
        )
    else:
        # save runtime at negligible modeling errors
        if max(x_dim, y_dim) / min(x_dim, y_dim) > 10:
            num_squares = compute_grid_dies_per_wafer(
                y_dim, x_dim, usable_wafer_diameter, dicing_distance,
            )
        else:
            num_squares = compute_grid_dies_per_wafer(
                x_dim, y_dim, usable_wafer_diameter, dicing_distance,
            )

    return num_squares


def compute_die_cost(die_x, die_y, wafer_cfg: WaferBase) -> float:
    # Find effective wafer diameter that is valid for placing dies.
    usable_wafer_diameter = wafer_cfg.wafer_diameter - 2 * wafer_cfg.edge_exclusion
    dies_per_wafer = compute_dies_per_wafer(
        die_x,
        die_y,
        usable_wafer_diameter,
        wafer_cfg.dicing_distance,
        simple_equation_flag=False,
    )
    cost_per_die = wafer_cfg.wafer_cost / dies_per_wafer

    return cost_per_die


def compute_picknplace_time(cfg_assembly: AssemblyBase, n_chips):
    # Each pick-and-place cycle handles at most picknplace_group chips.
    picknplace_steps = math.ceil(n_chips / cfg_assembly.picknplace_group)
    time = cfg_assembly.picknplace_time * picknplace_steps
    return time


def compute_bonding_time(cfg_assembly: AssemblyBase, n_chips):
    # Each bonding cycle handles at most bonding_group chips.
    bonding_steps = math.ceil(n_chips / cfg_assembly.bonding_group)
    time = cfg_assembly.bonding_time * bonding_steps
    return time


# Assembly cost includes machine time for pick-and-place and bonding.
def compute_assembly_cost(cfg_assembly: AssemblyBase, n_chips: int):
    picknplace_cost_per_second = cfg_assembly.picknplace_cost_per_second
    bonding_cost_per_second = cfg_assembly.bonding_cost_per_second
    picknplace_time = compute_picknplace_time(cfg_assembly, n_chips)
    bonding_time = compute_bonding_time(cfg_assembly, n_chips)
    assembly_cost = (
        picknplace_cost_per_second * picknplace_time
        + bonding_cost_per_second * bonding_time
    )

    return assembly_cost


def compute_assembly_yield(
    cfg_assembly: AssemblyBase,
    n_chips: int,
    n_bonds: int,
    n_tsvs: int,
):
    alignment_yield = cfg_assembly.alignment_yield**n_chips
    bonding_yield = cfg_assembly.bonding_yield**n_bonds
    tsv_yield = cfg_assembly.tsv_yield**n_tsvs

    return alignment_yield * bonding_yield * tsv_yield


def compute_microbump_size(n, pitch=0.04, fix_depth=None, fix_width=None) -> float:
    # Staggered bump rows have pitch * sqrt(3) / 2 spacing.
    if fix_depth is not None and fix_width is not None:
        raise ValueError("Only one of fix_depth and fix_width can be specified.")
    if fix_depth is not None:
        num_pad_depth = math.floor(fix_depth / (pitch * math.sqrt(3) / 2))
        num_pad_width = math.ceil(n / num_pad_depth)
        width = (num_pad_width + 1) * pitch
        return width
    if fix_width is not None:
        num_pad_width = math.floor(fix_width / pitch)
        num_pad_depth = math.ceil(n / num_pad_width)
        depth = (num_pad_depth + 1) * pitch * math.sqrt(3) / 2
        return depth


if __name__ == "__main__":
    pass