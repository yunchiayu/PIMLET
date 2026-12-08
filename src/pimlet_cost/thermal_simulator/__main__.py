"""Generate PIMLET HotSpot floorplans and a power trace."""

import argparse

from . import Chiplet, GenMpooiParA, GenMpooiParB


def main() -> None:
    """Write the selected partition floorplans and power trace to the current directory."""
    parser = argparse.ArgumentParser(description="Generate .flp and .ptrace files for the floorplan and power trace of the chiplet-based design.")
    parser.add_argument("--partition", type=str, default='B')
    parser.add_argument("--merge_factor", type=int, default=4, help="The merge factor for the chiplets, i.e., how many chiplets to merge together in the floorplan.")

    parser.add_argument("--center_chiplet_power", type=float, default=2.0, help="unit in Watts.")
    parser.add_argument("--center_chiplet_x", type=float, default=0.0, help="unit in meter")
    parser.add_argument("--center_chiplet_y", type=float, default=0.0, help="unit in meter")
    parser.add_argument("--mem_edge_chiplet_power", type=float, default=1.126 / 2, help="unit in Watts.")
    parser.add_argument("--mem_edge_chiplet_x", type=float, default=0.0, help="unit in meter")
    parser.add_argument("--mem_edge_chiplet_y", type=float, default=0.0, help="unit in meter")

    # partition A only arguments
    parser.add_argument("--compute_chiplet_power", type=float, default=0, help="unit in Watts.")
    parser.add_argument("--compute_chiplet_x", type=float, default=0.0, help="unit in meter")
    parser.add_argument("--compute_chiplet_y", type=float, default=0.0, help="unit in meter")

    parser.add_argument("--mem_inner_chiplet_power", type=float, default=1.126 / 2, help="unit in Watts.")
    parser.add_argument("--mem_inner_chiplet_x", type=float, default=0.0, help="unit in meter")
    parser.add_argument("--mem_inner_chiplet_y", type=float, default=0.0, help="unit in meter")
    args = parser.parse_args()

    center = Chiplet(args.center_chiplet_x, args.center_chiplet_y, args.center_chiplet_power)
    edge = Chiplet(args.mem_edge_chiplet_x, args.mem_edge_chiplet_y, args.mem_edge_chiplet_power)
    if args.partition == "B":
        gen = GenMpooiParB(merge_factor=args.merge_factor, center_chiplet=center, mem_chiplet=edge)
    elif args.partition == "A":
        inner = Chiplet(args.mem_inner_chiplet_x, args.mem_inner_chiplet_y, args.mem_inner_chiplet_power)
        compute = Chiplet(args.compute_chiplet_x, args.compute_chiplet_y, args.compute_chiplet_power)
        gen = GenMpooiParA(
            merge_factor=args.merge_factor,
            center_chiplet=center,
            mem_chiplet_inner=inner,
            mem_chiplet_edge=edge,
            compute_chiplet=compute,
        )
    else:
        raise ValueError("Unsupported partition type. Please choose either 'A' or 'B'.")

    gen.gen_flp()
    gen.gen_ptrace()


if __name__ == "__main__":
    main()
