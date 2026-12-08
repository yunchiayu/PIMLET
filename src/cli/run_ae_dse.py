"""Run and plot a standalone PIMLET design-space sweep."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.dse.config import DSE_CONFIG, load_dse_axis, load_dse_study
from ae.workflows.dse.partition_plot import plot_partition_axis
from ae.workflows.dse.plot import plot_grouped_axis
from ae.workflows.dse.run import run_dse_axis


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    axes = tuple(path.stem for path in sorted((DSE_CONFIG / "axes").glob("*.yaml")))
    parser.add_argument("--axis", required=True, choices=axes, help="DSE parameter to sweep")
    parser.add_argument("--output-dir", type=Path,
                        help="Output directory (defaults to results/dse/<axis>, with -smoke for a smoke run)")
    parser.add_argument("--smoke", action="store_true", help="Run Qwen3-32B batch 4 LISO at each design")
    args = parser.parse_args(argv)

    default_dir = Path("results/dse") / args.axis
    if args.smoke:
        default_dir = default_dir.with_name(f"{args.axis}-smoke")
    output_dir = args.output_dir or default_dir
    try:
        study = load_dse_study(DSE_CONFIG / "server.yaml")
        axis = load_dse_axis(DSE_CONFIG / "axes" / f"{args.axis}.yaml")
        count = run_dse_axis(study, axis, output_dir, smoke=args.smoke)
        if axis.id == "partition":
            figures = plot_partition_axis(output_dir / "summary.csv", output_dir / "figures", axis=axis)
        else:
            figures = plot_grouped_axis(output_dir / "summary_by_batch.csv", output_dir / "figures", axis=axis)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Saved {count} inference reports and comparison tables to {output_dir}")
    for path in figures:
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
