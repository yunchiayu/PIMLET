"""Reproduce Figure 10 from all six PIMLET design-space sweeps."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.dse.fig10 import run_figure10


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ae/fig10"),
                        help="Directory for Figure 10, sweep tables, and request reports")
    args = parser.parse_args(argv)
    try:
        count, figures = run_figure10(args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    print(f"Completed {count} request simulations across six DSE axes.")
    for figure in figures:
        print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
