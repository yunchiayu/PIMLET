"""Reproduce Figure 13 from the capacity-bounded server throughput sweep."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.qos.fig13 import run_figure13


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ae/fig13"),
                        help="Directory for Figure 13, batch limits, and request reports")
    args = parser.parse_args(argv)
    try:
        count, figures = run_figure13(args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Completed {count} capacity-bounded request simulations.")
    for figure in figures:
        print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
