"""Reproduce Figure 15 from paired expert-aware token reordering simulations."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.expert_aware_token_reordering.plot import plot_figure15
from ae.workflows.expert_aware_token_reordering.run import RESULTS, run_expert_aware_token_reordering


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=RESULTS,
                        help="Directory for Figure 15 and grouped/ungrouped inference reports")
    args = parser.parse_args(argv)
    try:
        count, rows = run_expert_aware_token_reordering(args.output_dir)
        figures = plot_figure15(rows, args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Completed {count} grouped/ungrouped pairs.")
    for figure in figures:
        print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
