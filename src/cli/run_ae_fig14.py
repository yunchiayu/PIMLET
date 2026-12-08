"""Reproduce Figure 14 from the speculative decoding and bandwidth sweep."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.speculative_decoding.plot import plot_figure14
from ae.workflows.speculative_decoding.run import run_speculative_decoding


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ae/fig14"),
                        help="Directory for Figure 14 and inference reports")
    args = parser.parse_args(argv)
    try:
        count = run_speculative_decoding(args.output_dir)
        figures = plot_figure14(args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Completed {count} speculative-decoding and bandwidth-orchestration cases.")
    for figure in figures:
        print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
