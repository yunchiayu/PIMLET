"""Reproduce Figure 11 from the synthetic server baseline sweep."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.baselines.plot import plot_server_e2e
from ae.workflows.baselines.run import SERVER_SYNTHETIC_MATRIX, run_baseline_matrix


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ae/fig11"),
                        help="Directory for Figure 11, the sweep tables, and request reports")
    args = parser.parse_args(argv)
    output = args.output_dir
    try:
        count = run_baseline_matrix(SERVER_SYNTHETIC_MATRIX, output)
        figures = plot_server_e2e(output / "cases.csv", output, filename_stem="fig11")
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("Install the default plotting group with uv sync --frozen")
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    print(f"Completed {count} synthetic server simulations.")
    for figure in figures:
        print(f"Saved {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
