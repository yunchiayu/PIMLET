"""Run the synthetic server baseline matrix and write request and comparison reports."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.baselines.run import SERVER_BASELINE_RESULTS, SERVER_SYNTHETIC_MATRIX, run_baseline_matrix


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=SERVER_BASELINE_RESULTS,
                        help="Directory for case reports and comparison CSVs")
    args = parser.parse_args(argv)
    try:
        count = run_baseline_matrix(SERVER_SYNTHETIC_MATRIX, args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Saved {count} server baseline reports and comparison tables to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
