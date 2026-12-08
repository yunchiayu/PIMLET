"""Run the target-verification sweep for the synthetic server workloads."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.speculative_decoding.run import RESULTS, run_speculative_decoding


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=RESULTS, help="Directory for the SD-only study reports")
    args = parser.parse_args(argv)
    try:
        count = run_speculative_decoding(args.output_dir, sequential_only=True)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Saved {count} speculative-decoding study cases to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
