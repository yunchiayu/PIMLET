"""Audit maximum batches for the synthetic edge and server QoS workloads."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from ae.workflows.qos.capacity import QOS_CAPACITY_CONFIG, QOS_CAPACITY_OUTPUT, run_capacity_audit


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=QOS_CAPACITY_OUTPUT,
                        help="Directory for the capacity JSON and CSV reports")
    args = parser.parse_args(argv)
    try:
        count = run_capacity_audit(QOS_CAPACITY_CONFIG, args.output_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(f"Saved {count} capacity audit cases to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
