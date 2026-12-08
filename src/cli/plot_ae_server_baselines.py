"""Plot the synthetic server end-to-end baseline comparison."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

from ae.workflows.baselines.plot import plot_server_e2e
from ae.workflows.baselines.run import SERVER_BASELINE_RESULTS


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=SERVER_BASELINE_RESULTS,
                        help="Directory containing cases.csv")
    parser.add_argument("--output-dir", type=Path,
                        help="Figure directory (defaults to figures/ under the results directory)")
    args = parser.parse_args(argv)
    try:
        outputs = plot_server_e2e(args.results_dir / "cases.csv", args.output_dir or args.results_dir / "figures")
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.error("Install the plotting dependency with uv sync --frozen")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for output in outputs:
        print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
