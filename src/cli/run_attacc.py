"""Run a sequential H100 and AttAcc inference simulation and write its JSON report."""

from pathlib import Path

from cli.inference_cli import run_inference_cli


def main(argv: list[str] | None = None) -> int:
    return run_inference_cli(
        argv,
        description=__doc__,
        workload_config_path=Path("config/example/workloads/sequential_decoding.yaml"),
        system_config_path=Path("config/example/systems/server/attacc.yaml"),
        output_dir=Path("results/example/server/attacc"),
    )


if __name__ == "__main__":
    raise SystemExit(main())
