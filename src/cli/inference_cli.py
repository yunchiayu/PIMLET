"""Parse CLI options and write an inference report."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import yaml

from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report
from inference.system_config import load_inference_system
from workload.model import load_model_config
from inference.workload_config import load_workload_config


def run_inference_cli(
    argv: list[str] | None, *,
    description: str, workload_config_path: Path, system_config_path: Path, output_dir: Path,
) -> int:
    """Parse a single FP16 request batch and write inference_report.json."""
    parser = ArgumentParser(description=description, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--workload-config-path", type=Path,
        help=f"Workload YAML file with model, sequence lengths, and decode policy (default: {workload_config_path})",
    )
    parser.add_argument("--model-config-path", type=Path, help="Override the workload's model JSON file")
    parser.add_argument(
        "--system-config-path", type=Path, default=system_config_path,
        help="System YAML file with prefill and decode hardware choices",
    )
    parser.add_argument("--batch-size", type=int, help="Override requests per batch")
    parser.add_argument("--input-seq-len", type=int, help="Override prompt tokens per request")
    parser.add_argument("--max-gen-len", type=int, help="Override output tokens per request, including the first")
    parser.add_argument(
        "--output-dir", type=Path, default=output_dir,
        help="Directory for inference_report.json",
    )
    args = parser.parse_args(argv)

    try:
        workload_path = args.workload_config_path
        if workload_path is None:
            workload_path = workload_config_path
            if not workload_path.is_file():
                # Explicit model/system paths can be used from outside the checkout.
                workload_path = Path(__file__).resolve().parents[2] / workload_path
        config = load_workload_config(
            workload_path, model_config_path=args.model_config_path, batch_size=args.batch_size,
            input_seq_len=args.input_seq_len, max_gen_len=args.max_gen_len,
        )
        model = load_model_config(config.model_config_path)
        system = load_inference_system(args.system_config_path)
        estimate = evaluate_system_inference(model, config.workload, system, speculative=config.speculative)
        report_path = args.output_dir / "inference_report.json"
        report = build_inference_report(
            model, config.workload, estimate, model_config_path=config.model_config_path,
            system_config_path=args.system_config_path, include_softmax=system.include_softmax,
        )
        report["metadata"]["workload_config_path"] = str(workload_path)
        if config.speculative is not None:
            report["decode"]["acceptance_source"] = config.acceptance_source
            report["decode"]["acceptance_table_path"] = str(config.acceptance_table_path)
        write_inference_report(report_path, report)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    print(f"Saved inference report to {report_path}")
    return 0

