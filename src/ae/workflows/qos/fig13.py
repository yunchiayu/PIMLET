"""Run the fixed-batch throughput sweep used in Figure 13."""

import csv
from io import StringIO
import json
from math import isfinite
from pathlib import Path

from inference.inference_profiler import evaluate_system_inference
from inference.report import build_inference_report, write_inference_report, write_text_atomic
from inference.system_config import load_inference_system
from workload.model import load_model_config
from workload.workload import DecodeWorkload

from .capacity import QOS_CAPACITY_CONFIG, load_qos_scenarios, run_capacity_audit
from .plot import FIG13_MODELS, FIG13_SYSTEMS, plot_figure13


WORKLOAD_ID = "LILO"


def capacity_batch_sizes(maximum: int) -> tuple[int, ...]:
    """Return powers of two up to the capacity and include its exact endpoint."""
    if type(maximum) is not int or maximum < 1:
        raise ValueError("Figure 13 requires a positive capacity batch limit")
    batches = tuple(1 << exponent for exponent in range(maximum.bit_length()))
    return batches if batches[-1] == maximum else (*batches, maximum)


def run_figure13(output_dir: Path) -> tuple[int, tuple[Path, Path]]:
    """Regenerate batch limits, profile the paper's cases, and plot their throughput."""
    capacity_dir = output_dir / "capacity"
    run_capacity_audit(QOS_CAPACITY_CONFIG, capacity_dir)
    capacity = json.loads((capacity_dir / "capacity_report.json").read_text(encoding="utf-8"))
    limits = {(row["model"], row["system"]): row for row in capacity["cases"]
              if row["scenario"] == "server" and row["workload"] == WORKLOAD_ID}

    matrix, _ = load_qos_scenarios(QOS_CAPACITY_CONFIG)["server"]
    prompt, generation = matrix.workloads[WORKLOAD_ID]
    systems = {name: load_inference_system(matrix.systems[name]) for name in FIG13_SYSTEMS}
    rows = []
    for model_id in FIG13_MODELS:
        model_path = matrix.models[model_id]
        model = load_model_config(model_path)
        model_rows = []
        for name, system in systems.items():
            limit = limits.get((model_id, name))
            if limit is None or (limit["input_seq_len"], limit["max_gen_len"]) != (prompt, generation):
                raise ValueError(f"Missing matching Figure 13 capacity bound for {model_id}/{name}")
            max_batch = limit["maximum_batch_size"]
            curve = []
            for batch in capacity_batch_sizes(max_batch):
                workload = DecodeWorkload(batch, prompt, generation)
                destination = Path("cases") / model_id / name / f"batch-{batch}" / "inference_report.json"
                try:
                    estimate = evaluate_system_inference(model, workload, system)
                except ValueError as error:
                    raise ValueError(f"Figure 13 case {model_id}/{name}/batch-{batch}: {error}") from error
                latency = estimate.latency_total
                if not isfinite(latency) or latency <= 0:
                    raise ValueError(f"Invalid Figure 13 latency for {model_id}/{name}/batch-{batch}")
                report = build_inference_report(
                    model, workload, estimate, model_config_path=model_path,
                    system_config_path=matrix.systems[name], include_softmax=system.include_softmax,
                )
                report["qos"] = {
                    "capacity_max_batch_size": max_batch,
                    "capacity_endpoint": batch == max_batch,
                    "limiting_domain": limit["limiting_domain"],
                    "weight_fit_assumed": limit["weight_fit_assumed"],
                }
                write_inference_report(output_dir / destination, report)
                curve.append({
                    "model": model_id, "system": name, "workload": WORKLOAD_ID, "batch_size": batch,
                    "input_seq_len": prompt, "max_gen_len": generation,
                    "capacity_max_batch_size": max_batch, "capacity_endpoint": batch == max_batch,
                    "weight_fit_assumed": limit["weight_fit_assumed"],
                    "prefill_latency_ns": estimate.prefill.latency_ns, "decode_latency_ns": estimate.decode.latency_total,
                    "total_latency_ns": latency,
                    "user_requests_per_s": 1e9 / latency, "system_requests_per_s": batch * 1e9 / latency,
                    "report_path": destination.as_posix(),
                })
            peak = max(curve, key=lambda row: row["system_requests_per_s"])
            for row in curve:
                row["sampled_system_throughput_peak"] = row is peak
            model_rows.extend(curve)

        reference = next(row for row in model_rows if row["system"] == matrix.reference and row["batch_size"] == 1)
        for row in model_rows:
            row["normalized_user_throughput"] = row["user_requests_per_s"] / reference["user_requests_per_s"]
            row["normalized_system_throughput"] = row["system_requests_per_s"] / reference["system_requests_per_s"]
        rows.extend(model_rows)

    summary_path = output_dir / "cases.csv"
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(summary_path, stream.getvalue())
    return len(rows), plot_figure13(summary_path, output_dir)
