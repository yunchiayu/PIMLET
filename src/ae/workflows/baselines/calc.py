"""Pair baseline requests with their reference and write comparison tables."""

import csv
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from io import StringIO
from math import isfinite
from pathlib import Path
from statistics import geometric_mean

from inference.report import write_text_atomic


CaseKey = tuple[str, int, str, str]  # Model, batch size, workload, system.


@dataclass(frozen=True)
class CaseMetrics:
    input_seq_len: int
    max_gen_len: int
    num_decode_steps: int
    representative_context: int
    prefill_latency_ns: float
    prefill_energy_mj: float
    decode_latency_ns: float
    decode_energy_mj: float
    total_latency_ns: float
    total_energy_mj: float
    report_path: str


CASE_COLUMNS = ("model", "batch_size", "workload", "system")
RATIO_COLUMNS = ("decode_speedup", "e2e_speedup", "decode_energy_gain", "e2e_energy_gain")
RATIO_COSTS = ("decode_latency_ns", "total_latency_ns", "decode_energy_mj", "total_energy_mj")


def _ratio(baseline: float, reference: float, *, metric: str, key: CaseKey) -> float:
    if not all(isfinite(value) and value > 0 for value in (baseline, reference)):
        raise ValueError(f"Invalid {metric} cost for {key}")
    ratio = baseline / reference
    if not isfinite(ratio) or ratio <= 0:
        raise ValueError(f"Invalid {metric} ratio for {key}")
    return ratio


def compare_baselines(
    runs: Mapping[CaseKey, CaseMetrics], *, reference: str, systems: tuple[str, ...],
) -> tuple[list[dict], list[dict]]:
    """Return paired ratios and per-baseline geometric means."""
    workloads = dict.fromkeys(key[:3] for key in runs)
    expected = {(*workload, system) for workload in workloads for system in systems}
    if not workloads or reference not in systems or runs.keys() != expected:
        raise ValueError("Baseline comparisons require a complete set of matched systems for each workload")

    rows = []
    summaries = []
    for baseline in systems:
        if baseline == reference:
            continue
        baseline_rows = []
        for workload in workloads:
            key = (*workload, baseline)
            cost, ref = runs[key], runs[(*workload, reference)]
            if (cost.input_seq_len, cost.max_gen_len, cost.num_decode_steps, cost.representative_context) != (
                ref.input_seq_len, ref.max_gen_len, ref.num_decode_steps, ref.representative_context,
            ):
                raise ValueError(f"Baseline and reference workloads differ for {key}")
            ratios = {
                name: _ratio(getattr(cost, field), getattr(ref, field), metric=field, key=key)
                for name, field in zip(RATIO_COLUMNS, RATIO_COSTS, strict=True)
            }
            baseline_rows.append({**dict(zip(CASE_COLUMNS, key, strict=True)), "reference": reference, **ratios})
        rows.extend(baseline_rows)
        summaries.append({
            "system": baseline, "reference": reference, "pair_count": len(baseline_rows),
            **{name: geometric_mean(row[name] for row in baseline_rows) for name in RATIO_COLUMNS},
        })
    return rows, summaries


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, stream.getvalue())


def write_comparison_tables(
    output_dir: Path, runs: Mapping[CaseKey, CaseMetrics], *, reference: str, systems: tuple[str, ...],
) -> None:
    """Validate all pairs before publishing the case, ratio, and summary tables."""
    ratios, summaries = compare_baselines(runs, reference=reference, systems=systems)
    case_rows = [{**dict(zip(CASE_COLUMNS, key, strict=True)), **asdict(cost)} for key, cost in runs.items()]
    _write_csv(output_dir / "cases.csv", (*CASE_COLUMNS, *(field.name for field in fields(CaseMetrics))), case_rows)
    _write_csv(output_dir / "ratios.csv", (*CASE_COLUMNS, "reference", *RATIO_COLUMNS), ratios)
    _write_csv(output_dir / "summary.csv", ("system", "reference", "pair_count", *RATIO_COLUMNS), summaries)
