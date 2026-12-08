"""Normalize DSE metrics against identical requests and summarize each design."""

import csv
from dataclasses import asdict, dataclass
from io import StringIO
from math import isfinite
from pathlib import Path
from statistics import geometric_mean

from inference.report import write_text_atomic

from .config import DseAxis


RequestKey = tuple[str, int, str]
METRICS = (
    "throughput_requests_per_s",
    "energy_efficiency_requests_per_mj",
    "cost_efficiency_requests_per_s_usd",
)
NORMALIZED_METRICS = tuple(f"normalized_{name}" for name in METRICS)


@dataclass(frozen=True)
class DseDesignMetrics:
    design_id: str
    design_value: int | str
    num_devices: int
    num_channels: int
    num_pimlets_per_channel: int
    num_banks_per_pu: int
    gdl_bits: int
    macs_per_gemm: int
    global_buffer_bits: int
    local_weight_buffer_bits_per_gemm: int
    logic_process: str | None
    available_capacity_bits: int | None
    package_usd: float
    channel_usd: float
    device_usd: float
    system_usd: float
    thermal_status: str
    max_logic_temp_C: float | None
    max_mem_temp_C: float | None


@dataclass(frozen=True)
class DseCase:
    model: str
    batch_size: int
    workload: str
    input_seq_len: int
    max_gen_len: int
    representative_context: int | None
    num_decode_steps: int
    prefill_latency_ns: float
    decode_latency_ns: float
    total_latency_ns: float
    prefill_energy_mj: float
    decode_energy_mj: float
    total_energy_mj: float
    required_capacity_bits: int
    fits_pimlet_pool: bool | None
    report_path: str
    design: DseDesignMetrics


def _request_metrics(case: DseCase) -> dict[str, float]:
    throughput = 1e9 / case.total_latency_ns
    return dict(zip(METRICS, (
        throughput, 1 / case.total_energy_mj, throughput / case.design.system_usd,
    ), strict=True))


def _write_csv(path: Path, rows: list[dict]) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(path, stream.getvalue())


def write_dse_tables(
    output_dir: Path, cases: list[DseCase], *, requests: tuple[RequestKey, ...], axis: DseAxis,
) -> None:
    """Validate the complete request × design grid and write case and summary tables."""
    by_key = {}
    for case in cases:
        key = (case.model, case.batch_size, case.workload, case.design.design_id)
        if key in by_key:
            raise ValueError(f"Duplicate DSE case {key}")
        if any(not isfinite(value) or value <= 0 for value in (
            case.total_latency_ns, case.total_energy_mj, case.design.system_usd,
        )):
            raise ValueError(f"DSE case {key} requires positive finite latency, energy, and cost")
        metrics = _request_metrics(case)
        if any(not isfinite(value) or value <= 0 for value in metrics.values()):
            raise ValueError(f"DSE case {key} has invalid request metrics")
        by_key[key] = (case, metrics)
    expected = {(*request, design.id) for request in requests for design in axis.designs}
    if not expected or by_key.keys() != expected:
        missing = sorted(expected - by_key.keys())
        unexpected = sorted(by_key.keys() - expected)
        raise ValueError(f"DSE request grid mismatch. Missing {missing}, unexpected {unexpected}")

    rows = []
    summary = []
    summary_by_batch = []
    batches = tuple(dict.fromkeys(batch for _, batch, _ in requests))
    for design in axis.designs:
        design_rows = []
        for request in requests:
            case, metrics = by_key[(*request, design.id)]
            _, reference = by_key[(*request, axis.reference)]
            normalized = {f"normalized_{name}": metrics[name] / reference[name] for name in METRICS}
            if any(not isfinite(value) or value <= 0 for value in normalized.values()):
                raise ValueError(f"Invalid normalized DSE metrics for {request}, {design.id}")
            row = asdict(case)
            row.update(row.pop("design"))
            row.update(metrics)
            row.update(normalized)
            design_rows.append(row)
        rows.extend(design_rows)
        design_metadata = asdict(by_key[(*requests[0], design.id)][0].design)
        summary.append(_summarize(design_rows, design_metadata))
        for batch in batches:
            batch_rows = [row for row in design_rows if row["batch_size"] == batch]
            summary_by_batch.append(_summarize(batch_rows, {"batch_size": batch, **design_metadata}))

    _write_csv(output_dir / "cases.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    _write_csv(output_dir / "summary_by_batch.csv", summary_by_batch)


def _summarize(rows: list[dict], metadata: dict) -> dict:
    return {
        **metadata,
        "paired_case_count": len(rows),
        "capacity_shortfall_count": sum(row["fits_pimlet_pool"] is False for row in rows),
        **{name: geometric_mean(row[name] for row in rows) for name in NORMALIZED_METRICS},
    }
