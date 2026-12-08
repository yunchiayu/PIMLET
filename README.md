# Artifact of PIMLET (HPCA 2027)

PIMLET is a chiplet-based processing-in-memory architecture for large language model inference. This artifact provides the PIMLET simulator and scripts to reproduce the evaluation figures in the paper.

For paper figure reproduction, see the [artifact guide](ARTIFACT.md).

## Project environment

Run these commands from the root of the source checkout with uv installed. The command-line tools use the configuration files under `config/`.

```bash
uv sync --frozen
uv run --frozen python --version
```

The project uses Python 3.11 for development and supports Python 3.11 or newer. `uv.lock` pins the runtime environment. To initialize a fresh lockfile, run `uv sync` first.

## Run PIMLET inference from the command line

Run the default Qwen3-32B example from the repository root.

```bash
uv run --frozen pimlet-run
```

The equivalent script command shows the main options and their default values.

```bash
uv run --frozen python src/cli/run_pimlet.py \
  --system-config-path config/example/systems/server/pimlet-server.yaml \
  --workload-config-path config/example/workloads/sequential_decoding.yaml \
  --output-dir results/example/pimlet
```

The example uses the two-device PIMLET server profile with H100 GDDR for prefill and selects between xPU and PIMLET for decode. The first output token is attributed to prefill, so 512 output tokens give 511 analytic decode steps at context 2303. The command writes `results/example/pimlet/inference_report.json` with per-phase latency, energy, decode placements, and request totals. Latency is in ns and energy is in mJ. A successful rerun replaces the report. Run `uv run --frozen pimlet-run --help` for all options.

### Choose the workload and decode mode

Use `--system-config-path` for hardware, placement, and prefill/decode scheduling. Use `--workload-config-path` for the model JSON, batch size, prompt length, generation length, and decode mode. The [example systems](config/example/systems/) and [example workloads](config/example/workloads/) are editable. The paper workflows read their own configurations under `config/ae/`.

The [sequential workload](config/example/workloads/sequential_decoding.yaml) uses `decode.mode: sequential`. The [speculative workload](config/example/workloads/speculative_decoding.yaml) uses `decode.mode: speculative` and specifies a verification length, an EAGLE-3 acceptance table, and a source within that table. Model and acceptance table paths are relative to the workload YAML. The following command runs target verification with length 3 and the HE acceptance source.

```bash
uv run --frozen pimlet-run \
  --system-config-path config/example/systems/server/pimlet-server.yaml \
  --workload-config-path config/example/workloads/speculative_decoding.yaml \
  --output-dir results/example/pimlet/speculative
```

Explicit `--model-config-path`, `--batch-size`, `--input-seq-len`, and `--max-gen-len` options override the corresponding workload values. The JSON records the selected workload and decode mode. Speculative runs also record the acceptance table and source, the mean accepted length, and the number of target verification rounds.

### Enable prefill/decode bandwidth orchestration

In your system YAML, set `scheduling.prefill-decode-scheduling: overlapped`. Keep the existing channel and device parallelism fields. The system must use one GDDR xPU profile for prefill and pair it with a PIMLET decode profile with the same device count.

```yaml
scheduling:
  prefill-decode-scheduling: overlapped
  channel-parallelism:
    pipeline_parallelism: 1
  device-parallelism:
    tensor_parallelism: 1
```

The system's scheduling policy is independent of the workload's decode mode. Run a request with the [Figure 14 system YAML](config/ae/prefill_decoding_bandwidth_orchestration/systems/pimlet_overlapped.yaml), which already enables this policy.

```bash
uv run --frozen pimlet-run \
  --system-config-path config/ae/prefill_decoding_bandwidth_orchestration/systems/pimlet_overlapped.yaml \
  --batch-size 16 --input-seq-len 2048 --max-gen-len 512 \
  --output-dir results/example/pimlet/overlapped
```

In `inference_report.json`, `prefill_decode_scheduling.sequential` and `prefill_decode_scheduling.overlapped` each report the steady-state batch interval (ns), throughput (batches/s), and modeled energy per batch (mJ). Throughput is the number of device pipeline stages divided by the batch interval in seconds. Divide the overlapped throughput by the sequential throughput to get the BW-OC gain at the same workload. Both policies use the same phase energies. `total.total_latency` continues to describe an isolated request. Set the policy to `sequential` to run with the sequential schedule alone.

## Estimate PIMLET hardware cost

```bash
uv sync --frozen --extra cost
uv run --frozen --extra cost pimlet-cost
```

The command writes `results/example/pimlet_cost/pimlet_cost.json` for the default server profile. It reports modeled manufacturing cost in USD per package, channel, device, and PIMLET deployment. Use `--system-config-path config/example/systems/edge/pimlet-edge.yaml` for the edge profile and `--output-dir` to choose the report destination. The reported cost covers the PIMLET hardware. Thermal reference data is available as a [lookup table](config/thermal/thermal_results_numPIMLET4.json).

## Run and plot edge and server baselines

Run the sweep first, then plot its end-to-end comparison. Run these commands from the repository root.

**Edge**

```bash
uv run --frozen edge-baselines-run
uv run --frozen edge-baselines-plot
```

**Server**

```bash
uv run --frozen server-baselines-run
uv run --frozen server-baselines-plot
```

| Sweep | JSON and CSV reports | PNG and PDF figures |
|---|---|---|
| Edge | `results/baselines/edge/` | `results/baselines/edge/figures/` |
| Server | `results/baselines/server/` | `results/baselines/server/figures/` |

For a single example request, run `uv run --frozen aim-run` or `uv run --frozen h2llm-run`. Those commands write their reports under `results/example/edge/`.

## Run and plot PIMLET design-space sweeps

Run each command from the repository root to evaluate an individual parameter on the synthetic server workload.

```bash
uv run --frozen --extra cost pimlet-dse --axis pimlets-per-channel
uv run --frozen --extra cost pimlet-dse --axis macs-per-gemm
uv run --frozen --extra cost pimlet-dse --axis gdl
uv run --frozen --extra cost pimlet-dse --axis global-buffer
uv run --frozen --extra cost pimlet-dse --axis local-weight-buffer
uv run --frozen --extra cost pimlet-dse --axis partition
```

Each command writes per-request JSON reports, three CSV tables, and a standalone PNG and PDF under `results/dse/<axis>/`. Each workload is normalized to the corresponding reference design. Capacity shortfalls are recorded in the tables, and all design points contribute to the summary and figure.

| Axis | Design values | Reference |
|---|---|---:|
| PIMLETs per channel | 1, 2, 4, 6, 8 | 4 |
| MACs per GEMM unit | 128, 256, 512, 1024, 2048 | 512 |
| Bank GDL width (bits) | 128, 256, 512, 1024 | 512 |
| Combined global buffers (KiB/PIMLET) | 32, 128, 512, 2048, 4096 | 512 |
| Local weight buffer (KiB/GEMM) | 8, 32, 128, 512 | 128 |
| Partition | A/B × four GDL widths × five PU row counts | B, 512-bit GDL, 16 PU rows |

The Partition sweep writes `results/dse/partition/figures/partition.pdf` and `partition.png`. The scatter uses all-batch normalized throughput and cost efficiency. Color identifies the partition, and marker fill indicates thermal status from the recorded lookup.

For a check on Qwen3-32B with batch size 4, prompt length 2048, and generation length 512, add `--smoke`. It writes one request per design to `results/dse/<axis>-smoke/`. The [artifact instructions](ARTIFACT.md#figure-10-pimlet-design-space-exploration) provide the command for the combined Figure 10.
