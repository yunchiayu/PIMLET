"""Calculate fixed-batch capacity limits from resident weights and persistent KV."""

import csv
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import yaml

from ae.workflows.baselines.run import BaselineMatrix, load_baseline_matrix
from gddr_pim.config import GddrPimConfig
from hbm_pim.config import HbmPimConfig
from hbm_pim.duplex import DuplexConfig
from inference.report import write_inference_report, write_text_atomic
from inference.system_config import SystemDevice, load_inference_system
from pimlet.pimlet_config import PimletConfig
from workload.capacity import Capacity, TransformerBlockCapacity, estimate_memory_capacity
from workload.model import load_model_config
from workload.workload import DecodeWorkload
from xpu.xpu import XpuSpec


QOS_CAPACITY_CONFIG = Path("config/ae/qos/capacity.yaml")
QOS_CAPACITY_OUTPUT = Path("results/ae/qos/capacity")


@dataclass(frozen=True)
class CapacityBudget:
    """Per-stage capacity for the modeled KV and weight domains."""

    num_stages: int
    kv_domain: str
    kv_capacity: Capacity
    weight_domain: str
    weight_capacity: Capacity
    assume_weight_fit: bool


def _device_capacity(device: SystemDevice, name: str) -> Capacity:
    config = device.config
    capacity = None
    if isinstance(config, (PimletConfig, GddrPimConfig, HbmPimConfig)):
        capacity = config.topology.device_capacity
    elif isinstance(config, (XpuSpec, DuplexConfig)) and config.memory_capacity_gib is not None:
        capacity = Capacity(config.memory_capacity_gib * (8 << 30))
    if capacity is None or capacity.bits == 0:
        raise ValueError(f"QoS memory domain {name!r} requires device capacity")
    return capacity


def _load_budget(path: Path, domains: object) -> CapacityBudget:
    if (not isinstance(domains, dict) or domains.keys() not in (
        {"kv_domain"}, {"kv_domain", "assumed_weight_domain"},
    ) or any(not isinstance(domain, str) or not domain.strip() for domain in domains.values())):
        raise ValueError(f"{path.name} requires kv_domain and allows assumed_weight_domain")
    kv_domain = domains["kv_domain"]
    weight_domain = domains.get("assumed_weight_domain", kv_domain)
    if "assumed_weight_domain" in domains and weight_domain == kv_domain:
        raise ValueError(f"{path.name} requires separate domains when assuming weight fit")
    hardware = load_inference_system(path).hardware
    if kv_domain not in hardware or weight_domain not in hardware:
        raise ValueError(f"{path.name} must define both QoS memory domains")
    kv_device, weight_device = hardware[kv_domain], hardware[weight_domain]
    if kv_device.num_devices != weight_device.num_devices:
        raise ValueError(f"{path.name} requires equal stage counts for both QoS memory domains")
    return CapacityBudget(
        kv_device.num_devices, kv_domain, _device_capacity(kv_device, kv_domain),
        weight_domain, _device_capacity(weight_device, weight_domain), weight_domain != kv_domain,
    )


def _capacity_row(storage: TransformerBlockCapacity, budget: CapacityBudget) -> dict:
    # Ideal balanced pipeline stages split weights and per-request KV independently.
    stages = budget.num_stages
    weights = storage.weights.bits
    kv = storage.kv_cache.bits
    stage_weights = (weights + stages - 1) // stages
    stage_kv = (kv + stages - 1) // stages
    if stage_kv == 0:
        raise ValueError("QoS capacity requires positive persistent KV per request")
    budgeted_weights = 0 if budget.assume_weight_fit else stage_weights
    available_kv_bits = budget.kv_capacity.bits - budgeted_weights
    maximum_batch_size = max(0, available_kv_bits // stage_kv)
    if budget.assume_weight_fit:
        status = "capacity_bounded_fc_fit_assumed"
    elif available_kv_bits < 0:
        status = "weights_do_not_fit"
    else:
        status = "capacity_bounded"
    return {
        "device_pp": stages,
        "limiting_domain": budget.kv_domain,
        "limiting_domain_capacity_bits": budget.kv_capacity.bits,
        "limiting_domain_capacity_gib": budget.kv_capacity.gib,
        "weight_domain": budget.weight_domain,
        "weight_domain_capacity_bits": budget.weight_capacity.bits,
        "weight_domain_capacity_gib": budget.weight_capacity.gib,
        "model_weight_bits": weights,
        "kv_bits_per_request": kv,
        "per_stage_weight_bits": stage_weights,
        "per_stage_kv_bits_per_request": stage_kv,
        "weight_bits_subtracted_from_limiting_domain": budgeted_weights,
        "maximum_batch_size": maximum_batch_size,
        "status": status,
        "weight_fit_assumed": budget.assume_weight_fit,
    }


def load_qos_scenarios(config_path: Path) -> dict[str, tuple[BaselineMatrix, dict]]:
    """Load each scenario's local workload and capacity-domain assignments."""
    scenarios = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("QoS capacity config requires a mapping of scenarios")
    result = {}
    for scenario, settings in scenarios.items():
        if not isinstance(settings, dict) or settings.keys() != {"workload", "systems"}:
            raise ValueError(f"QoS scenario {scenario!r} requires workload and systems")
        workload_path = settings["workload"]
        if not isinstance(workload_path, str) or not workload_path.strip() or Path(workload_path).is_absolute():
            raise ValueError(f"QoS scenario {scenario!r} requires a relative workload path")
        matrix = load_baseline_matrix(config_path.parent / workload_path)
        systems = settings["systems"]
        if not isinstance(systems, dict) or systems.keys() != matrix.systems.keys():
            raise ValueError(f"QoS scenario {scenario!r} must define domains for every matrix system")
        result[scenario] = (matrix, systems)
    return result


def run_capacity_audit(config_path: Path, output_dir: Path) -> int:
    """Write the exact batch limit for every model, system, and synthetic workload."""
    rows = []
    for scenario, (matrix, systems) in load_qos_scenarios(config_path).items():
        budgets = {name: _load_budget(matrix.systems[name], domains) for name, domains in systems.items()}
        for model_id, model_path in matrix.models.items():
            model = load_model_config(model_path)
            for workload_id, (prompt, generation) in matrix.workloads.items():
                capacity = estimate_memory_capacity(model, DecodeWorkload(1, prompt, generation))
                for name, budget in budgets.items():
                    rows.append({
                        "scenario": scenario, "system": name, "model": model_id, "workload": workload_id,
                        "input_seq_len": prompt, "max_gen_len": generation,
                        "max_seq_length": capacity.max_seq_length, "element_bits": capacity.element_bits,
                        **_capacity_row(capacity.all_layers, budget),
                    })

    write_inference_report(output_dir / "capacity_report.json", {
        "schema_version": "pimlet.qos_capacity.v1",
        "scope": "modeled_linear_weights_and_persistent_kv",
        "stage_policy": "balanced_device_pipeline_stages",
        "cases": rows,
    })
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write_text_atomic(output_dir / "capacity_report.csv", stream.getvalue())
    return len(rows)
