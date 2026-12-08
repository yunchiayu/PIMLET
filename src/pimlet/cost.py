"""Estimate the manufacturing cost of a PIMLET deployment."""

from dataclasses import dataclass
from math import isfinite

from .pimlet_config import PimletConfig


@dataclass(frozen=True)
class PimletCostEstimate:
    """Modeled cost in USD at each physical scope."""

    package_usd: float
    channel_usd: float
    device_usd: float
    system_usd: float


def _package_inputs(config: PimletConfig) -> dict[str, int | float | str]:
    process_nodes = {"7nm": 7, "10nm": 10, "14nm": 14}
    process_node = process_nodes.get(config.logic_process)
    if process_node is None:
        raise ValueError("PIMLET cost requires a 7nm, 10nm, or 14nm logic process")

    topology = config.topology
    if topology.input_global_buffer_rows != topology.output_global_buffer_rows:
        raise ValueError("PIMLET cost requires equal input and output global-buffer row counts")
    element_width = 16
    num_pus = topology.banks_per_pimlet // topology.banks_per_pu
    gemm_columns = topology.internal_io_width // element_width
    macs = num_pus * topology.num_gemm_rows * gemm_columns
    global_bits = (
        topology.input_global_buffer_rows + topology.output_global_buffer_rows
    ) * topology.row_buffer_size
    local_output_bits = (
        num_pus * topology.banks_per_pu * topology.input_global_buffer_rows
        * topology.num_gemm_rows * element_width
    )
    # Each bank provisions two slots in the local weight buffer.
    weight_bits = 2 * topology.weight_local_buffer_rows * topology.banks_per_pimlet * topology.row_buffer_size
    inputs = {
        "num_pimlet_per_mpooi": topology.pimlets_per_channel,
        "dram_bank_gdl_num": topology.internal_io_width,
        "center_chiplet_process_node": process_node,
        "center_chiplet_frequency_MHz": 1000 / config.timing.logic_cycle,
        "center_chiplet_num_mac_gemm": macs,
        "center_chiplet_tab_vec": topology.simd_width,
        "center_chiplet_sram_size_KB": (global_bits + local_output_bits + weight_bits) / (8 * 1024),
        "logic_die_utilization": 0.7,
        "center_chiplet_sram_area_efficiency": 0.65,
    }
    if topology.banks_per_pu == 1:
        # Partition A keeps SIMD and global buffers on the center chiplet.
        inputs.update(
            center_chiplet_num_mac_gemm=0,
            center_chiplet_sram_size_KB=global_bits / (8 * 1024),
            compute_chiplet_process_node=process_node,
            compute_chiplet_frequency_MHz=1000 / config.timing.logic_cycle,
            compute_chiplet_num_mac_gemm=macs,
            compute_chiplet_tab_vec=0,
            compute_chiplet_sram_size_KB=(local_output_bits + weight_bits) / (8 * 1024),
            compute_chiplet_sram_area_efficiency=0.65,
        )
    return inputs


def estimate_pimlet_cost(config: PimletConfig, *, num_devices: int) -> PimletCostEstimate:
    """Price the PIMLET hardware in a deployment, excluding the host accelerator."""
    if type(num_devices) is not int or num_devices <= 0:
        raise ValueError("num_devices must be a positive integer")
    inputs = _package_inputs(config)

    try:
        from pimlet_cost import PimletACostEval, PimletBCostEval, PimletCostConfig
    except ModuleNotFoundError as error:
        if error.name not in {"distro", "numpy", "matplotlib", "yaml"}:
            raise
        raise ValueError("Install the cost dependencies with uv sync --frozen --extra cost") from error

    evaluator = PimletACostEval() if config.topology.banks_per_pu == 1 else PimletBCostEval()
    evaluator.set_config(PimletCostConfig(**inputs))
    package = evaluator.eval_cost_1package()
    if not isfinite(package) or package <= 0:
        raise ValueError("Expected a positive finite package cost")
    # One MP-GDDR package serves two channels.
    channel = package / 2
    device = channel * config.topology.num_channels
    return PimletCostEstimate(package, channel, device, device * num_devices)
