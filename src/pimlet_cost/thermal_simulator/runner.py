"""Generate PIMLET thermal inputs and run the HotSpot output lifecycle."""

from pathlib import Path
import subprocess

from .parse_output import max_logic_mem_temp_from_file
from .plot_heatmap import plot_hotspot_grid_heatmap


def run_hotspot(generator) -> dict:
    """Run one configured generator and retain its solver diagnostics."""
    default_cfg_dir = Path(generator.cfg_file_dir).expanduser().resolve()
    input_dir = Path(generator.input_file_dir).expanduser().resolve()
    output_dir = Path(generator.output_file_dir).expanduser().resolve()

    config_path = default_cfg_dir / "hotspot.config"
    materials_path = default_cfg_dir / "hotspot.material"
    lcf_path = default_cfg_dir / "mpgddr.lcf"
    steady_path = output_dir / "mpgddr.steady"
    grid_steady_path = output_dir / "mpgddr.grid.steady"
    heatmap_path = output_dir / "heatmap.png"
    result_path = output_dir / "result.txt"

    for required_path in (config_path, materials_path, lcf_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required HotSpot input file not found: {required_path}")

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Remove files from previous simulations so each run starts from a clean state.
    for stale_path in (steady_path, grid_steady_path):
        if stale_path.exists():
            stale_path.unlink()

    # Generate into explicit paths while retaining the solver's input-directory
    # working directory for relative filenames in the layer configuration.
    generator.gen_flp(input_dir)
    generator.gen_ptrace(input_dir)

    hotspot_cmd = [
        generator.hotspot_exe_path,
        "-c",
        str(config_path),
        "-p",
        "mpgddr.ptrace",
        "-grid_layer_file",
        str(lcf_path),
        "-materials_file",
        str(materials_path),
        "-model_type",
        "grid",
        "-detailed_3D",
        "on",
        "-grid_steady_file",
        str(grid_steady_path),
        "-steady_file",
        str(steady_path),
    ]

    proc = subprocess.run(hotspot_cmd, cwd=input_dir, capture_output=True, text=True)
    generator.last_hotspot_stdout = proc.stdout
    generator.last_hotspot_stderr = proc.stderr
    generator.last_hotspot_cmd = hotspot_cmd

    if proc.returncode != 0:
        raise RuntimeError(
            "HotSpot execution failed.\n"
            f"Command: {' '.join(hotspot_cmd)}\n"
            f"Working directory: {input_dir}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )

    if not steady_path.exists():
        raise FileNotFoundError(f"HotSpot completed without producing steady-state output: {steady_path}")

    parsed_results = max_logic_mem_temp_from_file(steady_path)

    logic_temp = parsed_results.get("max_logic_C")
    mem_temp = parsed_results.get("max_mem_C")
    if logic_temp is None or mem_temp is None:
        raise ValueError(f"Failed to parse logic/memory temperatures from {steady_path}")

    within_limits = logic_temp <= generator.logic_temp_C_max and mem_temp <= generator.mem_temp_C_max

    plot_hotspot_grid_heatmap(
        file_path=str(grid_steady_path),
        grid_size=(128, 256),
        floorplan_size=(0.024, 0.006),
        layer=2, # plot chip layer
        unit="C",
        cmap="inferno",
        save_path=heatmap_path,
        show=False,
        file_path_non_grid=str(steady_path),
    )
    # write to result.txt
    with open(result_path, "w") as f:
        f.write(f"Max logic temp: {logic_temp:.2f} C\t at node: {parsed_results.get('max_logic_node')}\n")
        f.write(f"Max mem temp: {mem_temp:.2f} C\t at node: {parsed_results.get('max_mem_node')}\n")
        f.write(f"Within limits: {within_limits}\n")

    return {
        "result": within_limits,
        "max_logic_temp_C": logic_temp,
        "max_mem_temp_C": mem_temp,
        "power_area_info": generator.get_power_area_info(),
    }
