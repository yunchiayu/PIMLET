"""Write a PIMLET hardware manufacturing cost report."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from dataclasses import asdict
from pathlib import Path

import yaml

from inference.report import write_inference_report
from inference.system_config import load_inference_system
from pimlet.cost import estimate_pimlet_cost
from pimlet.pimlet_config import PimletConfig


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--system-config-path", type=Path, default=Path("config/example/systems/server/pimlet-server.yaml"),
                        help="System YAML with a single PIMLET hardware entry")
    parser.add_argument("--output-dir", type=Path, default=Path("results/example/pimlet_cost"),
                        help="Directory for pimlet_cost.json")
    args = parser.parse_args(argv)
    try:
        system = load_inference_system(args.system_config_path)
        devices = tuple((name, device) for name, device in system.hardware.items()
                        if isinstance(device.config, PimletConfig))
        if len(devices) != 1:
            raise ValueError("The system must define exactly one PIMLET hardware entry")
        (name, device), = devices
        cost = estimate_pimlet_cost(device.config, num_devices=device.num_devices)
        path = args.output_dir / "pimlet_cost.json"
        write_inference_report(path, {
            "system_config_path": str(args.system_config_path),
            "hardware": name,
            "num_devices": device.num_devices,
            **asdict(cost),
        })
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    print(f"Saved PIMLET cost report to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
