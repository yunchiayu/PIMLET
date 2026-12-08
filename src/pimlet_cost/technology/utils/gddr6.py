from pathlib import Path

import yaml

__all__ = ["GDDR6PackagePin", "AimDieGeometry"]

_GDDR6_DATA = yaml.safe_load(
    (Path(__file__).parent.parent / "data" / "gddr6.yml").read_text(encoding="utf-8")
)

GDDR6PackagePin = _GDDR6_DATA["GDDR6PackagePin"]

AimInfo = _GDDR6_DATA["AimInfo"]
