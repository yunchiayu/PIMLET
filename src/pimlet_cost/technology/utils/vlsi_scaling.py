from bisect import bisect_left
from math import log, exp
from pathlib import Path

import yaml

__all__ = ["VlsiScaler"]

_SCALING_DATA = yaml.safe_load(
    (Path(__file__).parent.parent / "data" / "vlsi_scaling.yml").read_text(encoding="utf-8")
)

class VlsiScaler:
    AREA_SCALING_TABLE = _SCALING_DATA["AREA_SCALING_TABLE"]

    _VALID_NODES_GATE = sorted(AREA_SCALING_TABLE.keys())

    METAL_PITCH_TABLE = _SCALING_DATA["METAL_PITCH_TABLE"]
    _VALID_NODES_METAL = sorted(METAL_PITCH_TABLE.keys())

    DELAY_COES_HP = _SCALING_DATA["DELAY_COES_HP"]

    ENERGY_COES_HP = _SCALING_DATA["ENERGY_COES_HP"]

    @staticmethod
    def _calc_coefficients(coes: list, voltage: float) -> float:
        degree = len(coes) - 1
        return sum(coes[i] * (voltage ** (degree - i)) for i in range(len(coes)))

    @staticmethod
    def _find_bounds(nodes, x):
        if x < nodes[0] or x > nodes[-1]:
            raise ValueError(
                f"Node {x}nm is outside supported range [{nodes[0]}, {nodes[-1]}] nm."
            )

        idx = bisect_left(nodes, x)

        if idx < len(nodes) and nodes[idx] == x:
            return x, x
        if idx == 0:
            return nodes[0], nodes[0]
        if idx == len(nodes):
            return nodes[-1], nodes[-1]

        return nodes[idx - 1], nodes[idx]

    @staticmethod
    def _lerp(x, x0, x1, y0, y1):
        if x0 == x1:
            return y0
        return y0 + (x - x0) * (y1 - y0) / (x1 - x0)

    @classmethod
    def area_scaling(cls, source_node: int, target_node: int, source_area: float, mode: str = 'gate_area') -> float:
        src = source_node
        tgt = target_node

        if mode == 'gate_area':
            src_lo, src_hi = cls._find_bounds(cls._VALID_NODES_GATE, src)
            tgt_lo, tgt_hi = cls._find_bounds(cls._VALID_NODES_GATE, tgt)

            # Exact hit
            if src_lo == src_hi and tgt_lo == tgt_hi:
                scale = cls.AREA_SCALING_TABLE[src][tgt]
                return source_area * scale

            # log(source node), log(target node)
            x = log(src)
            x0 = log(src_lo)
            x1 = log(src_hi)

            y = log(tgt)
            y0 = log(tgt_lo)
            y1 = log(tgt_hi)

            # log(scale) at the 4 corners, using TABLE[source][target]
            z00 = log(cls.AREA_SCALING_TABLE[src_lo][tgt_lo])
            z10 = log(cls.AREA_SCALING_TABLE[src_hi][tgt_lo])
            z01 = log(cls.AREA_SCALING_TABLE[src_lo][tgt_hi])
            z11 = log(cls.AREA_SCALING_TABLE[src_hi][tgt_hi])

            if src_lo == src_hi and tgt_lo != tgt_hi:
                z = cls._lerp(y, y0, y1, z00, z01)
                return source_area * exp(z)

            if tgt_lo == tgt_hi and src_lo != src_hi:
                z = cls._lerp(x, x0, x1, z00, z10)
                return source_area * exp(z)

            tx = (x - x0) / (x1 - x0)
            ty = (y - y0) / (y1 - y0)

            z = (
                (1 - tx) * (1 - ty) * z00 +
                tx * (1 - ty) * z10 +
                (1 - tx) * ty * z01 +
                tx * ty * z11
            )

            return source_area * exp(z)

        elif mode == 'metal_pitch':
            src_lo, src_hi = cls._find_bounds(cls._VALID_NODES_METAL, src)
            tgt_lo, tgt_hi = cls._find_bounds(cls._VALID_NODES_METAL, tgt)

            pitch_src_lo = cls.METAL_PITCH_TABLE[src_lo]
            pitch_src_hi = cls.METAL_PITCH_TABLE[src_hi]
            pitch_tgt_lo = cls.METAL_PITCH_TABLE[tgt_lo]
            pitch_tgt_hi = cls.METAL_PITCH_TABLE[tgt_hi]

            pitch_src = cls._lerp(src, src_lo, src_hi, pitch_src_lo, pitch_src_hi)
            pitch_tgt = cls._lerp(tgt, tgt_lo, tgt_hi, pitch_tgt_lo, pitch_tgt_hi)

            return source_area * (pitch_tgt / pitch_src)

        else:
            raise ValueError(f"Unsupported mode: {mode}")

    @classmethod
    def delay_scaling(cls, source_node: int, target_node: int, source_voltage: float, target_voltage: float, source_delay: float) -> float:
        if source_node not in cls.DELAY_COES_HP or target_node not in cls.DELAY_COES_HP:
            raise ValueError("Delay scaling only supports 14nm, 10nm, and 7nm nodes.")

        coes_src = cls.DELAY_COES_HP[source_node]
        coes_tgt = cls.DELAY_COES_HP[target_node]

        delay_src = cls._calc_coefficients(coes_src, source_voltage)
        delay_tgt = cls._calc_coefficients(coes_tgt, target_voltage)

        return source_delay * (delay_tgt / delay_src)

    @classmethod
    def energy_scaling(cls, source_node: int, target_node: int, source_voltage: float, target_voltage: float, source_energy: float) -> float:
        if source_node not in cls.ENERGY_COES_HP or target_node not in cls.ENERGY_COES_HP:
            raise ValueError("Energy scaling only supports 14nm, 10nm, and 7nm nodes.")

        coes_src = cls.ENERGY_COES_HP[source_node]
        coes_tgt = cls.ENERGY_COES_HP[target_node]

        delay_src = cls._calc_coefficients(coes_src, source_voltage)
        delay_tgt = cls._calc_coefficients(coes_tgt, target_voltage)

        return source_energy * (delay_tgt / delay_src)


if __name__ == "__main__":
    source_node = 7
    target_node = 10
    source_voltage = 0.7
    target_voltage = 0.75
    print('Area scaling factor:', VlsiScaler.area_scaling(source_node, target_node, source_area=1.0, mode='gate_area'))
    print('Delay scaling factor:', VlsiScaler.delay_scaling(source_node, target_node, source_voltage=source_voltage, target_voltage=target_voltage, source_delay=1.0))
    print('Energy scaling factor:', VlsiScaler.energy_scaling(source_node, target_node, source_voltage=source_voltage, target_voltage=target_voltage, source_energy=1.0))
