"""Distribution network model (IEEE 33-bus Baran & Wu test feeder).

The feeder is stored as two small CSV files so the core package has no heavy
power-system dependency. Every line is treated as switchable: the five
normally-open lines are the classic tie switches (33-37 in 1-indexed papers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd


@dataclass
class Network:
    name: str
    n_bus: int
    slack: int
    base_kv: float
    base_mva: float
    p_kw: np.ndarray          # active load per bus
    q_kvar: np.ndarray        # reactive load per bus
    xy: np.ndarray            # plotting coordinates, shape (n_bus, 2)
    lines: pd.DataFrame       # line, from_bus, to_bus, r_ohm, x_ohm, normally_closed
    priority: np.ndarray = field(default=None)  # load weight (1 = normal, >1 = critical)

    def __post_init__(self):
        if self.priority is None:
            self.priority = np.ones(self.n_bus)
        # cached arrays (hot path in the power flow)
        self._ends = self.lines[["from_bus", "to_bus"]].to_numpy(int)
        self._r_pu = self.lines.r_ohm.to_numpy(float) / self.z_base
        self._x_pu = self.lines.x_ohm.to_numpy(float) / self.z_base

    # ------------------------------------------------------------------ helpers
    @property
    def n_line(self) -> int:
        return len(self.lines)

    @property
    def z_base(self) -> float:
        return self.base_kv ** 2 / self.base_mva

    @property
    def r_pu(self) -> np.ndarray:
        return self._r_pu

    @property
    def x_pu(self) -> np.ndarray:
        return self._x_pu

    @property
    def total_load_kw(self) -> float:
        return float(self.p_kw.sum())

    def default_open(self) -> frozenset[int]:
        """Line ids that are open in the normal operating configuration."""
        return frozenset(self.lines.index[self.lines.normally_closed == 0].tolist())

    def endpoints(self, line: int) -> tuple[int, int]:
        a, b = self._ends[line]
        return int(a), int(b)

    def closed_lines(self, open_lines) -> list[int]:
        return [l for l in range(self.n_line) if l not in open_lines]


def load_ieee33() -> Network:
    pkg = resources.files("gridqaoa") / "data"
    buses = pd.read_csv(pkg / "ieee33_buses.csv")
    lines = pd.read_csv(pkg / "ieee33_lines.csv").set_index("line")
    return Network(
        name="IEEE 33-bus (Baran & Wu)",
        n_bus=len(buses),
        slack=0,
        base_kv=12.66,
        base_mva=1.0,
        p_kw=buses.p_kw.to_numpy(float),
        q_kvar=buses.q_kvar.to_numpy(float),
        xy=buses[["x", "y"]].to_numpy(float),
        lines=lines,
    )
