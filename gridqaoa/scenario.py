"""Fault scenarios and restoration solutions."""
from __future__ import annotations

from dataclasses import dataclass, field

from .network import Network
from .powerflow import PFResult, run_pf


@dataclass
class Scenario:
    net: Network
    faulted: frozenset[int]          # line ids taken out by the fault (forced open)
    v_min: float = 0.90              # lower voltage limit, pu
    switch_cost_kw: float = 5.0      # cost of one switching operation, in kW of losses
    name: str = ""

    def __post_init__(self):
        self.faulted = frozenset(self.faulted)
        if not self.name:
            self.name = "fault " + "+".join(str(l + 1) for l in sorted(self.faulted)) if self.faulted else "normal"

    def post_fault_open(self) -> frozenset[int]:
        """Normal configuration with the faulted lines tripped (before restoration)."""
        return self.net.default_open() | self.faulted

    def post_fault(self) -> PFResult:
        return run_pf(self.net, self.post_fault_open())

    def switchable(self) -> list[int]:
        return [l for l in range(self.net.n_line) if l not in self.faulted]


@dataclass
class Solution:
    scenario: Scenario
    open_lines: frozenset[int]
    solver: str
    runtime_s: float
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.open_lines = frozenset(self.open_lines) | self.scenario.faulted
        self.pf = run_pf(self.scenario.net, self.open_lines)

    @property
    def feasible(self) -> bool:
        return self.pf.feasible(self.scenario.v_min)

    def switch_actions(self) -> tuple[list[int], list[int]]:
        """(lines to close, lines to open) relative to the post-fault state."""
        before = self.scenario.post_fault_open()
        en = self.pf.energized
        net = self.scenario.net

        def relevant(l):  # ignore lines whose both ends stay dark (nothing to operate)
            a, b = net.endpoints(l)
            return en[a] or en[b]

        to_close = sorted(l for l in before - self.open_lines if relevant(l))
        to_open = sorted(l for l in self.open_lines - before if relevant(l))
        return to_close, to_open

    def summary(self) -> dict:
        c, o = self.switch_actions()
        return {
            "solver": self.solver,
            "feasible": self.feasible,
            "served_kw": round(self.pf.served_kw, 1),
            "unserved_kw": round(self.pf.unserved_kw, 1),
            "loss_kw": round(self.pf.loss_kw, 2) if self.pf.radial else None,
            "v_min_pu": round(self.pf.v_min, 4),
            "switch_ops": len(c) + len(o),
            "close": [l + 1 for l in c],       # 1-indexed like the literature
            "open": [l + 1 for l in o],
            "open_set": sorted(l + 1 for l in self.open_lines),
            "runtime_s": round(self.runtime_s, 3),
        }
