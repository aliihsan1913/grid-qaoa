"""Fast AC power flow for radial distribution feeders.

Implements the BIBC/BCBV direct method (Teng, 2003): for a radial network the
branch currents are a linear map of the bus injection currents, so each
fixed-point iteration is two small matrix-vector products. One evaluation of
the 33-bus feeder takes well under a millisecond, which is what makes the
exhaustive search and the sampling-based solvers practical.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .network import Network


@dataclass
class PFResult:
    radial: bool                    # closed lines form a forest (no loops)
    energized: np.ndarray           # bool per bus: connected to the substation
    vm_pu: np.ndarray               # voltage magnitude (0 for de-energized buses)
    loss_kw: float
    served_kw: float
    unserved_kw: float
    converged: bool
    branch_current_pu: dict          # line id -> |I|

    @property
    def v_min(self) -> float:
        v = self.vm_pu[self.energized]
        return float(v.min()) if v.size else 0.0

    def feasible(self, v_min: float = 0.9) -> bool:
        return self.radial and self.converged and self.v_min >= v_min - 1e-9


def _tree(net: Network, closed: list[int]):
    """BFS tree from the slack over closed lines. Returns (order, parent, parent_line, radial)."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(net.n_bus)]
    for l in closed:
        a, b = net.endpoints(l)
        adj[a].append((b, l))
        adj[b].append((a, l))
    parent = np.full(net.n_bus, -1)
    pline = np.full(net.n_bus, -1)
    seen = np.zeros(net.n_bus, bool)
    seen[net.slack] = True
    order = [net.slack]
    q = deque([net.slack])
    radial = True
    while q:
        u = q.popleft()
        for v, l in adj[u]:
            if l == pline[u]:
                continue
            if seen[v]:
                radial = False          # second path to v -> loop
                continue
            seen[v] = True
            parent[v], pline[v] = u, l
            order.append(v)
            q.append(v)
    # loops among de-energized islands also break radiality
    n_closed_energized = sum(1 for l in closed if seen[net.endpoints(l)[0]])
    if n_closed_energized != len(order) - 1:
        radial = False
    return order, parent, pline, seen, radial


def run_pf(net: Network, open_lines, tol: float = 1e-9, max_iter: int = 100) -> PFResult:
    open_lines = set(open_lines)
    closed = net.closed_lines(open_lines)
    order, parent, pline, energized, radial = _tree(net, closed)

    vm = np.zeros(net.n_bus)
    served = float(net.p_kw[energized].sum())
    unserved = net.total_load_kw - served
    if not radial:
        return PFResult(False, energized, vm, np.inf, served, unserved, False, {})

    nodes = order[1:]                       # energized non-slack buses
    idx = {b: i for i, b in enumerate(nodes)}
    n = len(nodes)
    if n == 0:
        vm[net.slack] = 1.0
        return PFResult(True, energized, vm, 0.0, served, unserved, True, {})

    # BIBC: branch k (feeding node k) carries the injection of every node below it.
    # In BFS order a node's column = its parent's column + itself.
    bibc = np.zeros((n, n))
    for b in nodes:
        j = idx[b]
        p = parent[b]
        if p != net.slack:
            bibc[:, j] = bibc[:, idx[p]]
        bibc[j, j] = 1.0
    pl = pline[nodes]
    z = net.r_pu[pl] + 1j * net.x_pu[pl]
    dlf = bibc.T @ (z[:, None] * bibc)

    s = (net.p_kw[nodes] + 1j * net.q_kvar[nodes]) / 1000.0 / net.base_mva
    v = np.ones(n, complex)
    converged = False
    for _ in range(max_iter):
        i_inj = np.conj(s / v)
        v_new = 1.0 - dlf @ i_inj
        if np.max(np.abs(v_new - v)) < tol:
            v = v_new
            converged = True
            break
        v = v_new

    i_br = bibc @ np.conj(s / v)
    loss_pu = float(np.sum(np.abs(i_br) ** 2 * z.real))
    vm[net.slack] = 1.0
    vm[nodes] = np.abs(v)
    currents = {int(pline[b]): float(abs(i_br[idx[b]])) for b in nodes}
    return PFResult(True, energized, vm, loss_pu * 1000.0 * net.base_mva, served, unserved,
                    converged, currents)
