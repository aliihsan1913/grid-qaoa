"""Shared helpers: restorable region, radiality repair, objective."""
from __future__ import annotations

import networkx as nx
import numpy as np

from ..powerflow import PFResult, run_pf
from ..scenario import Scenario

UNSERVED_PENALTY = 1e3    # kW of loss we would trade for 1 kW of restored load
VOLTAGE_PENALTY = 1e5     # per pu of under-voltage


def n_switch_ops(sc: Scenario, open_lines) -> int:
    """Switching operations needed from the post-fault state (lines outside the region ignored)."""
    before = sc.post_fault_open()
    diff = before.symmetric_difference(set(open_lines) | sc.faulted)
    return len(diff - outside_lines(sc))


def objective(sc: Scenario, pf: PFResult, open_lines) -> float:
    """Scalar to minimize: restored load first, then voltage limits, then losses + switching."""
    if not pf.radial or not pf.converged:
        return np.inf
    under = max(0.0, sc.v_min - pf.v_min)
    return (pf.loss_kw + sc.switch_cost_kw * n_switch_ops(sc, open_lines)
            + UNSERVED_PENALTY * pf.unserved_kw + VOLTAGE_PENALTY * under)


def evaluate(sc: Scenario, open_lines) -> tuple[float, PFResult]:
    cfg = set(open_lines) | sc.faulted
    pf = run_pf(sc.net, cfg)
    return objective(sc, pf, cfg), pf


def region(sc: Scenario):
    """Buses reachable from the substation after the fault, and the lines inside that region.

    Returns (buses, lines_in_region, bridges, loop_lines, k_open) where ``k_open`` is how many
    loop lines must be opened to make the region a spanning tree.
    """
    if getattr(sc, "_region", None) is not None:
        return sc._region
    net = sc.net
    g = nx.Graph()
    g.add_nodes_from(range(net.n_bus))
    lid = {}
    for l in sc.switchable():
        a, b = net.endpoints(l)
        g.add_edge(a, b)
        lid[frozenset((a, b))] = l
    buses = nx.node_connected_component(g, net.slack)
    sub = g.subgraph(buses)
    lines = sorted(lid[frozenset(e)] for e in sub.edges)
    bridges = sorted(lid[frozenset(e)] for e in nx.bridges(sub))
    loop_lines = [l for l in lines if l not in set(bridges)]
    k_open = len(lines) - (len(buses) - 1)
    sc._region = (buses, lines, bridges, loop_lines, k_open)
    sc._outside = set(range(net.n_line)) - set(lines)
    return sc._region


def outside_lines(sc: Scenario) -> set[int]:
    """Lines that cannot be energized after the fault; kept open."""
    region(sc)
    return sc._outside


def repair(sc: Scenario, preferred_open, weights=None) -> frozenset[int]:
    """Closest radial configuration to a (possibly invalid) proposal.

    Kruskal: close lines the proposal wants closed first, so the result keeps as many of
    the proposal's decisions as possible while being a spanning tree of the restorable region.
    """
    net = sc.net
    buses, lines, *_ = region(sc)
    preferred_open = set(preferred_open)
    g = nx.Graph()
    g.add_nodes_from(buses)
    for l in lines:
        a, b = net.endpoints(l)
        w = 1.0 if l in preferred_open else 0.0
        if weights is not None:
            w += 1e-3 * weights.get(l, 0.0)
        g.add_edge(a, b, weight=w, line=l)
    tree = nx.minimum_spanning_tree(g, weight="weight")
    closed = {d["line"] for _, _, d in tree.edges(data=True)}
    return frozenset(set(range(net.n_line)) - closed)


def random_tree(sc: Scenario, rng: np.random.Generator) -> frozenset[int]:
    """Random radial configuration (MST over random weights)."""
    net = sc.net
    buses, lines, *_ = region(sc)
    g = nx.Graph()
    for l in lines:
        a, b = net.endpoints(l)
        g.add_edge(a, b, weight=rng.random(), line=l)
    tree = nx.minimum_spanning_tree(g)
    closed = {d["line"] for _, _, d in tree.edges(data=True)}
    return frozenset(set(range(net.n_line)) - closed)


def branch_exchange(sc: Scenario, open_lines, max_iter: int = 50) -> tuple[frozenset[int], int]:
    """Steepest-descent branch exchange (Civanlar et al. 1988).

    Close one open line, which creates exactly one loop, and open another line of that loop.
    Repeat while the objective improves. Returns (configuration, number of power flows run).
    """
    net = sc.net
    buses, lines, *_ = region(sc)
    cur = frozenset(open_lines)
    f_cur, _ = evaluate(sc, cur)
    n_pf = 1
    for _ in range(max_iter):
        closed = [l for l in lines if l not in cur]
        g = nx.Graph()
        for l in closed:
            a, b = net.endpoints(l)
            g.add_edge(a, b, line=l)
        best, best_f = None, f_cur
        for t in (l for l in lines if l in cur):
            a, b = net.endpoints(t)
            try:
                path = nx.shortest_path(g, a, b)
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            for u, v in zip(path, path[1:]):
                o = g[u][v]["line"]
                cand = (cur - {t}) | {o}
                f, _ = evaluate(sc, cand)
                n_pf += 1
                if f < best_f - 1e-9:
                    best, best_f = cand, f
        if best is None:
            break
        cur, f_cur = best, best_f
    return cur, n_pf
