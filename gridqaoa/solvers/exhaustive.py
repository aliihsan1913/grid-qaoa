"""Exhaustive search over every radial configuration: the ground truth for benchmarking."""
from __future__ import annotations

import time
from itertools import combinations

from ..scenario import Scenario, Solution
from .common import evaluate, outside_lines, region


class _DSU:
    def __init__(self, nodes):
        self.p = {n: n for n in nodes}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def solve(sc: Scenario, keep_all: bool = False) -> Solution:
    t0 = time.perf_counter()
    net = sc.net
    buses, lines, bridges, loop_lines, k = region(sc)
    always_open = outside_lines(sc) | sc.faulted
    ends = {l: net.endpoints(l) for l in lines}

    best, best_open, n_trees, landscape = float("inf"), None, 0, []
    n_combos = n_nonconv = 0
    for opened in combinations(loop_lines, k):
        n_combos += 1
        s = set(opened)
        dsu = _DSU(buses)
        if not all(dsu.union(*ends[l]) for l in lines if l not in s):
            continue                                   # closed lines contain a loop
        n_trees += 1
        cfg = always_open | s
        f, pf = evaluate(sc, cfg)
        n_nonconv += not pf.converged
        if keep_all:
            landscape.append((f, pf.loss_kw, pf.v_min))
        if f < best:
            best, best_open = f, cfg
    info = {"n_radial_configs": n_trees, "objective": best, "n_combinations_checked": n_combos,
            "n_no_ac_solution": n_nonconv}
    if keep_all:
        info["landscape"] = landscape
    return Solution(sc, best_open, "Exhaustive", time.perf_counter() - t0, info)
