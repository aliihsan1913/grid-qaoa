r"""QUBO formulation of feeder reconfiguration (quantum-ready path).

Network losses are not a quadratic function of switch states, so we learn one:

    E(y) = c + h.y + y^T J y  +  w_sw * sum_e |y_e - y0_e|  +  A (sum(y) - k)^2
           \_ learned losses _/    \_ exact switching cost _/    \_ radial count _/

y_e = 1 if loop line e is opened, y0 is the post-fault state. The switching term is linear
in y, so it is written exactly. h and J are fitted by ridge regression on configurations whose true cost comes from the
AC power flow (a surrogate-model / FMQA-style loop). The QUBO is then minimized by a
sampler (simulated annealing here; a quantum annealer or QAOA would plug in the same way).
Every sample is repaired to the nearest radial configuration (Kruskal) and re-evaluated
with the real power flow, so the physics never comes from the surrogate.

    QUBO proposes  ->  Kruskal repairs  ->  power flow verifies  ->  surrogate is refitted
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..scenario import Scenario, Solution
from .common import branch_exchange, evaluate, n_switch_ops, outside_lines, random_tree, region, repair
from . import annealing


@dataclass
class QUBO:
    Q: np.ndarray          # upper-triangular, energy = y^T Q y + offset
    offset: float
    lines: list[int]       # variable index -> line id
    k: int                 # number of lines to open

    @property
    def n(self) -> int:
        return len(self.lines)

    def energy(self, y: np.ndarray) -> np.ndarray:
        y = np.atleast_2d(y).astype(float)
        return np.einsum("bi,ij,bj->b", y, self.Q, y) + self.offset

    def decode(self, y) -> set[int]:
        return {self.lines[i] for i in np.flatnonzero(np.asarray(y) > 0.5)}


def _features(Y: np.ndarray) -> np.ndarray:
    n = Y.shape[1]
    iu = np.triu_indices(n, 1)
    pair = Y[:, iu[0]] * Y[:, iu[1]]
    return np.hstack([np.ones((len(Y), 1)), Y, pair])


def fit_qubo(lines: list[int], k: int, Y: np.ndarray, f: np.ndarray, ridge: float = 1e-2,
             penalty: float | None = None, linear_exact: np.ndarray | None = None,
             offset_exact: float = 0.0) -> QUBO:
    """Ridge regression of f on [1, y_i, y_i*y_j] -> QUBO matrix (+ one-hot-count penalty)."""
    n = len(lines)
    X = _features(Y)
    mu, sd = f.mean(), f.std() + 1e-9
    t = (f - mu) / sd
    w = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ t)
    c, h, jw = w[0], w[1:n + 1], w[n + 1:]
    Q = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    Q[iu] = jw
    Q[np.diag_indices(n)] = h
    Q *= sd
    offset = c * sd + mu
    if linear_exact is not None:
        Q[np.diag_indices(n)] += linear_exact
        offset += offset_exact
    # cardinality penalty A (sum y - k)^2 = A[sum_i (1-2k) y_i + 2 sum_{i<j} y_i y_j + k^2]
    A = penalty if penalty is not None else 2.0 * (np.abs(Q).sum(axis=1).max() + 1.0)
    Q[np.diag_indices(n)] += A * (1 - 2 * k)
    Q[iu] += 2 * A
    return QUBO(Q, offset + A * k * k, list(lines), k)


def solve(sc: Scenario, n_init: int = 300, rounds: int = 10, per_round: int = 40,
          sampler=None, seed: int = 0, polish: bool = True, verbose: bool = False) -> Solution:
    """Surrogate-QUBO optimization loop. ``sampler(qubo, rng) -> array of samples``."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sampler = sampler or (lambda q, r: annealing.sample(q, num_reads=64, rng=r))
    _, _, _, loop_lines, k = region(sc)
    always_open = outside_lines(sc) | sc.faulted
    col = {l: i for i, l in enumerate(loop_lines)}

    data: dict[frozenset, float] = {}

    physics: dict[frozenset, float] = {}

    def add(cfg):
        key = frozenset(l for l in cfg if l in col)
        if key not in data:
            full = set(cfg) | always_open
            obj, _ = evaluate(sc, full)
            data[key] = obj
            physics[key] = obj - sc.switch_cost_kw * n_switch_ops(sc, full)
        return key

    # switching operations are linear in y: sum over y0=0 of y  +  sum over y0=1 of (1 - y)
    y0 = np.array([1.0 if l in sc.post_fault_open() else 0.0 for l in loop_lines])
    sw_lin = sc.switch_cost_kw * (1 - 2 * y0)
    sw_off = sc.switch_cost_kw * y0.sum()

    add(sc.post_fault_open())
    while len(data) < n_init:
        add(random_tree(sc, rng))

    trace, qubo = [], None
    for it in range(rounds):
        keys = list(data)
        Y = np.zeros((len(keys), len(loop_lines)))
        for r_, key in enumerate(keys):
            Y[r_, [col[l] for l in key]] = 1
        f = np.array([physics[key] for key in keys])
        ok = np.isfinite(f)
        qubo = fit_qubo(loop_lines, k, Y[ok], np.minimum(f[ok], np.percentile(f[ok], 90)),
                        linear_exact=sw_lin, offset_exact=sw_off)
        samples = np.unique(sampler(qubo, rng), axis=0)
        samples = samples[np.argsort(qubo.energy(samples))]
        new = 0
        for y in samples[:per_round]:
            before = len(data)
            add(repair(sc, qubo.decode(y)))
            new += len(data) - before
        best = min(data.values())
        trace.append({"round": it, "evaluated": len(data), "new": new, "best_obj": round(best, 3)})
        if verbose:
            print(trace[-1])

    best_key = min(data, key=data.get)
    best_cfg = set(best_key) | always_open
    t_qubo = time.perf_counter() - t0
    info = {"n_qubits": len(loop_lines), "power_flows": len(data), "trace": trace,
            "qubo_only_objective": data[best_key], "qubo_only_power_flows": len(data),
            "qubo_only_open": frozenset(best_cfg), "time_qubo_s": t_qubo, "time_local_search_s": 0.0}
    name = "QUBO + Simulated Annealing"
    if polish:
        t1 = time.perf_counter()
        best_cfg, n_pf = branch_exchange(sc, best_cfg)
        info["time_local_search_s"] = time.perf_counter() - t1
        info["power_flows"] += n_pf
        name += " + local search"
    sol = Solution(sc, best_cfg, name, time.perf_counter() - t0, info)
    sol.info["qubo"] = qubo
    return sol
