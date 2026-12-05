"""QAOA on a reduced restoration register: noiseless statevector *simulation* (numpy).

Nothing here runs on quantum hardware. Probabilities are exact, with no shot noise,
gate errors or connectivity constraints, so they are an upper bound on what a device
would achieve.

Pipeline (each stage is timed separately, see ``QAOAResult.timings``):

1. register      k independent loops of the restorable region (minimum cycle basis); keep
                 m candidate lines per loop -> k*m qubits in one-hot groups.
                 warm start: one candidate per loop is the line opened by an incumbent
                 (the QUBO + SA solution); the rest are the lowest-energy lines of the
                 global surrogate QUBO.
                 cold start: m random lines per loop, no incumbent, no surrogate information.
2. hamiltonian   local quadratic model fitted on AC power flows of a random ~40 % of the
                 register's feasible states (these power flows are counted).
3. circuit       explicit gate list: W-state preparation per group, then p layers of
                 phase (P) / controlled-phase (CP) cost gates and XY-ring mixer gates.
4. simulation    statevector simulation + classical angle optimization (COBYLA).
5. verification  sample ``shots`` bitstrings, run the AC power flow on the ``top_verify``
                 most frequent states not evaluated yet (after radial repair); return the
                 best state evaluated in the whole stage (training sample included).

Scoring helpers that evaluate *every* register state (to report P(optimum)) are kept out
of the solve path and out of its timings.

Ablation (paired design): every method shares the same training sample and then chooses
``top_verify`` new states to evaluate: QAOA (most measured states), uniform random, or the
exact classical argmin of the same local model. The power-flow budget is identical; the
method's own contribution is whether its picks beat the best training state.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

from ..scenario import Scenario, Solution
from .common import evaluate, outside_lines, region, repair
from .qubo import QUBO, fit_qubo


# --------------------------------------------------------------------------- simulator
class XYQAOA:
    """Statevector simulator for QAOA with one-hot groups and an XY-ring mixer."""

    def __init__(self, groups: list[list[int]], cost: np.ndarray):
        self.groups = groups
        self.n = sum(len(g) for g in groups)
        self.cost = cost                                      # diagonal, length 2^n
        self.n_evals = 0
        idx = np.arange(2 ** self.n)
        self.bits = ((idx[:, None] >> np.arange(self.n)) & 1).astype(np.int8)
        self.feasible = np.all([self.bits[:, g].sum(1) == 1 for g in groups], axis=0)
        self.pairs = mixer_pairs(groups)
        self._pair_idx = []
        for a, b in self.pairs:
            src = np.flatnonzero((self.bits[:, a] == 1) & (self.bits[:, b] == 0))
            dst = src ^ (1 << a) ^ (1 << b)
            self._pair_idx.append((src, dst))

    def initial_state(self) -> np.ndarray:
        psi = np.zeros(2 ** self.n, complex)
        psi[self.feasible] = 1.0
        return psi / np.linalg.norm(psi)                     # product of W-states

    def state(self, gammas, betas) -> np.ndarray:
        psi = self.initial_state()
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.cost)
            c, s = np.cos(b), -1j * np.sin(b)
            for src, dst in self._pair_idx:                    # exp(-i b (XX+YY)/2) on (a,b)
                u, v = psi[src].copy(), psi[dst].copy()
                psi[src] = c * u + s * v
                psi[dst] = s * u + c * v
        return psi

    def expectation(self, params) -> float:
        self.n_evals += 1
        p = len(params) // 2
        psi = self.state(params[:p], params[p:])
        return float(np.real(np.vdot(psi, self.cost * psi)))

    def optimize(self, p: int = 3, restarts: int = 8, rng=None):
        rng = rng or np.random.default_rng(0)
        best = None
        for r in range(restarts):
            if r == 0:   # linear-ramp start (annealing-inspired)
                x0 = np.concatenate([np.linspace(0.1, 1.0, p) * 0.8, np.linspace(1.0, 0.1, p) * 0.8])
            else:
                x0 = rng.uniform(0, np.pi / 2, 2 * p)
            res = minimize(self.expectation, x0, method="COBYLA", options={"maxiter": 400})
            if best is None or res.fun < best.fun:
                best = res
        return best


def mixer_pairs(groups):
    pairs = []
    for g in groups:
        if len(g) == 2:
            pairs.append((g[0], g[1]))
        elif len(g) > 2:
            pairs += [(g[i], g[(i + 1) % len(g)]) for i in range(len(g))]
    return pairs


# --------------------------------------------------------------------------- circuit
def build_circuit(groups, local: QUBO, scale: float, gammas, betas, tol: float = 1e-12):
    """Gate list of the QAOA circuit (logical gates, before hardware transpilation).

    The cost unitary exp(-i g E(b)/scale) for binary b factorizes exactly into
    P(-g Q_ii/scale) on qubit i and CP(-g Q_ij/scale) on pairs (global phase dropped).
    """
    n = local.Q.shape[0]
    gates = [("W", tuple(g)) for g in groups]
    pairs = mixer_pairs(groups)
    for g_, b_ in zip(gammas, betas):
        for i in range(n):
            if abs(local.Q[i, i]) > tol:
                gates.append(("P", i, -g_ * local.Q[i, i] / scale))
        for i in range(n):
            for j in range(i + 1, n):
                if abs(local.Q[i, j]) > tol:
                    gates.append(("CP", i, j, -g_ * local.Q[i, j] / scale))
        for a, b in pairs:
            gates.append(("XY", a, b, b_))
    return gates


def circuit_resources(gates) -> dict:
    """Logical gate counts. W_m preparation costs m-1 two-qubit gates (linear construction)."""
    one_q = sum(1 for g in gates if g[0] == "P")
    cp = sum(1 for g in gates if g[0] == "CP")
    xy = sum(1 for g in gates if g[0] == "XY")
    w2q = sum(len(g[1]) - 1 for g in gates if g[0] == "W")
    return {"1q_phase": one_q, "2q_cphase": cp, "2q_xy": xy, "2q_wprep": w2q,
            "2q_total": cp + xy + w2q}


def apply_gates(gates, n: int) -> np.ndarray:
    """Reference dense simulation of a gate list (used by the tests on small registers)."""
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n)) & 1
    groups = [list(g[1]) for g in gates if g[0] == "W"]
    feas = np.all([bits[:, gr].sum(1) == 1 for gr in groups], axis=0)   # product of W-states
    psi = feas.astype(complex) / np.sqrt(feas.sum())
    for g in gates:
        if g[0] == "P":
            psi = psi * np.exp(1j * g[2] * bits[:, g[1]])
        elif g[0] == "CP":
            psi = psi * np.exp(1j * g[3] * bits[:, g[1]] * bits[:, g[2]])
        elif g[0] == "XY":
            a, b, beta = g[1], g[2], g[3]
            src = np.flatnonzero((bits[:, a] == 1) & (bits[:, b] == 0))
            dst = src ^ (1 << a) ^ (1 << b)
            u, v = psi[src].copy(), psi[dst].copy()
            c, s = np.cos(beta), -1j * np.sin(beta)
            psi[src] = c * u + s * v
            psi[dst] = s * u + c * v
    return psi


# --------------------------------------------------------------------------- register
def _loops(sc: Scenario) -> list[list[int]]:
    net = sc.net
    _, lines, *_ = region(sc)
    g = nx.Graph()
    for l in lines:
        a, b = net.endpoints(l)
        g.add_edge(a, b, line=l)
    loops = []
    for cyc in nx.minimum_cycle_basis(g):
        order = _order_cycle(g, cyc)
        loops.append([g[u][v]["line"] for u, v in zip(order, order[1:] + order[:1])])
    return loops


def _order_cycle(g, nodes):
    nodes = set(nodes)
    sub = g.subgraph(nodes)
    start = min(nodes)
    order, prev = [start], None
    while len(order) < len(nodes):
        nxt = sorted(v for v in sub[order[-1]] if v != prev and v not in order[1:])
        prev = order[-1]
        order.append(nxt[0])
    return order


def warm_register(sc: Scenario, qubo: QUBO, incumbent_open, m: int = 3):
    """One candidate per loop from the incumbent, the rest ranked by the global surrogate."""
    loops = _loops(sc)
    inc = [l for l in incumbent_open if l in set(qubo.lines)]
    bg = nx.Graph()
    for i, lp in enumerate(loops):
        for l in inc:
            if l in lp:
                bg.add_edge(("loop", i), ("line", l))
    match = nx.bipartite.maximum_matching(bg, top_nodes=[x for x in bg if x[0] == "loop"]) \
        if bg.number_of_edges() else {}
    col = {l: i for i, l in enumerate(qubo.lines)}
    lin = np.diag(qubo.Q)
    used, groups = set(), []
    for i, lp in enumerate(loops):
        g = []
        anchor = match.get(("loop", i))
        if anchor is not None:
            g.append(anchor[1])
        for l in sorted((l for l in lp if l in col), key=lambda l: lin[col[l]]):
            if len(g) >= m:
                break
            if l not in g and l not in used and l not in inc:
                g.append(l)
        used.update(g)
        groups.append(g)
    return groups


def cold_register(sc: Scenario, m: int = 3, rng=None):
    """m random lines per loop (distinct across loops). Uses only the loop structure."""
    rng = rng or np.random.default_rng()
    _, _, bridges, _, _ = region(sc)
    used, groups = set(bridges), []
    for lp in _loops(sc):
        free = [l for l in lp if l not in used]
        pick = list(rng.choice(free, size=min(m, len(free)), replace=False))
        used.update(pick)
        groups.append([int(x) for x in pick])
    return groups


# --------------------------------------------------------------------------- solve
@dataclass
class Register:
    sc: Scenario
    groups_lines: list[list[int]]
    groups: list[list[int]] = field(init=False)
    qubit_line: list[int] = field(init=False)

    def __post_init__(self):
        self.qubit_line = [l for g in self.groups_lines for l in g]
        self.groups, q = [], 0
        for g in self.groups_lines:
            self.groups.append(list(range(q, q + len(g))))
            q += len(g)
        self.n = q
        idx = np.arange(2 ** self.n)
        self.bits = ((idx[:, None] >> np.arange(self.n)) & 1).astype(float)
        self.feasible = np.all([self.bits[:, g].sum(1) == 1 for g in self.groups], axis=0)
        self.feas_idx = np.flatnonzero(self.feasible)
        self._always_open = outside_lines(self.sc) | self.sc.faulted
        self._cache: dict[int, tuple[float, frozenset]] = {}

    def true_cost(self, i: int):
        """AC power flow of bitstring i (after radial repair). Cached."""
        i = int(i)
        if i not in self._cache:
            opened = {self.qubit_line[j] for j in np.flatnonzero(self.bits[i])}
            cfg = repair(self.sc, opened) | self._always_open
            self._cache[i] = (evaluate(self.sc, cfg)[0], cfg)
        return self._cache[i]


def solve(sc: Scenario, qubo_solution: Solution | None = None, *, start: str = "warm",
          method: str = "qaoa", m: int = 3, p: int = 3, shots: int = 1024,
          train_frac: float = 0.4, top_verify: int = 10, seed: int = 0,
          incumbent=None) -> Solution:
    """Hybrid solve on a reduced register.

    start   "warm" (incumbent + surrogate candidates) or "cold" (random candidates)
    method  "qaoa", "random" (uniform sampling) or "argmin" (exact minimum of the local model)
    The power-flow budget is identical for the three methods: n_train + top_verify.
    """
    if method not in ("qaoa", "random", "argmin"):
        raise ValueError(method)
    rng = np.random.default_rng(seed)
    T = {}
    t = time.perf_counter()
    if start == "warm":
        qubo = qubo_solution.info["qubo"]
        inc = incumbent if incumbent is not None else qubo_solution.info.get(
            "qubo_only_open", qubo_solution.open_lines)
        groups_lines = warm_register(sc, qubo, inc, m)
    elif start == "cold":
        groups_lines = cold_register(sc, m, rng)
    else:
        raise ValueError(start)
    reg = Register(sc, groups_lines)
    T["register_s"] = time.perf_counter() - t

    # ---- shared training sample: identical for every method (paired ablation) ---------
    n = reg.n
    n_train = min(len(reg.feas_idx), max(2 * n, int(train_frac * len(reg.feas_idx))))
    t = time.perf_counter()
    train = rng.choice(reg.feas_idx, size=n_train, replace=False)
    t_train = np.array([reg.true_cost(i)[0] for i in train])
    T["training_power_flows_s"] = time.perf_counter() - t
    train_set = set(int(i) for i in train)
    unseen = np.array([i for i in reg.feas_idx if int(i) not in train_set])
    k_new = min(top_verify, len(unseen))
    pick_rng = np.random.default_rng([seed, 1])       # method-specific randomness

    energy = None
    if method in ("qaoa", "argmin"):
        t = time.perf_counter()
        # states without an AC solution (voltage collapse) have infinite cost: cap them for the fit
        finite = np.isfinite(t_train)
        cap = np.percentile(t_train[finite], 90) * 1.5 if finite.any() else 1.0
        t_fit = np.where(finite, np.minimum(t_train, cap), cap)
        local = fit_qubo(list(range(n)), len(reg.groups), reg.bits[train], t_fit, ridge=1e-1, penalty=0.0)
        energy = local.energy(reg.bits)
        feas_e = energy[reg.feasible]
        e_min, scale = feas_e.min(), (feas_e.max() - feas_e.min() + 1e-12)
        cost = (energy - e_min) / scale
        T["hamiltonian_s"] = time.perf_counter() - t

    info = {"start": start, "method": method, "n_qubits": n, "layers": p,
            "groups": [[l + 1 for l in g] for g in groups_lines], "feasible_states": int(len(reg.feas_idx)),
            "n_train": int(n_train), "top_verify": top_verify}

    # ---- each method chooses k_new states that have not been evaluated yet ----------------
    if method == "qaoa":
        t = time.perf_counter()
        sim = XYQAOA(reg.groups, cost)
        T["sim_setup_s"] = time.perf_counter() - t
        t = time.perf_counter()
        res = sim.optimize(p=p, rng=pick_rng)
        probs = np.abs(sim.state(res.x[:p], res.x[p:])) ** 2
        T["simulation_s"] = time.perf_counter() - t
        t = time.perf_counter()
        gates = build_circuit(reg.groups, local, scale, res.x[:p], res.x[p:])
        T["circuit_s"] = time.perf_counter() - t
        t = time.perf_counter()
        samples = pick_rng.choice(len(probs), size=shots, p=probs / probs.sum())
        counts = np.bincount(samples, minlength=len(probs)).astype(float)
        # most frequently measured unseen states; ties / unused budget broken by probability
        order = np.lexsort((-probs[unseen], -counts[unseen]))
        picks = [int(i) for i in unseen[order[:k_new]]]
        info.update({"probs": probs, "angles": res.x.round(4).tolist(), "circuit_evals": sim.n_evals,
                     "leakage": float(probs[~reg.feasible].sum()), "gates": circuit_resources(gates),
                     "shots": shots,
                     "p_train_states": float(probs[list(train_set)].sum())})
    elif method == "random":
        t = time.perf_counter()
        picks = [int(i) for i in pick_rng.choice(unseen, size=k_new, replace=False)]
    elif method == "argmin":
        t = time.perf_counter()
        picks = [int(i) for i in unseen[np.argsort(energy[unseen])[:k_new]]]
    else:
        raise ValueError(method)
    pick_f = [reg.true_cost(i)[0] for i in picks]
    T["verification_s"] = time.perf_counter() - t

    train_best = float(np.min(t_train))
    pick_best = float(min(pick_f)) if pick_f else np.inf
    best_i = min(reg._cache, key=lambda i: reg._cache[i][0])   # best of everything evaluated
    best_f, cfg = reg._cache[best_i]
    info.update({"picks": picks, "train_best": train_best, "pick_best": pick_best,
                 "pick_improved_training": bool(pick_best < train_best - 1e-6)})

    T["quantum_stage_s"] = sum(T.values())
    if start == "warm" and qubo_solution is not None:
        T["qubo_prep_s"] = qubo_solution.info.get("time_qubo_s", 0.0)
    else:
        T["qubo_prep_s"] = 0.0
    T["total_hybrid_s"] = T["quantum_stage_s"] + T["qubo_prep_s"]
    assert len(reg._cache) == n_train + k_new
    pf_upstream = qubo_solution.info.get("qubo_only_power_flows", 0) if (start == "warm" and qubo_solution) else 0
    info.update({"timings": T, "power_flows_stage": len(reg._cache),
                 "power_flows_total": len(reg._cache) + pf_upstream,
                 "_register": reg, "_energy": energy, "objective": best_f})
    name = {"qaoa": f"QAOA (p={p}, {n} qubits)", "random": "random sampling", "argmin": "local-model argmin"}[method]
    return Solution(sc, cfg, f"{name} [{start}]", T["total_hybrid_s"], info)


# --------------------------------------------------------------------------- scoring
def score(sol: Solution) -> dict:
    """Evaluation only (not part of the solve): scan every register state with the AC
    power flow to measure P(register optimum), model fidelity and register quality."""
    info = sol.info
    reg: Register = info["_register"]
    true = np.array([reg.true_cost(i)[0] for i in reg.feas_idx])
    best = true.min()
    opt_states = reg.feas_idx[true <= best + 1e-6]
    out = {"register_best_objective": float(best),
           "found_register_optimum": bool(info["objective"] <= best + 1e-6),
           "p_optimal_random": len(opt_states) / len(reg.feas_idx),
           "surrogate_spearman": (float(spearmanr(info["_energy"][reg.feas_idx], true)[0])
                                  if info["_energy"] is not None else None)}
    if "probs" in info:
        probs = info["probs"]
        out["p_optimal_qaoa"] = float(probs[opt_states].sum())
        out["amplification"] = out["p_optimal_qaoa"] / out["p_optimal_random"]
        out["true_obj"] = {int(i): float(v) for i, v in zip(reg.feas_idx, true)}
    return out
