"""Classical baseline: mixed-integer linear program with LinDistFlow.

Decision variables
    z_l  line l closed (binary)          e_i  bus i energized (binary)
    P_l, Q_l  line flows (LinDistFlow)   U_i  squared voltage magnitude
    F_l  fictitious commodity flow that enforces connectivity

Radiality = (#closed lines = #energized buses - 1) + every energized bus connected
to the substation. Losses r(P^2+Q^2) are under-estimated by tangent planes, which is
tight at the optimum because the objective minimizes them. Buses may be dropped
(load shedding) when no feasible configuration can serve them.

The MILP voltage model is linear, so every solution is re-checked with the full AC
power flow; if the AC voltage is below the limit, the MILP limit is tightened by the
violation and the problem is solved again.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import pulp

from ..scenario import Scenario, Solution
from .common import UNSERVED_PENALTY, outside_lines, region
from ..powerflow import run_pf


def _tangent_points(vmax: float, n: int) -> np.ndarray:
    """Tangent points for the P^2 under-estimator, dense near zero where most branch flows are."""
    pos = vmax * np.geomspace(0.01, 1.0, n)
    return np.concatenate([-pos[::-1], [0.0], pos])


def _build(sc: Scenario, v_min: float, n_tangent: int = 10):
    net = sc.net
    buses, lines, *_ = region(sc)
    buses = sorted(buses)
    r, x = net.r_pu, net.x_pu
    p = net.p_kw / 1000.0 / net.base_mva
    q = net.q_kvar / 1000.0 / net.base_mva
    n = len(buses)
    p_max = p.sum() * 1.2
    q_max = q.sum() * 1.2
    v_hi = 1.05 ** 2
    M_u = 1.0

    m = pulp.LpProblem("restoration", pulp.LpMinimize)
    z = {l: pulp.LpVariable(f"z_{l}", cat="Binary") for l in lines}
    e = {i: pulp.LpVariable(f"e_{i}", cat="Binary") for i in buses}
    P = {l: pulp.LpVariable(f"P_{l}", -p_max, p_max) for l in lines}
    Q = {l: pulp.LpVariable(f"Q_{l}", -q_max, q_max) for l in lines}
    F = {l: pulp.LpVariable(f"F_{l}", -n, n) for l in lines}
    U = {i: pulp.LpVariable(f"U_{i}", 0, v_hi) for i in buses}
    a = {l: pulp.LpVariable(f"a_{l}", 0) for l in lines}
    b = {l: pulp.LpVariable(f"b_{l}", 0) for l in lines}
    d = {l: pulp.LpVariable(f"d_{l}", 0, 1) for l in lines}

    m += e[net.slack] == 1
    m += U[net.slack] == 1.0
    m += pulp.lpSum(z.values()) == pulp.lpSum(e.values()) - 1

    out_of = {i: [] for i in buses}
    into = {i: [] for i in buses}
    for l in lines:
        i, j = net.endpoints(l)
        out_of[i].append(l)
        into[j].append(l)
        m += z[l] <= e[i]
        m += z[l] <= e[j]
        for var, big in ((P[l], p_max), (Q[l], q_max), (F[l], n)):
            m += var <= big * z[l]
            m += var >= -big * z[l]
        drop = U[i] - U[j] - 2 * (r[l] * P[l] + x[l] * Q[l])
        m += drop <= M_u * (1 - z[l])
        m += drop >= -M_u * (1 - z[l])
        # tangent planes of P^2 and Q^2
        for t in _tangent_points(p_max, n_tangent):
            m += a[l] >= 2 * t * P[l] - t * t
        for t in _tangent_points(q_max, n_tangent):
            m += b[l] >= 2 * t * Q[l] - t * t
        z0 = 0 if l in sc.post_fault_open() else 1
        m += d[l] >= z[l] - z0
        m += d[l] >= z0 - z[l]

    for i in buses:
        if i == net.slack:
            continue
        m += pulp.lpSum(P[l] for l in into[i]) - pulp.lpSum(P[l] for l in out_of[i]) == p[i] * e[i]
        m += pulp.lpSum(Q[l] for l in into[i]) - pulp.lpSum(Q[l] for l in out_of[i]) == q[i] * e[i]
        m += pulp.lpSum(F[l] for l in into[i]) - pulp.lpSum(F[l] for l in out_of[i]) == e[i]
        m += U[i] >= v_min ** 2 * e[i]
        m += U[i] <= v_hi * e[i]

    # I^2 R = (P^2+Q^2)/V^2 * R ; V^2 ~ 0.95^2 on a loaded feeder
    loss_kw = 1000.0 * net.base_mva / 0.95 ** 2 * pulp.lpSum(r[l] * (a[l] + b[l]) for l in lines)
    unserved_kw = pulp.lpSum(net.p_kw[i] * net.priority[i] * (1 - e[i]) for i in buses)
    m += loss_kw + sc.switch_cost_kw * pulp.lpSum(d.values()) + UNSERVED_PENALTY * unserved_kw
    return m, z, lines


@contextmanager
def _quiet(enabled: bool):
    """Silence solver banners printed from C code (fd-level redirect)."""
    if not enabled:
        yield
        return
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), 1)
        try:
            yield
        finally:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)


def _solver(verbose: bool, time_limit: float):
    """HiGHS when installed (faster), otherwise the CBC binary bundled with PuLP.

    The load-shedding term adds a ~1e6 constant to the objective, so a *relative* MIP gap
    would stop far from the optimum: we use an absolute gap of 1 W instead.
    """
    if "HiGHS" in pulp.listSolvers(onlyAvailable=True):
        return pulp.HiGHS(msg=verbose, timeLimit=time_limit, gapRel=1e-9, gapAbs=1e-3)
    return pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit, gapRel=1e-9, gapAbs=1e-3)


def solve(sc: Scenario, time_limit: float = 60.0, max_rounds: int = 5, verbose: bool = False) -> Solution:
    t0 = time.perf_counter()
    target = sc.v_min
    always_open = outside_lines(sc) | sc.faulted
    history = []
    cfg = None
    for _ in range(max_rounds):
        m, z, lines = _build(sc, target)
        with _quiet(not verbose):
            m.solve(_solver(verbose, time_limit))
        if pulp.LpStatus[m.status] not in ("Optimal",):
            history.append({"v_target": target, "status": pulp.LpStatus[m.status]})
            break
        cfg = always_open | {l for l in lines if z[l].value() < 0.5}
        pf = run_pf(sc.net, cfg)
        history.append({"v_target": round(target, 4), "ac_v_min": round(pf.v_min, 4),
                        "milp_obj": round(pulp.value(m.objective), 2)})
        if pf.v_min >= sc.v_min - 1e-6:
            break
        target += (sc.v_min - pf.v_min) + 1e-3   # LinDistFlow was optimistic: tighten and retry
    return Solution(sc, cfg if cfg is not None else sc.post_fault_open(), "MILP (LinDistFlow)",
                    time.perf_counter() - t0, {"rounds": history})
