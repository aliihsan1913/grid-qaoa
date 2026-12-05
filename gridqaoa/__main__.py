"""Command line interface.

    python -m gridqaoa restore --fault 7
    python -m gridqaoa restore --fault 3 --fault 27 --solver all
    python -m gridqaoa restore --fault 7 --vmin 0.95          # forces load shedding
    python -m gridqaoa benchmark
"""
from __future__ import annotations

import argparse
import json
import sys

from . import plotting
from .network import load_ieee33
from .scenario import Scenario
from .solvers import exhaustive, milp, qaoa, qubo
from .solvers.common import evaluate

SOLVERS = ["milp", "qubo", "qaoa", "exhaustive", "all"]


def _print_solution(sol):
    s = sol.summary()
    close, opn = sol.switch_actions()
    print(f"\n[{s['solver']}]  ({s['runtime_s']:.2f} s)")
    print(f"  restored load : {s['served_kw']:,.0f} kW   (unserved {s['unserved_kw']:,.0f} kW)")
    print(f"  losses        : {s['loss_kw']} kW")
    print(f"  min voltage   : {s['v_min_pu']} pu   {'OK' if sol.feasible else 'VIOLATION'}")
    print("  switching plan: " + (" -> ".join(
        [f"close {l + 1}" for l in close] + [f"open {l + 1}" for l in opn]) or "none"))
    print(f"  open lines    : {s['open_set']}")


def cmd_restore(a):
    net = load_ieee33()
    sc = Scenario(net, {l - 1 for l in a.fault}, v_min=a.vmin, switch_cost_kw=a.switch_cost)
    out = plotting.ensure_dir(a.out)
    pf = sc.post_fault()
    print(f"{net.name}: {net.n_bus} buses, {net.n_line} lines, {net.total_load_kw:,.0f} kW")
    print(f"Scenario '{sc.name}': {pf.unserved_kw:,.0f} kW lost, "
          f"{int((~pf.energized).sum())} buses de-energized")

    chosen = ["milp", "qubo", "qaoa"] if a.solver == "all" else [a.solver]
    sols = {}
    if "milp" in chosen:
        sols["milp"] = milp.solve(sc)
    if "qubo" in chosen or "qaoa" in chosen:
        sols["qubo"] = qubo.solve(sc, seed=a.seed)
    if "qaoa" in chosen:
        sols["qaoa"] = qaoa.solve(sc, sols["qubo"], start=a.start, seed=a.seed)
        i = sols["qaoa"].info
        sco = qaoa.score(sols["qaoa"])          # evaluation only, not part of the solve
        T = i["timings"]
        print(f"\nQAOA ({a.start} start, noiseless statevector simulation): {i['n_qubits']} qubits, "
              f"loops {i['groups']}, {i['gates']['2q_total']} two-qubit gates")
        print(f"  P(register optimum) QAOA {sco['p_optimal_qaoa']:.3f} vs uniform {sco['p_optimal_random']:.3f}"
              f",  leakage {i['leakage']:.1e}")
        print("  time: " + ", ".join(f"{k[:-2]} {v:.2f}s" for k, v in T.items()))
        sols["qaoa"].info.update(sco)
        plotting.qaoa_figure(sols["qaoa"], out / "qaoa.png")
    if "exhaustive" in chosen or a.solver == "all" and a.exhaustive:
        sols["exhaustive"] = exhaustive.solve(sc)
    if "qubo" not in chosen and "qubo" in sols:
        sols.pop("qubo")

    for sol in sols.values():
        _print_solution(sol)

    best = min(sols.values(), key=lambda s: evaluate(sc, s.open_lines)[0])
    plotting.restoration_figure(best, out / "restoration.png")
    plotting.voltage_profile(best, out / "voltage_profile.png")
    (out / "solution.json").write_text(json.dumps({k: v.summary() for k, v in sols.items()}, indent=2))
    print(f"\nBest: {best.solver}. Figures and solution.json written to {out}/")


def cmd_benchmark(a):
    from .benchmark import run, summarize
    if a.summarize_only:
        summarize(a.out)
    else:
        run(a.out, seeds=a.seeds)


def main(argv=None):
    p = argparse.ArgumentParser(prog="gridqaoa",
                                description="Testing QAOA on fault restoration in a power distribution grid, with classical baselines")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore", help="restore service after a fault")
    r.add_argument("--fault", type=int, action="append", default=[],
                   help="faulted line number (1-37, as in Baran & Wu); repeat for multiple faults")
    r.add_argument("--solver", choices=SOLVERS, default="all")
    r.add_argument("--vmin", type=float, default=0.90, help="minimum voltage [pu]")
    r.add_argument("--switch-cost", type=float, default=5.0, help="cost of one switching operation [kW]")
    r.add_argument("--exhaustive", action="store_true", help="with --solver all, also run exhaustive search")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--start", choices=["warm", "cold"], default="warm", help="QAOA register construction")
    r.add_argument("--out", default="results")
    r.set_defaults(func=cmd_restore)
    b = sub.add_parser("benchmark", help="compare all solvers against the exhaustive optimum")
    b.add_argument("--seeds", type=int, default=5)
    b.add_argument("--out", default="results")
    b.add_argument("--summarize-only", action="store_true", help="rebuild summary.md / figures from runs.csv")
    b.set_defaults(func=cmd_benchmark)
    a = p.parse_args(argv)
    for l in getattr(a, "fault", []):
        if not 1 <= l <= 37:
            p.error(f"line {l} does not exist (1-37)")
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
