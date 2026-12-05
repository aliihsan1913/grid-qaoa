import hashlib
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from gridqaoa import Scenario, load_ieee33, run_pf
from gridqaoa.solvers import annealing, exhaustive, milp, qaoa, qubo
from gridqaoa.solvers.common import evaluate, region, repair
from gridqaoa.solvers.qaoa import XYQAOA, apply_gates, build_circuit, circuit_resources
from gridqaoa.solvers.qubo import QUBO, fit_qubo

NET = load_ieee33()
BARAN_WU_OPT = {6, 8, 13, 31, 36}          # lines 7, 9, 14, 32, 37 (1-indexed)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fault7():
    sc = Scenario(NET, {6})
    return sc, qubo.solve(sc, seed=0), exhaustive.solve(sc)


# ----------------------------------------------------------------- power flow
def test_base_case_matches_literature():
    pf = run_pf(NET, NET.default_open())
    assert pf.loss_kw == pytest.approx(202.68, abs=0.01)
    assert pf.v_min == pytest.approx(0.9131, abs=1e-4)


def test_optimal_reconfiguration_matches_literature():
    pf = run_pf(NET, BARAN_WU_OPT)
    assert pf.loss_kw == pytest.approx(139.55, abs=0.01)
    assert pf.v_min == pytest.approx(0.9378, abs=1e-4)


def test_against_pandapower():
    pp = pytest.importorskip("pandapower")
    pn = pytest.importorskip("pandapower.networks")
    for opened in (NET.default_open(), BARAN_WU_OPT, {2, 9, 26, 33, 35}):
        ref = pn.case33bw()
        ref.line.in_service = [i not in opened for i in ref.line.index]
        pp.runpp(ref)
        ours = run_pf(NET, opened)
        assert ours.loss_kw == pytest.approx(ref.res_line.pl_mw.sum() * 1000, rel=1e-6)
        assert ours.vm_pu == pytest.approx(ref.res_bus.vm_pu.to_numpy(), abs=1e-6)


def test_loop_is_not_radial():
    assert not run_pf(NET, set()).radial            # all ties closed -> 5 loops


def test_fault_deenergizes_downstream():
    pf = Scenario(NET, {6}).post_fault()          # line 7 (bus 7-8)
    assert not pf.energized[7:18].any() and pf.energized[:7].all()


# ----------------------------------------------------------------- exhaustive search
def test_exhaustive_scans_every_radial_configuration():
    sol = exhaustive.solve(Scenario(NET, set()))
    assert sol.info["n_combinations_checked"] == 376_992      # C(36, 5) loop-line subsets
    assert sol.info["n_radial_configs"] == 50_751             # known count for the 33-bus feeder
    assert 0 < sol.info["n_no_ac_solution"] < sol.info["n_radial_configs"]


def test_binding_voltage_limit_changes_the_optimum():
    loose = exhaustive.solve(Scenario(NET, set(), v_min=0.90))
    tight = exhaustive.solve(Scenario(NET, set(), v_min=0.935))
    assert loose.pf.v_min < 0.935                             # the loose optimum violates 0.935
    assert tight.feasible and tight.pf.v_min >= 0.935
    assert tight.open_lines != loose.open_lines


def test_repair_always_returns_radial():
    sc = Scenario(NET, {6})
    rng = np.random.default_rng(0)
    _, _, _, loop_lines, _ = region(sc)
    for _ in range(50):
        proposal = set(rng.choice(loop_lines, size=rng.integers(0, 10), replace=False))
        pf = run_pf(NET, repair(sc, proposal) | sc.faulted)
        assert pf.radial and pf.energized.all()


# ----------------------------------------------------------------- classical solvers
def test_milp_restores_all_load():
    sol = milp.solve(Scenario(NET, {6}))
    assert sol.feasible and sol.pf.unserved_kw == 0


def test_milp_respects_binding_voltage_limit():
    sol = milp.solve(Scenario(NET, set(), v_min=0.935))
    assert sol.feasible and sol.pf.v_min >= 0.935 and sol.pf.unserved_kw == 0


def test_milp_sheds_load_when_voltage_limit_is_tight():
    sol = milp.solve(Scenario(NET, {6}, v_min=0.95), time_limit=120)
    assert sol.feasible and 0 < sol.pf.unserved_kw < 0.2 * NET.total_load_kw


def test_qubo_fit_recovers_exact_quadratic():
    rng = np.random.default_rng(1)
    n = 6
    Q = np.triu(rng.normal(size=(n, n)))
    Y = rng.integers(0, 2, size=(200, n)).astype(float)
    f = np.einsum("bi,ij,bj->b", Y, Q, Y) + 3.0
    q = fit_qubo(list(range(n)), 0, Y, f, ridge=1e-9, penalty=0.0)
    assert q.energy(Y) == pytest.approx(f, abs=1e-5)


def test_annealing_finds_ground_state():
    rng = np.random.default_rng(2)
    n = 10
    Q = np.triu(rng.normal(size=(n, n)))
    q = QUBO(Q, 0.0, list(range(n)), k=n // 2)
    allb = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    best = q.energy(allb).min()
    s = annealing.sample(q, num_reads=32, rng=rng)
    assert q.energy(s[:1])[0] == pytest.approx(best)


def test_hybrid_qubo_reaches_optimum_on_fault_7(fault7):
    sc, q, ex = fault7
    assert evaluate(sc, q.open_lines)[0] == pytest.approx(ex.info["objective"])
    assert q.info["time_qubo_s"] > 0 and q.info["time_local_search_s"] > 0


# ----------------------------------------------------------------- QAOA simulator
def _op(P, q, n):
    I = np.eye(2)
    m = np.array([[1]])
    for k in reversed(range(n)):
        m = np.kron(m, P if k == q else I)
    return m


def test_xy_mixer_matches_matrix_exponential_and_preserves_one_hot():
    n, groups = 4, [[0, 1], [2, 3]]
    cost = np.random.default_rng(3).random(2 ** n)
    sim = XYQAOA(groups, cost)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    g, b = 0.37, 0.81
    ref = sim.initial_state() * np.exp(-1j * g * cost)
    for a, c in sim.pairs:
        ref = expm(-1j * b * (_op(X, a, n) @ _op(X, c, n) + _op(Y, a, n) @ _op(Y, c, n)) / 2) @ ref
    out = sim.state([g], [b])
    assert np.allclose(out, ref)
    assert np.isclose(np.linalg.norm(out), 1)
    assert np.allclose(out[~sim.feasible], 0)


def test_gate_list_reproduces_simulator_up_to_global_phase():
    rng = np.random.default_rng(4)
    groups = [[0, 1, 2], [3, 4]]
    n = 5
    local = QUBO(np.triu(rng.normal(size=(n, n))), 0.0, list(range(n)), 0)
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float)
    e = local.energy(bits)
    scale = e.max() - e.min()
    gam, bet = [0.4, 1.1], [0.7, 0.2]
    sim = XYQAOA(groups, (e - e.min()) / scale)
    gates = build_circuit(groups, local, scale, gam, bet)
    a, b = apply_gates(gates, n), sim.state(gam, bet)
    assert abs(abs(np.vdot(a, b)) - 1) < 1e-10                # equal up to a global phase
    res = circuit_resources(gates)
    assert res["2q_xy"] == 2 * (3 + 1) and res["2q_wprep"] == (3 - 1) + (2 - 1)


# ----------------------------------------------------------------- QAOA pipeline / ablation
def test_qaoa_timings_and_costs_are_reported(fault7):
    sc, q, _ = fault7
    s = qaoa.solve(sc, q, start="warm", method="qaoa", seed=0)
    T = s.info["timings"]
    for k in ("register_s", "training_power_flows_s", "hamiltonian_s", "sim_setup_s",
              "simulation_s", "circuit_s", "verification_s", "qubo_prep_s", "total_hybrid_s"):
        assert k in T and T[k] >= 0
    assert T["total_hybrid_s"] == pytest.approx(T["quantum_stage_s"] + T["qubo_prep_s"])
    assert T["qubo_prep_s"] == pytest.approx(q.info["time_qubo_s"])
    assert s.info["power_flows_total"] == s.info["power_flows_stage"] + q.info["qubo_only_power_flows"]
    assert s.info["leakage"] < 1e-12
    pf_before = s.info["power_flows_stage"]
    qaoa.score(s)                                             # evaluation-only scan ...
    assert s.info["power_flows_stage"] == pf_before          # ... is not charged to the solver


def test_ablation_arms_are_paired_and_budget_matched(fault7):
    sc, q, _ = fault7
    runs = {m: qaoa.solve(sc, q, start="warm", method=m, seed=3) for m in ("qaoa", "random", "argmin")}
    regs = {m: r.info["_register"] for m, r in runs.items()}
    assert len({tuple(map(tuple, r.groups_lines)) for r in regs.values()}) == 1   # same register
    budgets = {r.info["power_flows_stage"] for r in runs.values()}
    assert len(budgets) == 1                                                       # same budget
    train = [set(regs[m]._cache) - set(runs[m].info["picks"]) for m in runs]
    assert train[0] == train[1] == train[2]                                        # same training sample
    for r in runs.values():
        assert not set(r.info["picks"]) & train[0]                                 # picks are new states


def test_warm_register_contains_incumbent_and_cold_does_not_need_qubo(fault7):
    sc, q, _ = fault7
    inc = q.info["qubo_only_open"]
    warm = qaoa.solve(sc, q, start="warm", method="argmin", seed=0)
    in_register = {x - 1 for g in warm.info["groups"] for x in g}          # groups are 1-indexed
    assert {l for l in inc if l in set(q.info["qubo"].lines)} <= in_register
    cold = qaoa.solve(sc, None, start="cold", method="random", seed=0)
    assert cold.info["timings"]["qubo_prep_s"] == 0 and cold.feasible


# ----------------------------------------------------------------- benchmark outputs
def test_benchmark_v1_is_frozen():
    v1 = ROOT / "docs" / "benchmark_v1"
    manifest = v1 / "MANIFEST.sha256"
    if not manifest.exists():
        pytest.skip("docs not shipped with this installation")
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((v1 / name).read_bytes()).hexdigest() == digest, name


def test_benchmark_v2_smoke(tmp_path):
    from gridqaoa.benchmark import run
    df = run(tmp_path, scenarios=[((3, 27), 0.90)], seeds=1, verbose=False, shedding=False)
    assert (tmp_path / "runs.csv").exists() and (tmp_path / "summary.md").exists()
    assert set(df.solver) >= {"Exhaustive", "MILP (LinDistFlow)", "QUBO + SA -> QAOA (hybrid)",
                              "Ablation cold/qaoa", "Ablation warm/random"}
    hybrid = df[df.solver == "QUBO + SA -> QAOA (hybrid)"]
    inc = df[df.solver == "QUBO + SA"]
    assert (hybrid.objective.values <= inc.objective.values + 1e-9).all()   # never worse than incumbent


def test_qaoa_handles_states_without_ac_solution():
    # the intact feeder's registers contain configurations with voltage collapse (no AC solution)
    sc = Scenario(NET, set())
    for seed in range(3):
        s = qaoa.solve(sc, None, start="cold", method="qaoa", seed=seed, p=1)
        assert np.isfinite(s.info["probs"]).all()
