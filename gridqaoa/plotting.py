"""Figures: feeder before/after the fault, voltage profiles, benchmarks, QAOA output."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .powerflow import run_pf  # noqa: E402

CMAP = plt.get_cmap("RdYlGn")
VNORM = Normalize(0.88, 1.0)
DARK = "#3a3a3a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _path(net, l):
    """Straight segment for feeder sections, a curved arc for tie lines (single-line-diagram style)."""
    a, b = net.endpoints(l)
    p, q = net.xy[a], net.xy[b]
    if net.lines.normally_closed.iloc[l]:
        return np.array([p[0], q[0]]), np.array([p[1], q[1]])
    d = q - p
    nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    mid = (p + q) / 2
    sign = 1.0 if mid[1] >= 0 else -1.0
    if abs(d[1]) < 1e-9:                      # same row: bend away from the other rows
        nrm = np.array([0.0, 1.0])
    elif nrm[1] * sign < 0:
        nrm = -nrm
    ctrl = mid + nrm * (0.18 * np.linalg.norm(d) + 0.3)
    t = np.linspace(0, 1, 40)[:, None]
    pts = (1 - t) ** 2 * p + 2 * (1 - t) * t * ctrl + t ** 2 * q
    return pts[:, 0], pts[:, 1]


def _draw(ax, net, open_lines, faulted=(), closed_now=(), opened_now=(), title=""):
    pf = run_pf(net, open_lines)
    xy = net.xy
    for l in range(net.n_line):
        a, b = net.endpoints(l)
        X, Y = _path(net, l)
        is_open = l in open_lines
        lit = pf.energized[a] and pf.energized[b] and not is_open
        if l in faulted:
            ax.plot(X, Y, color="#d62728", lw=3, zorder=2)
            ax.scatter([X[len(X) // 2]], [Y[len(Y) // 2]], marker="X", s=180, color="#d62728",
                       edgecolor="white", zorder=5)
        elif l in closed_now:
            ax.plot(X, Y, color="#1f77b4", lw=3.2, zorder=3)
        elif l in opened_now:
            ax.plot(X, Y, color="#ff7f0e", lw=2.2, ls=(0, (2, 1.5)), zorder=3)
        elif is_open:
            ax.plot(X, Y, color="#b0b0b0", lw=1.2, ls=(0, (3, 3)), zorder=1)
        else:
            ax.plot(X, Y, color="#222" if lit else "#888", lw=1.8, zorder=1)
    colors = [CMAP(VNORM(v)) if e else DARK for v, e in zip(pf.vm_pu, pf.energized)]
    size = 30 + net.p_kw / 2.5
    ax.scatter(xy[:, 0], xy[:, 1], s=size, c=colors, edgecolor="black", lw=0.6, zorder=4)
    ax.scatter(*xy[net.slack], marker="s", s=220, color="#1f1f1f", zorder=6)
    for i, (x, y) in enumerate(xy):
        ax.annotate(str(i + 1), (x, y), xytext=(0, -11 if y <= 0 else 7), textcoords="offset points",
                    fontsize=6.5, color="#555", ha="center")
    ax.set_title(title, fontsize=11, loc="left")
    sub = (f"served {pf.served_kw:,.0f}/{net.total_load_kw:,.0f} kW   "
           f"loss {pf.loss_kw:.1f} kW   Vmin {pf.v_min:.3f} pu") if pf.radial else "not radial"
    ax.text(0.0, -0.02, sub, transform=ax.transAxes, fontsize=9, color="#333", va="top")
    ax.set_aspect("equal")
    ax.axis("off")
    return pf


def restoration_figure(solution, path):
    sc = solution.scenario
    net = sc.net
    close, opn = solution.switch_actions()
    fig, axes = plt.subplots(3, 1, figsize=(13, 11.5))
    _draw(axes[0], net, net.default_open(), title="1  Normal operation")
    _draw(axes[1], net, sc.post_fault_open(), faulted=sc.faulted,
          title=f"2  Fault on line {', '.join(str(l + 1) for l in sorted(sc.faulted))}: downstream buses lose supply")
    plan = " -> ".join([f"close {c + 1}" for c in close] + [f"open {o + 1}" for o in opn]) or "none"
    _draw(axes[2], net, solution.open_lines, faulted=sc.faulted, closed_now=close, opened_now=opn,
          title=f"3  Restored by {solution.solver}   |   switching plan: {plan}")
    handles = [
        Line2D([], [], color="#222", lw=1.8, label="energized line"),
        Line2D([], [], color="#b0b0b0", lw=1.2, ls=(0, (3, 3)), label="open switch / tie line"),
        Line2D([], [], color="#d62728", lw=3, label="faulted line"),
        Line2D([], [], color="#1f77b4", lw=3.2, label="closed by solver"),
        Line2D([], [], color="#ff7f0e", lw=2.2, ls=(0, (2, 1.5)), label="opened by solver"),
        Line2D([], [], marker="o", ls="", color=DARK, label="de-energized bus"),
        Line2D([], [], marker="s", ls="", color="#1f1f1f", label="substation"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.02, right=0.9, top=0.97, bottom=0.05, hspace=0.25)
    cax = fig.add_axes([0.92, 0.3, 0.015, 0.4])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=VNORM, cmap=CMAP), cax=cax)
    cb.set_label("bus voltage [pu]")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def voltage_profile(solution, path):
    sc = solution.scenario
    net = sc.net
    buses = np.arange(1, net.n_bus + 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    for cfg, lab, st in [(net.default_open(), "normal operation", dict(color="#7f7f7f", ls="--")),
                         (sc.post_fault_open(), "after fault", dict(color="#d62728", alpha=0.8)),
                         (solution.open_lines, f"restored ({solution.solver})", dict(color="#1f77b4", lw=2.2))]:
        pf = run_pf(net, cfg)
        v = np.where(pf.energized, pf.vm_pu, np.nan)
        ax.plot(buses, v, marker="o", ms=3.5, label=lab, **st)
        dark = ~pf.energized
        if lab == "after fault" and dark.any():
            ax.scatter(buses[dark], np.full(dark.sum(), 0.885), marker="v", color="#d62728", s=18,
                       label="de-energized after fault")
    ax.axhline(sc.v_min, color="black", lw=1, ls=":")
    ax.text(net.n_bus + 0.3, sc.v_min, f" limit {sc.v_min:.2f}", va="center", fontsize=8)
    ax.set_xlabel("bus")
    ax.set_ylabel("voltage [pu]")
    ax.set_ylim(0.875, 1.03)
    ax.set_xticks(buses[::2])
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    ax.set_title(f"Voltage profile: {sc.name}", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def qaoa_figure(qaoa_solution, path, top: int = 25):
    info = qaoa_solution.info
    probs = info["probs"]
    true_obj = info["true_obj"]
    states = sorted(true_obj, key=lambda i: true_obj[i])
    best = true_obj[states[0]]
    shown = states[:top]
    p_rand = 1.0 / info["feasible_states"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    gaps = [(true_obj[i] - best) / best * 100 for i in shown]
    ax.bar(range(len(shown)), [probs[i] for i in shown],
           color=["#2ca02c" if g < 1e-6 else "#7da7d9" for g in gaps])
    ax.axhline(p_rand, color="black", ls=":", lw=1)
    ax.text(len(shown) - 0.5, p_rand, " random guess", fontsize=8, va="bottom", ha="right")
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels([f"{g:.1f}" for g in gaps], rotation=90, fontsize=7)
    ax.set_xlabel("feasible configurations, sorted by true objective  (label = gap to optimum, %)")
    ax.set_ylabel("measurement probability")
    ax.set_title(f"{qaoa_solution.scenario.name}: QAOA output  ({info['n_qubits']} qubits, p={info['layers']}, "
                 f"{info['feasible_states']} feasible states)", loc="left")
    ax = axes[1]
    labels = ["uniform\nsampling", "QAOA\n(simulated)"]
    vals = [info["p_optimal_random"], info["p_optimal_qaoa"]]
    ax.bar(labels, vals, color=["#b0b0b0", "#1f77b4"])
    for x, v in enumerate(vals):
        ax.text(x, v, f"{v:.3f}", ha="center", va="bottom")
    ax.set_ylabel("P(best state of the register)")
    ax.set_title(f"{info['amplification']:.1f}x vs random", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ benchmark v2 figures
_MAIN = ["MILP (LinDistFlow)", "QUBO + SA", "QUBO + SA + local search", "QUBO + SA -> QAOA (hybrid)"]
_COL = ["#9467bd", "#2ca02c", "#1f77b4", "#ff7f0e"]


def benchmark_v2_figure(df, path):
    scen = list(dict.fromkeys(df.scenario))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    w = 0.8 / len(_MAIN)
    for k, (s, c) in enumerate(zip(_MAIN, _COL)):
        g = df[df.solver == s].groupby("scenario", sort=False)
        gap = g.gap_pct.mean().reindex(scen)
        t = g.time_s.mean().reindex(scen)
        x = np.arange(len(scen)) + (k - (len(_MAIN) - 1) / 2) * w
        axes[0].bar(x, gap, w, label=s, color=c)
        axes[1].bar(x, t, w, label=s, color=c)
    ex = df[df.solver == "Exhaustive"].set_index("scenario").reindex(scen)
    axes[1].scatter(np.arange(len(scen)), ex.time_s, marker="_", s=500, color="black", label="Exhaustive", zorder=5)
    axes[0].set_ylabel("gap to global optimum [%]  (mean over seeds)")
    axes[0].set_title("Solution quality (lower is better)", loc="left")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("wall-clock time [s]")
    axes[1].set_title("End-to-end wall time", loc="left")
    for ax in axes:
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels(scen, rotation=30, ha="right", fontsize=8)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def ablation_figure(df, path):
    arms = ["warm/qaoa", "warm/random", "warm/argmin", "cold/qaoa", "cold/random", "cold/argmin"]
    g = df[df.solver.str.startswith("Ablation ")].copy()
    g["arm"] = g.solver.str.replace("Ablation ", "")
    agg = g.groupby("arm").agg(gap=("gap_pct", "median"), found=("found_register_opt", "mean"),
                               has=("register_has_global_opt", "mean")).reindex(arms)
    colors = ["#ff7f0e", "#b0b0b0", "#9467bd"] * 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(arms, agg.gap, color=colors)
    for i, v in enumerate(agg.gap):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("median gap to global optimum [%]")
    axes[0].set_title("Final solution quality (same power-flow budget)", loc="left")
    x = np.arange(len(arms))
    axes[1].bar(x - 0.2, agg.has * 100, 0.4, color="#cfcfcf", label="register contains global optimum")
    axes[1].bar(x + 0.2, agg.found * 100, 0.4, color=colors, label="best state of the register found")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arms)
    axes[1].set_ylabel("% of runs")
    axes[1].set_title("Is the register good, and is its best state found?", loc="left")
    axes[1].set_ylim(0, 115)
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.axvline(2.5, color="black", lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def timing_figure(df, path):
    q = df[df.solver == "Ablation warm/qaoa"]
    parts = [("t_qubo_prep_s", "QUBO preparation (surrogate + SA)", "#2ca02c"),
             ("t_training_power_flows_s", "training power flows", "#bcbd22"),
             ("t_hamiltonian_s", "local Hamiltonian fit", "#8c564b"),
             ("t_circuit_s", "circuit build", "#e377c2"),
             ("t_sim_setup_s", "simulator setup", "#7f7f7f"),
             ("t_simulation_s", "statevector simulation + angle optimization", "#ff7f0e"),
             ("t_verification_s", "sampling + AC verification", "#1f77b4")]
    agg = q.groupby("scenario", sort=False)[[p[0] for p in parts]].mean()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    bottom = np.zeros(len(agg))
    for key, lab, c in parts:
        ax.bar(agg.index, agg[key], bottom=bottom, label=lab, color=c)
        bottom += agg[key].to_numpy()
    nq = q.groupby("scenario", sort=False).n_qubits.first().astype(int)
    for i, (b, n) in enumerate(zip(bottom, nq)):
        ax.text(i, b, f"{b:.1f} s\n{n} qubits", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("wall-clock time [s]")
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_title("Where the hybrid QAOA time goes (warm start, mean over seeds)", loc="left")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
