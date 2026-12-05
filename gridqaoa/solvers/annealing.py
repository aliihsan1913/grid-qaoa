"""Simulated annealing sampler for QUBO problems (numpy, single-spin-flip Metropolis).

Stands in for a quantum annealer: same input (a QUBO matrix), same output (low-energy
bitstrings). All reads run in parallel as a batch.
"""
from __future__ import annotations

import numpy as np


def sample(qubo, num_reads: int = 64, sweeps: int = 300, t_hot: float | None = None,
           t_cold: float | None = None, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    Q = qubo.Q
    n = Q.shape[0]
    S = Q + Q.T - np.diag(np.diag(Q))          # symmetric couplings, diag = linear terms
    diag = np.diag(Q)
    off = S - np.diag(np.diag(S))
    scale = np.abs(off).max() + np.abs(diag).max()
    t_hot = t_hot or scale
    t_cold = t_cold or scale * 1e-3
    temps = np.geomspace(t_hot, t_cold, sweeps)

    y = (rng.random((num_reads, n)) < qubo.k / n).astype(float)
    field = y @ off                              # local field from neighbours
    for T in temps:
        for i in rng.permutation(n):
            # energy change of flipping bit i
            dE = (1 - 2 * y[:, i]) * (diag[i] + field[:, i])
            accept = (dE <= 0) | (rng.random(num_reads) < np.exp(-np.clip(dE, 0, None) / T))
            if accept.any():
                delta = np.where(accept, 1 - 2 * y[:, i], 0.0)
                y[:, i] += delta
                field += delta[:, None] * off[i][None, :]
    e = qubo.energy(y)
    order = np.argsort(e)
    return y[order]
