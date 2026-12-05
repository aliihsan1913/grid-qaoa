| Solver | mean gap to optimum | worst gap | optimal hits | power flows (mean) | runtime (mean) |
|---|---|---|---|---|---|
| Exhaustive | 0.00 % | 0.00 % | 6/6 | 13,614 | 6.65 s |
| MILP (LinDistFlow) | 0.03 % | 0.17 % | 3/6 | 1 | 1.56 s |
| QUBO + SA | 4.33 % | 7.25 % | 5/30 | 574 | 2.34 s |
| QUBO + SA + local search | 0.30 % | 1.56 % | 25/30 | 711 | 2.34 s |
| QAOA (reduced register) | 0.54 % | 2.59 % | 4/6 | 50 | 8.87 s |

| Scenario | qubits | feasible states | P(opt) QAOA | P(opt) random | amplification | surrogate Spearman ρ | best of register found |
|---|---|---|---|---|---|---|---|
| normal | 15 | 243 | 0.966 | 0.004 | 235x | 0.97 | yes |
| fault 3 | 12 | 81 | 0.960 | 0.012 | 78x | 0.99 | yes |
| fault 7 | 12 | 81 | 0.063 | 0.012 | 5x | 0.17 | yes |
| fault 12 | 12 | 81 | 0.001 | 0.012 | 0x | 0.91 | no |
| fault 27 | 12 | 81 | 0.966 | 0.012 | 78x | 0.99 | yes |
| fault 3+27 | 9 | 27 | 0.975 | 0.037 | 26x | 1.00 | yes |
