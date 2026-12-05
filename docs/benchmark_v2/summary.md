# Benchmark v2

IEEE 33-bus, 9 scenarios, 5 seeds for every randomized solver. Gap = (objective - exhaustive optimum) / optimum. Times are wall-clock on one CPU core and include everything a user would wait for (QAOA: QUBO preparation + Hamiltonian fit + simulation + verification). Evaluation-only scans are excluded.

## Main results

| Solver | mean gap | median gap | worst gap | optimal | AC-feasible | power flows | wall time (mean) |
|---|---|---|---|---|---|---|---|
| Exhaustive | 0.00 % | 0.00 % | 0.00 % | 9/9 | 9/9 | 16,201 | 8.29 s |
| MILP (LinDistFlow) | 0.02 % | 0.00 % | 0.17 % | 6/9 | 9/9 | 1 | 2.52 s |
| QUBO + SA | 4.29 % | 4.58 % | 11.01 % | 7/45 | 45/45 | 586 | 2.55 s |
| QUBO + SA + local search | 0.54 % | 0.00 % | 10.19 % | 32/45 | 45/45 | 718 | 2.61 s |
| QUBO + SA -> QAOA (hybrid) | 1.87 % | 0.45 % | 10.19 % | 15/45 | 45/45 | 641 | 13.67 s |

### Gap by scenario (mean over seeds, %)

| Scenario | Exhaustive | MILP (LinDistFlow) | QUBO + SA | QUBO + SA + local search | QUBO + SA -> QAOA (hybrid) |
|---|---|---|---|---|---|
| no fault @0.9 | 0.00 | 0.00 | 7.25 | 0.26 | 0.93 |
| fault 3 @0.9 | 0.00 | 0.00 | 1.34 | 0.00 | 0.19 |
| fault 7 @0.9 | 0.00 | 0.00 | 4.56 | 0.00 | 3.41 |
| fault 12 @0.9 | 0.00 | 0.00 | 6.54 | 1.56 | 2.70 |
| fault 27 @0.9 | 0.00 | 0.03 | 6.28 | 0.00 | 3.82 |
| fault 3+27 @0.9 | 0.00 | 0.17 | 0.03 | 0.00 | 0.00 |
| no fault @0.935 | 0.00 | 0.00 | 6.61 | 0.32 | 2.69 |
| fault 7 @0.935 | 0.00 | 0.00 | 2.17 | 0.73 | 1.02 |
| fault 27 @0.9375 | 0.00 | 0.00 | 3.82 | 2.04 | 2.04 |

## Exhaustive search cost

| Scenario | combinations checked | radial configurations (AC power flow each) | no AC solution | optimum V_min | time |
|---|---|---|---|---|---|
| no fault @0.9 | 376,992 | 50,751 | 6,149 | 0.9298 | 23.8 s |
| fault 3 @0.9 | 40,920 | 7,629 | 1,125 | 0.9349 | 3.5 s |
| fault 7 @0.9 | 46,376 | 7,203 | 1,120 | 0.9336 | 4.3 s |
| fault 12 @0.9 | 40,920 | 9,219 | 976 | 0.9336 | 4.3 s |
| fault 27 @0.9 | 35,960 | 6,168 | 939 | 0.9350 | 3.3 s |
| fault 3+27 @0.9 | 2,925 | 713 | 129 | 0.9321 | 0.3 s |
| no fault @0.935 | 376,992 | 50,751 | 6,149 | 0.9373 | 27.6 s |
| fault 7 @0.935 | 46,376 | 7,203 | 1,120 | 0.9378 | 3.6 s |
| fault 27 @0.9375 | 35,960 | 6,168 | 939 | 0.9383 | 4.0 s |

## QAOA wall-time breakdown (warm start, mean per scenario)

| Scenario | qubits | QUBO prep | training power flows | Hamiltonian fit | circuit build | sim setup | statevector sim + angle opt. | verification | **total hybrid** | circuit evals | 2-qubit gates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no fault @0.9 | 15 | 2.77 s | 72 ms | 13.7 ms | 0.2 ms | 3.8 ms | 25.75 s | 9 ms | **28.63 s** | 3,200 | 325 |
| fault 3 @0.9 | 12 | 2.45 s | 29 ms | 2.2 ms | 0.2 ms | 0.8 ms | 6.95 s | 8 ms | **9.46 s** | 3,200 | 204 |
| fault 7 @0.9 | 12 | 2.90 s | 23 ms | 2.2 ms | 0.2 ms | 0.7 ms | 7.84 s | 7 ms | **10.79 s** | 3,200 | 204 |
| fault 12 @0.9 | 12 | 2.61 s | 19 ms | 1.6 ms | 0.1 ms | 0.5 ms | 6.82 s | 7 ms | **9.47 s** | 3,200 | 204 |
| fault 27 @0.9 | 12 | 2.28 s | 18 ms | 1.6 ms | 0.1 ms | 0.5 ms | 6.33 s | 8 ms | **8.64 s** | 3,200 | 204 |
| fault 3+27 @0.9 | 9 | 1.82 s | 13 ms | 0.7 ms | 0.1 ms | 0.2 ms | 3.93 s | 8 ms | **5.77 s** | 3,200 | 113 |
| no fault @0.935 | 15 | 2.80 s | 69 ms | 14.4 ms | 0.2 ms | 4.3 ms | 27.26 s | 9 ms | **30.17 s** | 3,200 | 325 |
| fault 7 @0.935 | 12 | 2.64 s | 19 ms | 1.8 ms | 0.2 ms | 0.5 ms | 7.47 s | 9 ms | **10.15 s** | 3,200 | 204 |
| fault 27 @0.9375 | 12 | 2.67 s | 23 ms | 2.0 ms | 0.2 ms | 0.6 ms | 7.21 s | 12 ms | **9.92 s** | 3,200 | 204 |

Statevector simulation is 76 % of the hybrid wall time on average.

## QAOA ablation

Paired design: within one scenario and seed, every arm uses the same register and the same training sample of power flows; arms differ only in how they choose the final 10 *new* states to evaluate. *warm* = register built around the QUBO + SA incumbent; *cold* = 3 random lines per loop. *qaoa* = most measured states of the simulated QAOA; *random* = uniform; *argmin* = exact classical minimum of the same local model. **picks beat training sample** is the method's own contribution.

| Arm | median gap to global opt. | mean gap | AC-feasible | global opt. found | register contains global opt. | register opt. found | picks beat training sample | improved incumbent | worse than incumbent | P(reg. opt) QAOA | P(reg. opt) uniform | stage time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| warm/qaoa | 0.45 % | 1.98 % | 100 % | 33 % | 42 % | 84 % | 44 % | 67 % | 4 % | 0.228 | 0.013 | 11.12 s |
| warm/random | 2.21 % | 3.84 % | 93 % | 24 % | 42 % | 56 % | 18 % | 53 % | 33 % | - | 0.013 | 0.05 s |
| warm/argmin | 0.45 % | 1.91 % | 100 % | 36 % | 42 % | 82 % | 51 % | 64 % | 7 % | - | 0.013 | 0.05 s |
| cold/qaoa | 14.22 % | 465.95 % | 76 % | 0 % | 2 % | 78 % | 22 % | n/a | n/a | 0.034 | 0.016 | 10.94 s |
| cold/random | 14.22 % | 461.65 % | 73 % | 0 % | 2 % | 64 % | 13 % | n/a | n/a | - | 0.016 | 0.05 s |
| cold/argmin | 14.22 % | 447.51 % | 76 % | 0 % | 2 % | 82 % | 22 % | n/a | n/a | - | 0.016 | 0.05 s |

Gap of the QUBO + SA incumbent itself: mean 4.29 %, median 4.58 %. Mean gaps of the cold arms are dominated by voltage-violation penalties (infeasible configurations); the median and the AC-feasible column are more informative.

## Load shedding (outside the gap table)

Scenario fault 7 @0.95: no radial configuration serves all load within the limit (best full-restoration configuration found by exhaustive search: V_min = 0.9413 pu, infeasible). QUBO and QAOA encode no load shedding, so they cannot return a feasible answer. MILP: 270 kW shed, V_min = 0.9503 pu, feasible = True, 52.4 s. Optimality of the shedding solution is not verified (the exhaustive search does not enumerate shedding options).

