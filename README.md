# GridQAOA

**Testing QAOA on fault restoration in a power distribution grid**

GridQAOA is a Python project that explores how well QAOA (the Quantum Approximate
Optimization Algorithm) performs on a real engineering problem: when a line fails in a
distribution grid, which switches should be opened and closed to restore power in the
best possible way?

I formulated the problem as a QUBO, ran QAOA on a custom noiseless statevector simulator
built for this project, and compared the results with classical methods.
**No real quantum hardware was used.**

**Short answer:** QAOA clearly outperformed random search, but at this problem size it did
no better than solving the same model classically. The quality of the final result was
largely determined by the classical starting solution given to QAOA.

![Fault on line 7 and the restoration plan](docs/demo/restoration.png)
*Line 7 fails and 11 buses lose power. The switching plan restores the entire load.*

## Why this project?

There is a lot of talk about quantum computers helping with optimization problems, but
most examples are small, artificial problems. I wanted to see how QAOA behaves when it
faces a real engineering problem.

I chose a power distribution grid for four reasons:

- **The problem fits QAOA.** Every switch is either open or closed. These yes/no
  decisions are exactly the kind of structure QUBO and QAOA work with.
- **It has real constraints.** The grid must stay radial and voltages must not drop below
  a limit. These are the difficulties toy examples lack, and they really test the algorithm.
- **Results can be checked against the exact answer.** The IEEE 33-bus test feeder is
  small enough to try every possibility and find the true optimum, so I can measure how
  good QAOA is instead of guessing.
- **It is my field.** As an electrical and electronics engineering student, I understand
  the physical side of the problem as well.

## How it works

The project solves a fault scenario step by step:

1. **Grid and physics.** The IEEE 33-bus test feeder is modeled with a custom AC power
   flow solver. Whatever method is used, every solution is finally checked with it.
2. **Formulating a QUBO.** There is one variable per switch: 1 means the line is open.
   The switching cost can be written into the QUBO directly. Grid losses cannot, so they
   are learned from power flow results (regression).
3. **Reducing the problem.** The full problem has about 35 variables, more than a
   statevector simulator can handle. So I pick 3 candidate lines from each independent
   loop of the grid, which gives a 9–15 qubit problem. With a **warm start**, one of the
   candidates comes from a solution found by a classical method (QUBO + simulated annealing).
4. **The QAOA circuit.** The circuit starts in a W state and uses an **XY mixer**.
   Together they guarantee that the rule "exactly one open line per loop" is never broken.
   The circuit angles are tuned by a classical optimizer, which is what makes QAOA hybrid.
5. **Custom simulator.** The circuit runs on a statevector simulator built with NumPy for this project.
   A test checks that the simulator gives exactly the same result as the circuit's gate list.
6. **Verification.** The most frequently measured results are made radial and checked
   with the AC power flow. The best one is kept.

I compared QAOA with three classical methods:

- **Exhaustive search:** tries every radial configuration (50,751 for the intact grid)
  and gives the true optimum for each scenario.
- **MILP:** classical optimization on a linearized model of the problem.
- **QUBO + simulated annealing:** solves the same QUBO model as QAOA, classically.

## Technologies and algorithms

**Technologies**
- **Python 3.10+**
- **NumPy:** statevector simulator and power flow
- **SciPy:** optimization of the QAOA angles (COBYLA)
- **NetworkX:** grid modeled as a graph, loop detection
- **PuLP + HiGHS / CBC:** building and solving the MILP model
- **pandas and Matplotlib:** result tables and figures
- **pytest:** 22 tests
- **pandapower:** used only in the tests, to validate the project's power flow solver

**Algorithms**
- **Quantum:** QAOA (XY mixer, W-state initialization), QUBO formulation
- **Classical optimization:** MILP (LinDistFlow), simulated annealing,
  local search (branch exchange), exhaustive search
- **Power systems:** AC power flow (BIBC method), radiality checks (Kruskal, union-find)

## Results

I ran every method on 9 fault scenarios and repeated the randomized methods 5 times per
scenario. "Gap" shows how much worse a solution is than the true optimum.

| Method | Mean gap | Optimum found | Mean time |
|---|---|---|---|
| Exhaustive search | 0% | 9/9 | 8.3 s |
| MILP | 0.02% | 6/9 | 2.5 s |
| QUBO + simulated annealing | 4.29% | 7/45 | 2.6 s |
| QUBO + SA + local search | 0.54% | 32/45 | 2.6 s |
| QUBO + SA → QAOA | 1.87% | 15/45 | 13.7 s |

**Findings**

- **The classical MILP gave the best results.** It was never more than 0.2% away from
  the optimum.
- **QAOA clearly beat random selection, but not a classical solution of the same model.**
  I compared QAOA with two alternatives under the same conditions. Against classically
  scanning the same model, it found the same result in 38 of 45 runs, a better one in 3
  and a worse one in 4. Against random selection, it was better in 15 runs, equal in 29
  and worse in 1.
- **The warm start was what really decided the outcome.** Problems built around a
  classical solution contained the true optimum in 42% of runs; randomly built ones in
  only 2%. As a result, QAOA's solutions from a random start ended up much further from
  the optimum: a median gap of 14.2% instead of 0.45%.
- **QAOA's runtime is not a hardware measurement.** Most of the 13.7 seconds is spent
  simulating the quantum circuit on a classical computer. It says nothing about how long
  QAOA would take on a real quantum computer.

![QAOA ablation](docs/benchmark_v2/ablation.png)

All tables and raw data: [`docs/benchmark_v2/`](docs/benchmark_v2/)

## Limitations

- **No real quantum hardware was used.** All QAOA results come from a noiseless
  simulator. A real device adds noise and gate errors, so results would be worse there.
- **QAOA does not solve the full problem.** It works on a reduced 9–15 qubit part of it,
  so its result depends on how that part is chosen.
- **QAOA's cost function is an approximate model.** It is not the physics itself but a
  model learned from power flow results. When the model is wrong, QAOA is wrong too.
- **The results are not a general verdict.** The findings hold for this grid, these qubit
  counts and this experimental setup. Larger problems and real hardware were not tested.
- **A single, simplified test grid was used.** It is a balanced, single-phase equivalent
  model, with no distributed generation and no line current limits.
- **Only the MILP can shed load.** When it is impossible to supply all loads, QUBO and
  QAOA cannot produce a valid solution.

## How it was built

I developed this project with AI assistance. Most of the code was written together
with Claude (Anthropic).

I set the direction of the project: I chose the problem and questioned the results.
In the first results QAOA looked very successful. I asked whether those results came
from real hardware or a simulator, whether the methods were compared under the same
constraints, and what QAOA itself actually contributed. The experiment comparing warm
and cold starts and the runtime measurements were added after these questions. The
results in the Findings section are the outcome of that process.

## References

- M. E. Baran, F. F. Wu, *Network reconfiguration in distribution systems for loss
  reduction and load balancing*, IEEE Trans. Power Delivery, 1989. (IEEE 33-bus feeder)
- J.-H. Teng, *A direct approach for distribution system load flow solutions*,
  IEEE Trans. Power Delivery, 2003. (power flow method)
- S. Civanlar et al., *Distribution feeder reconfiguration for loss reduction*,
  IEEE Trans. Power Delivery, 1988. (branch exchange local search)
- E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*,
  arXiv:1411.4028, 2014. (QAOA)
- S. Hadfield et al., *From the Quantum Approximate Optimization Algorithm to a Quantum
  Alternating Operator Ansatz*, Algorithms, 2019. (XY mixer)
