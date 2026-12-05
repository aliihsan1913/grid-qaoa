# Benchmark v1 (frozen)

Original results produced by `quantum-restore 0.1.0` (`python -m quantum_restore benchmark`).
These files are kept unchanged for reference; `MANIFEST.sha256` lists their checksums
(`sha256sum -c MANIFEST.sha256` inside this folder verifies them).

Known issues of this run, fixed or measured in `docs/benchmark_v2/`:

- QAOA's power-flow count (~50) excludes the QUBO + SA stage it is warm-started from.
- QAOA runtime included an evaluation-only scan of every register state.
- No scenario made the voltage limit binding, so voltage handling was never compared.
- "QUBO + SA" and "QUBO + SA + local search" share one runtime value.
