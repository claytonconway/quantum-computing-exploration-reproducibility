# Two-Tier Physical Footprint Inversion, Magic-State Factory Carve-Out, and the RSA-2048--32768 Space-Time Phase Diagram Between Single-Shot Shor and qLDPC Streaming Regev

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157879.svg)](https://doi.org/10.5281/zenodo.25157879)

**Scientific Realm:** Post-Quantum Cryptography & Fault-Tolerant Quantum Cryptanalysis (`domains/pqc-quantum-cryptanalysis/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.25157879`](https://doi.org/10.5281/zenodo.25157879) | `v1.0.0` Record [`10.5281/zenodo.25157880`](https://zenodo.org/records/25157880)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`31` pages, `880` synced macros, `69` references)  
**Ledger Claims:** `CLM-WS04-01` (`PROVEN_ANALYTIC`), `CLM-WS04-02` (`CAVEATED`), `CLM-WS04-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Future error-corrected quantum computers threaten public-key locks built on multiplying large secret prime numbers (such as RSA), while forcing symmetric encryption ciphers and digital-signature hash functions (such as AES-128, AES-256, and SHA-256) to withstand massively parallel quantum brute-force guessing. Recently, two theoretical shortcuts promised steep drops in quantum factoring work: multi-dimensional streamed factoring (breaking one large factoring calculation into roughly fifty shorter quantum runs) and wide-scratchpad single-campaign compilers (splitting giant whole-number arithmetic into thousands of small remainders and holding dozens on an active scratchpad at once to push logical gates below one billion). However, algorithm papers routinely score circuits by multiplying abstract logical qubits by logical gates as if every memory slot on a quantum chip costs the same physical space and as if fuel-state factories occupy zero chip area. Real fault-tolerant hardware behaves like a dense cold warehouse bolted to an active commercial kitchen: cold archival storage packs logical bits over three times more densely than active hot workbenches surrounded by routing corridors, and fuel-state factories compete directly for chip area. Once two-tier memory densities and factory bottlenecks are enforced across every integer factory count, do wide-scratchpad compilers or multi-run streamed factoring actually beat compact single-campaign factoring?

**What failed and what worked.** Solving `243` discrete hardware-allocation problems (`231` full distance-and-factory optimizations across consecutive integer factory counts `1..128`, plus `12` fixed-distance parallel-search checks) across two independent exact solvers (`Z3` SMT and `HiGHS` MILP, `0` disagreements) overturned three logical-level assumptions and established three closed-form physical design laws:
1. *Why shrinking abstract logical space-times-gates can burst a real quantum chip:* Moving from Craig Gidney's 2025 cold-shelf RSA-2048 layout (`897,864` published physical qubits; `849,192` minimum feasible physical qubits, `SAT` under a `1,000,000`-qubit cap) to a 2026 sub-billion-gate batched circuit cuts unweighted logical space-times-gates by `73.6%`--`74.0%`, yet inflates minimum physical chip size to `1,726,848`--`1,928,064` physical qubits (`UNSAT`). Even more starkly, a `2,199`-logical-qubit layout that keeps more data on cold shelves requires **fewer** physical qubits (`1,471,104`) than a hotter `2,050`-logical-qubit layout (`1,500,672` physical qubits). Theorem 1 gives the exact rational interval for Two-Tier Physical Footprint Inversion.
2. *Why starving fuel-state factories backfires twice, and why multi-run streamed factoring loses across all cryptographic key sizes:* Carving out dedicated chip space up to the exact distance-invariant pipeline saturation knee (`38` compact magic-state cultivation factories for batched RSA-2048) speeds physical qubit-hours `38.6-fold` (`39.6-fold` under fixed cold shelves) over `1`-factory starvation (which stalls stored qubits so long that 5-shot survival at distance `23` collapses to `3.58%`). Even when multi-run streamed factoring is granted optimal factory carve-out, `10x`--`14x` denser bicycle parity memories, and an idealized unit-constant Karatsuba multiplier using `4.05x` fewer gates per run than a 5-shot single-campaign run set, streamed factoring still demands `12.66M`--`17.30M` surface-code qubits and costs **`180x` to `1,328x` more physical qubit-hours** across RSA-2048--32768 (`9,321x` to `239,264x` more with its quadratic in-place multiplier, delaying crossover past `0.98`--`120` billion bits against fixed-batch RNS and `infinity` against scaled-batch Shor).
3. *Why classical corrupted-run filtering hits a one-step wall, while depth-capped symmetric search remains vastly costlier:* Because sub-threshold logical error rates drop exponentially with code distance, incomplete-beta hazard scaling proves that corrupted-shot lattice filtering saves at most **one** net odd distance step (`14.8%` RSA-2048 qubits while expanding classical dual-lattice dimension `95 -> 119`, `3.08x` LLL work, and raising quantum qubit-hours `+11.5%`) before a second step sends per-run failure to `79.9%`. Under `MAXDEPTH = 2^64`, parallel instance squaring demands `2^{50.24}` physical surface-code qubits (`10^{22.69}` qubit-years) for AES-128 and `2^{207.73}` physical qubits (`10^{68.30}` qubit-years) for cycle-capped SHA-256.

**Why it matters.** Quantum circuit compilers and post-quantum security standards should replace unweighted logical space-time with **tier-weighted physical footprint and pipeline-matched factory space-time**. Across all practical RSA key lengths (`1,024` to `32,768` bits), single-campaign residue-number-system Shor factoring paired with cold storage and magic-state cultivation is overwhelmingly the governing physical quantum threat, while AES-128, AES-256, and SHA-256 retain immense physical hardware margins under realistic sequential depth caps.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`31` pages, Plain-Language Summary, `3` theorems, `243/243` `Z3 == HiGHS` phase atlas, RSA-1024--32768 scaling tables, and `4` kill-tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and cold referee audit log.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` and `55`-digit `mpmath` / exact `Fraction` proofs of Two-Tier Physical Footprint Inversion, Kleinrock bandwidth-delay-product (`BDP`) factory carve-out & dwell-time decoherence coupling, and regularized incomplete-beta corrupted-shot step ceilings + `MAXDEPTH` physical $d^4 / n_{\mathrm{fact}}^2$ scaling.
- `02_solve.py` (`02_solve.json`): Exact `Z3` SMT (`opt-1` `UNSAT`) vs. `SciPy` `HiGHS` MILP discrete hardware allocations across `N_fact in {1..128}` and `d in {5..57}` (`231` factoring instances, `0` discrepancies) across `yoked_surface` and `bb_qldpc` across RSA-1024--32768.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Tier-ratio & distillation sensitivity (`64` dual-solver runs, `0 / 64` Regev wins, `KT1`), `36`-cell corrupted-shot `RV24` lattice cliff (`<= 1` net step, `KT2`), serial-floor tilt & exact bisection $n^*$ crossovers (`KT3`), and QFT synthesis / coherent CRT margin / `12` dual-verified `MAXDEPTH` AES & SHA-256 walls (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain pqc-quantum-cryptanalysis
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy` and `55`-digit `mpmath`, all discrete hardware allocations are dual-verified across `Z3` SMT and `SciPy` `HiGHS` MILP and synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
