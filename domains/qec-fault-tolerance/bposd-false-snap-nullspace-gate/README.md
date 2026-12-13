# Girth-4 vs. Girth-6 BP False-Convergence Thresholds, Self-Stress Nullspace Gating, and Per-Cluster Space-Time DEM Condensation in Bivariate-Bicycle qLDPC Decoders

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157910.svg)](https://doi.org/10.5281/zenodo.25157910)

**Scientific Realm:** Quantum Error Correction & Fault Tolerance (`domains/qec-fault-tolerance/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.25157910`](https://doi.org/10.5281/zenodo.25157910) | `v1.1.0` Record [`10.5281/zenodo.25157911`](https://zenodo.org/records/25157911)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`21` pages, `563` synced macros, `64` references)  
**Ledger Claims:** `CLM-WS01-01` (`PROVEN_ANALYTIC`), `CLM-WS01-02` (`CAVEATED`), `CLM-WS01-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** High-rate quantum memories protect stored quantum information by spreading it across dozens or hundreds of physical qubits linked by overlapping crossword-like parity checks, then running a fast iterative message-passing solver ("belief propagation") to pinpoint which qubits flipped. Normally, engineers only invoke an expensive fallback linear-algebra solver when message passing gets stuck and leaves unresolved parity clues. What happens, however, when message passing converges smoothly to an answer that satisfies **every** parity clue perfectly, yet silently flips the hidden logical message? Can a fast quantum decoder spot these false alarms in advance, or avoid paying a massive cubic-time global matrix-inversion penalty on every single decoding cycle?

**What failed and what worked.** Testing both the exact message-passing mathematics and a full multi-round circuit simulator revealed why two intuitive shortcuts fail and what algebraic mechanism replaces them:
1. *Why tiny 4-step feedback loops trigger single-error false alarms, whereas Bivariate-Bicycle layouts stay immune below half-distance:* In codes containing tiny 4-step feedback loops (4-cycles), a single qubit flip around a central hub creates an echo chamber. Below a sharp golden-ratio noise tipping point of `10.69%`, one parallel `product_sum` sweep over-amplifies those echoes on the 7-qubit Steane code and snaps onto a weight-4 decoy satisfying every parity clue while corrupting the logical bit (`CLM-WS01-RET-01` permanently retracted the initial belief that similar sub-half-distance snaps occur on girth-6 Bivariate-Bicycle memories). Proving an exact 2D frequency-space trace identity (`24n + 4C_4`) shows Bivariate-Bicycle memories have zero 4-cycles, yielding **zero** false alarms across `23,049` exhaustive weight-1 and weight-2 faults plus `7,000` stratified errors strictly below half the code distance (`0 / 30,049`). False zero-residual alarms emerge strictly at weight $w \ge d/2$ or when speculative parallel BP races multiple perturbed lanes and blindly trusts the first lane with zero residual.
2. *Why an early fixed-size global repair patch broke on multi-round circuits (and how island decomposition fixed it):* Trying to guard multi-round space-time detector circuits (`7,308` to `16,164` fault columns across `3` to `6` rounds) with one monolithic `40`-column submatrix overflowed solvability on `4.5%`--`94.0%` of shots (`CLM-WS01-RET-01`). Decomposing active checks and uncertain variables into **check-disjoint islands** and expanding each island locally until solvable eliminated unsolvable shots identically (**`0.0%`** across all `10 / 10` `(R, p_phys)` circuit regimes and `350` extra benchmark shots), cut cubic matrix-inversion work below `7.04e-6` of always-on global `OSD-0` (`> 100,000x` reduction), and trimmed moderate-noise logical errors (`0.080` vs. `0.090` at `R = 6, p = 0.003`).
3. *How a local self-stress nullspace test spots silent decoys:* Proving an exact `2^{nu(C)}` bijection shows an island can hide a silent parity-preserving decoy if and only if its local nullity `nu(C) = |C| - rank_GF2(H[M(C), C])` is positive. Gating compact local coset search strictly on non-empty nullspace islands matched exact global `Z3 == HiGHS` minimum-weight optimization (`0` solver discrepancies) on **`329 / 330` (`99.70%`)** of certified instances, while locating half-distance equal-weight logical ties (`12 / 40`) and the high-noise giant-cluster percolation wall (`7.61%`--`8.49%`).

**Why it matters.** Decoder designers do not need to run always-on cubic-time global matrix elimination to guard girth-6 Bivariate-Bicycle memories against single- or double-qubit false alarms. However, systems running speculative parallel belief propagation or moderate-noise circuit decoders should replace fixed global column caps with check-disjoint island decomposition gated strictly on positive local nullspace dimension below the `7.61%`--`8.49%` percolation threshold.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`21` pages, Plain-Language Summary, `3` theorems, `330` `Z3 == HiGHS` dual-certified syndromes, `5`-baseline code-capacity and multi-round `Stim` DEM benchmarks, and `4` kill-tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and cold referee audit log.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy`, `50`-digit `mpmath`, and live `ldpc` verification of the golden-ratio Steane false-snap threshold (`p_crit = 0.10692431`), 2D Fourier `24n + 4C_4` trace law (`1,728`, `3,456`, `6,912`), girth-6 `minimum_sum` `1,394 / 1,394` pair stability, `2^nu(C)` nullspace bijection (`400` trials), and row-closed check-disjoint factorization (`200` systems).
- `02_solve.py` (`02_solve.json`): Exact `Z3` SMT (`opt - 1` `UNSAT`) == `SciPy` `HiGHS` MILP certification across `8` CSS distances and `290` initial syndromes + `5`-baseline code-capacity and Stage 2D `R=3` `Stim` DEM runs.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): `KT1` exhaustive/stratified sub-$d/2$ census (`0 / 30,049`), `KT2` `10`-cell `R in {3, 6}` `Stim` DEM rescue (`0.0%` vs. `4.5%`--`94.0%`), `KT3` `40`-instance half-distance tie audit (`329 / 330`), and `KT4` `[[72,12,6]]`..`[[288,12,18]]` cluster percolation wall (`p_perc* = 0.0761`--`0.0849`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain qec-fault-tolerance
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini / Claude models (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy`, all quantitative outputs come from deterministic `Z3` / `HiGHS` / `Stim` / `ldpc` Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
