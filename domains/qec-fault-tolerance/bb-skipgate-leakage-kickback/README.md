# Odd-Overlap Anticommutation, Simultaneous Depth-7 Ancilla Kickback, and Block-Separated Hook Distance in Bivariate-Bicycle qLDPC Leakage Circuits

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157896.svg)](https://doi.org/10.5281/zenodo.25157896)

**Scientific Realm:** Quantum Error Correction & Fault Tolerance (`domains/qec-fault-tolerance/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.25157896`](https://doi.org/10.5281/zenodo.25157896) | `v1.0.0` Record [`10.5281/zenodo.25157897`](https://zenodo.org/records/25157897)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`32` pages, `638` synced macros, `65` references)  
**Ledger Claims:** `CLM-WS02-01` (`PROVEN_ANALYTIC`), `CLM-WS02-02` (`CAVEATED`), `CLM-WS02-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** High-rate quantum low-density parity-check memories pack up to ten times more logical information into the same physical footprint as traditional two-dimensional surface grids, using overlapping six-qubit parity checks called Bivariate-Bicycle codes. On neutral-atom, trapped-ion, and dual-rail photonic processors, however, a physical atom or photon can drop out of the computational register altogether ("leakage"), causing every subsequent two-qubit parity gate touching that missing partner to fail to fire ("skip-gate leakage"). Prior studies assumed either that missing qubits act like ordinary commuting bit flips that leave check rules intact, or analyzed only flat two-dimensional surface grids. Can compact, overlapping quantum parity schedules survive missing-qubit skip-gate dropouts without scrambling the remaining stored quantum message?

**What failed and what worked.** Three intuitive shortcuts broke under rigorous algebraic and circuit testing, revealing a sharper physical architecture in their place:
1. *Why overlapping fast schedules scramble mid-flight checks when one qubit drops out:* In an intact Bivariate-Bicycle memory of girth six, every overlapping pair of complementary bit-type and phase-type parity checks shares **exactly two** data qubits, so their back-action cancels. When a single data qubit leaks, `100%` of its overlapping check pairs lose one of those two handoffs (`3,726 / 3,726` single-skip triples across four benchmark codes), turning commuting checks into incompatible measurements (`18%` to `33%` uncontracted logical failure rate). Worse, in the standard fast 7-step simultaneous gate schedule, a missing data qubit leaves an unpaired direct cross-wire between helper qubits ("ancilla kickback") that randomly scrambles paired "super-checks" (`742 / 2,048 = 36.23%` noiseless flip rate on the kickback-coupled basis, or `18.12%` across all super-checks). Exhaustive enumeration across all `936` valid 7-step schedules proved a strict no-go theorem: **zero** 7-step schedules eliminate this kickback (`9` gate layers is the sharp minimum).
2. *How readout architecture and idle waiting govern when to split the schedule:* Splitting each parity cycle into two non-overlapping half-rounds with mid-cycle helper readout ("Split-12") while contracting broken checks into binary left-nullspace super-checks eliminates ancilla kickback identically (`0 / 4,096` noiseless flips across all four codes and arbitrary multi-qubit dropouts), at the cost of six extra idle steps per round (`8` vs. `2`). Circuit testing uncovered a sharp architectural split: during continuous mid-flight leakage reloading without destructive data readout, Split-12 + Super-Check beats Depth-7 up to an idle-to-gate noise crossover of `1.79 +/- 0.25` (at `3%` leakage), whereas on short two-round windows ending in destructive data readout, a three-slice space-time decoder uses the clean final readout to absorb single-bit Depth-7 kickback flips while saving six idle steps per round.
3. *Why linear-programming shortcuts, naive data-only decoders, and naive gate reorderings inside Split-12 fail:* Continuous linear-programming relaxations of binary parity equations collapse identically to `1.0`; omitting correlated three-qubit helper hook columns from iterative belief-propagation decoding causes `100%` (`36 / 36`) of single mid-round block hooks on the `72`-qubit code to trap post-processing (whereas integer maximum-likelihood decoding achieves `0 / 36` failures); and reusing the 7-step interleaved gate order inside non-interleaved Split-12 drops single-slice hook distance to `5, 6, 6, 8`. Including correlated hook columns, certifying single-coset distances via rational Farkas hitting-set duals (`6 / 6` across all `12` logical sectors of `[[72,12,6]]`), and switching Split-12 to a cycle-avoiding block gate order (`[A1,A2,A3,B3,B1,B2]`) restores two-basis non-interleaved hook distance across all four codes (`5 -> 6`, `6 -> 8`, `6 -> 8`, and `8 -> >= 10`).

**Why it matters.** Quantum hardware architects building neutral-atom or dual-rail parity memories cannot rely on commuting Pauli-replacement simulations, which underestimate uncontracted skip-gate failure by over thirty-fold. Engineers should contract broken checks via binary left-nullspace super-checks, include correlated schedule hook columns in the space-time decoder graph, deploy Split-12 (or pipelined Depth-9 split schedules) with cycle-avoiding block gate orderings `[A1,A2,A3,B3,B1,B2]` during continuous non-destructive mid-flight reloading whenever idle-to-gate noise lies below `1.5`, retain Depth-7 + Super-Check for short destructive readout windows, and certify punctured distances via single-coset rational Farkas duals.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`32` pages, Plain-Language Summary, `3` theorems + `ZX`-isomorphism proposition, `Stim` / `BP-OSD` / `Z3` / `HiGHS` dual-solver benchmarks, and `4` kill-tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and cold referee audit log.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` and exhaustive `GF(2)` / `Stim.Tableau` proofs of universal two-overlap & single-skip odd-overlap anticommutation (`3,726 / 3,726`), `936 / 936` Depth-7 ancilla-kickback no-go vs. Split-12 exact cancellation & Depth-9 optimality, and homogeneous parity LP collapse vs. rational hitting-set Farkas duality.
- `02_solve.py` (`02_solve.json`): Exact `Z3` SMT (`opt-1` `UNSAT`) vs. `SciPy` `HiGHS` MILP distance verification across `[[72,12,6]]`, `[[90,8,10]]`, `[[108,8,10]]`, and `[[144,12,12]]` (`0.0` solver discrepancy) plus `Stim` circuit-level `BP-OSD` memory sweeps.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): Idle-to-gate crossover (`KT1`), continuous mid-flight vs. destructive end-of-line readout windows (`KT2`), correlated hook-column DEM necessity (`36 / 36` data-only `BP-OSD` trap vs. `0 / 36` exact ML, `KT3`), and multi-leakage percolation & short-cycle `[A1,A2,A3,B3,B1,B2]` hook-distance rescue (`KT4`).
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain qec-fault-tolerance
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy` and `GF(2)` algebra, all quantitative outputs come from deterministic dual-solver Python scripts synchronized automatically into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
