# Stream Charter: ws_02_bb_skipgate_leakage_hook_architecture

**Title:** Odd-Overlap Anticommutation, Simultaneous Depth-7 Ancilla Kickback, and Block-Separated Hook Distance in Bivariate-Bicycle qLDPC Leakage Circuits
**Graduated:** 2026-12-08
**Status:** verified (Cold `referee-critic` audit PASS: `0 P0, 0 P1`; staged for Control Tower ledger promotion)

## 1. Core Hypothesis
On bivariate-bicycle (BB) qLDPC codes with weight-3 distinct-monomial polynomial blocks and pairwise-distinct product monomials $\{A_r B_s\}$ (where every non-disjoint X/Z stabilizer pair shares exactly two data qubits), deterministic hardware skip-gate cancellation on a single leaked data qubit induces 100% odd-overlap X/Z check anticommutation and, inside simultaneous depth-7 interleaved CNOT schedules, leaves an unpaired rank-1 effective ancilla-to-ancilla Clifford kickback coupling $K_{\text{depth7}}(D_L, D_R) \equiv A_2 D_L B + B D_R A_2 \pmod 2$ that randomizes super-checks (L-skips randomizing X-superchecks; R-skips randomizing Z-superchecks, with 0 of 936 valid translation-invariant depth-7 schedules immune and sharp minimum kickback-free single-ancilla Tanner-graph CNOT depth $T^* = 9$ across arbitrary single-ancilla schedules without mid-cycle reset); whereas combining non-interleaved split CSS syndrome scheduling with `GF(2)` left-nullspace super-check contraction $R_{\text{sc}} = \ker(H[:, E_{\text{skip}}]^T)$, hook-aware circuit Detector Error Model decoding, and cycle-avoiding block-separated CNOT ordering `[A1,A2,A3,B3,B1,B2]` restores exact zero-flip super-check determinism (outperforming Simultaneous Depth-7 in non-destructive in-flight LRU memory below an interpolated Monte Carlo idle-to-gate crossover $\alpha_{\text{idle}}^* = 1.7857 \pm 0.2500$ at $p_{\text{skip}} = 0.030$, while 3-slice space-time decoding with destructive end-of-line readout absorbs rank-1 [weight 1 or 2 in RREF super-check coordinates] kickback as measurement slack) and, once Split-12 removes intact Simultaneous Depth-7's concurrent cross-basis hook self-flagging ($d_{\text{circ}} = 6$ on intact simultaneous `[[72,12,6]]`), prevents the non-interleaved hook-distance drop of reusing Table 2's interleaved orderings inside Split-12 ($\min(d_{X,\text{hook}}, d_{Z,\text{hook}}) \in \{5, 6, 6, 8\}$), restoring $d_{X,\text{hook}} = d_{Z,\text{hook}} = 6 = d$ on `[[72,12,6]]` and $d - 2 \in \{8, 8, \ge 10\}$ on `[[90,8,10]]`, `[[108,8,10]]`, `[[144,12,12]]`, certified across `GF(2)`-linear check-DFS, Bloom-free full-matrix `GF(2)` DFS, 72-bit Flat Bidirectional MITM, `HiGHS` MILP, `Z3` SMT, and single-coset dual hitting-set rational Farkas certificates.

## 2. Prior-Art Triage (arXiv / OpenAlex / Textbooks)
- Stace, Barrett & Doherty, Phys. Rev. Lett. 102, 200501 (2009), arXiv:0904.3556; Barrett & Stace, Phys. Rev. Lett. 105, 200502 (2010), arXiv:1005.2456; Auger, Anwar, Gimeno-Segovia, Stace & Barrett, Phys. Rev. A 96, 042316 (2017), arXiv:1706.04912 (foundational CSS qubit-loss super-check gauge contraction via $\mathbb{F}_2$ left-nullspace projection on 2D topological codes; no simultaneous depth-7 BB ancilla-kickback or group-ring hook analysis)
- Bravyi, Cross, Gambetta, Maslov, Rall & Yoder, Nature 627, 778 (2024), arXiv:2308.07915 (depth-7 BB syndrome circuit and 936 valid intact schedules under standard Pauli noise; no skip-gate leakage or ancilla-kickback analysis)
- Chang, Singh, Claes, Sahay, Teoh & Puri, PRX Quantum 6 (2025), arXiv:2408.00842 (imperfect erasure checks modeled via commuting stochastic Pauli-replacement noise on 2D surface codes)
- Pavlovich, Rojkov, Wang & Puri (2026), arXiv:2607.29443 (deterministic skip-gate cancelled-CNOT leakage and walking/moonwalking hook schedules with end-of-line three-state readout strictly on 2D surface codes)
- Westerheim, Sahay & Puri (2026), arXiv:2609.10666 (walking honeycomb Floquet circuits under skip-gate leakage)
- Bi, Astrakhantsev, Smith, Pavlovich, Li & Puri (2026), arXiv:2611.28219 (SWAP-based vs foliated 2D surface codes under skip-gate leakage)

## 3. Explicit Kill-Tests (Attempts to Falsify)
- KT1: Multi-leakage percolation & GF(2) super-check rank-loss scaling across m = 1..8 simultaneous leaked data qubits on [[72,12,6]], [[90,8,10]], [[108,8,10]], and [[144,12,12]] BB codes (testing exact erasure fault-distance erosion d_eff(E_skip) and super-check gauge contraction breakdown when leaked sets hit logical/stabilizer supports).
- KT2: Multi-round noisy Stim circuit-level comparison (Split-12 depth idle/decoherence penalty vs Simultaneous Depth-7 ancilla-kickback corruption across X-memory and Z-memory, sweeping physical gate/idle error p and skip-gate leakage fraction p_skip with hook-aware BP-OSD decoding).
- KT3: Non-interleaved (Split-12 / single-slice) unflagged ancilla hook-orientation census across [[72,12,6]], [[90,8,10]], [[108,8,10]], and [[144,12,12]] schedules (exact GF(2)-linear Check-MITM vs Bloom-free Static-Row DFS vs Flat Bidirectional MITM vs HiGHS MILP vs Z3 Boolean SMT fault-distance verification comparing Table 2's interleaved X/Z gate orderings inside Split-12 against block-separated [A1,A2,A3,B1,B2,B3], cycle-avoiding [A1,A2,A3,B3,B1,B2], cyclic permutations, and 2-round Simultaneous Depth-7 space-time self-flagging on [[72,12,6]]).
- KT4: Homogeneous GF(2) parity LP Farkas collapse vs dual-codeword hitting-set rational Farkas LP certificate convergence across single- and multi-erasure punctured BB codes (exact fractions.Fraction dual feasibility verification with zero tolerance slack).

## 4. Verification & Domain-of-Validity Contract
- [x] Analytical derivation + dimensional / limiting-case checks
- [x] Un-clamped conservation / Ward / Bianchi / Gauss residuals logged in `results.json`
- [x] Independent dual-solver or high-precision oracle cross-check
- [x] Matched negative control (if attributing an effect to a specific mechanism)
- [x] EFT / UV / truncation boundaries disclosed explicitly
- [x] Cold `referee-critic` audit passed (0 P0, 0 P1)
- [x] Claims promoted to `ledger/claims.json` (`CLM-WS02-01` `PROVEN_ANALYTIC`, `CLM-WS02-02` `CAVEATED`, preserving `CLM-WS02-RET-01` `RETRACTED`)
