# Stream Charter: ws_04_two_tier_shor_vs_qldpc_regev

**Title:** Hot-vs.-Cold Physical Footprint Partitioning, Magic-State Factory Congestion, and the RSA-2048--32768 Space-Time Phase Diagram Between Single-Shot Shor and qLDPC Streaming Regev
**Graduated:** 2026-12-08
**Status:** verified

## 1. Core Hypothesis
In fault-tolerant quantum cryptanalysis under physical hardware capacity caps Q_max and heterogeneous two-tier physical QEC memory hierarchies (where passive cold yoked/qLDPC storage has physical qubit overhead alpha_cold(d) << active hot routing/arithmetic patch overhead alpha_hot(d)), optimizing unweighted logical space-time Q_logical * T_gates causes wide-workspace circuits to burst physical capacity ceilings, while discrete integer physical-qubit partitioning Q_cold + Q_hot + N_fact * Q_fact(d) <= Q_max with Bandwidth-Delay-Product (BDP) magic-state factory headroom carve-out establishes exact phase boundaries showing single-shot windowed/RNS Shor dominates multi-run Streaming Regev (both O(n^2)-Toffoli Luo-4n and unit-constant subquadratic-multiplier variants) in physical qubit-hours across RSA-2048..32768 under both surface-code and bivariate-bicycle qLDPC memory architectures, and restricts Ragavan-Vaikuntanathan corrupted-shot lattice post-processing to at most a single odd code-distance reduction step before exponential run-failure collapse.

## 2. Prior-Art Triage (arXiv / OpenAlex / Textbooks)
- Gidney (2025), arXiv:2505.15917 (897,864-physical-qubit RSA-2048 layout combining yoked surface-code cold storage and magic-state cultivation+CCZ factories; single fixed design point without Regev comparison or Q_max phase optimization)
- Regev, J. ACM (2024/2025), arXiv:2308.06572 (asymptotic O(n^{3/2})-gate multidimensional quantum factoring) & Ragavan-Vaikuntanathan, CRYPTO 2024, arXiv:2310.00899 (space-efficient & corrupted-shot lattice post-processing)
- Van Kirk & Gidney (2026), arXiv:2610.06733 (Streaming Regev logical 4n and 19n/3 bounds via Fibonacci-IQPE and Luo in-place multiplication; strictly logical resource counts without physical QEC or factory allocation)
- Rolling-ANF & RNS sub-billion-Toffoli Shor circuits (2026), arXiv:2611.31158 & arXiv:2611.08907 (logical Pareto optimization without two-tier hot/cold physical footprint constraints)
- Coherent QFT rotation-noise thresholds & machine-checked MAXDEPTH Grover constant-factor squaring (2026), arXiv:2609.24316 & arXiv:2611.41529
- Foundational & hardware baselines: Shor (1994/1997); Zalka (1999); Ekera-Hastad (2017) & Ekera (2020); Litinski (2019), arXiv:1905.06903; Gidney-Ekera (2021), arXiv:1905.09749; Chevignard-Fouque-Schrottenloher (EUROCRYPT 2024); Bravyi et al. (Nature 2024), arXiv:2308.07915 & Cross et al. (2024), arXiv:2407.18393 (BB-qLDPC & surgery bridges); Gidney et al. (Nat. Commun. 2025), arXiv:2312.04522 (yoked surface codes) & arXiv:2409.17595 (magic-state cultivation)

## 3. Explicit Kill-Tests (Attempts to Falsify)
- KT1: Multi-architecture hot/cold physical density-ratio & factory-overhead sweep (varying alpha_hot / alpha_cold in [1.0, 15.0], magic-state cultivation vs two-level 15-to-1 distillation factory footprints, and code cycle times across planar surface codes, yoked surface codes, and [[144,12,12]] / [[288,12,18]] BB-qLDPC memory modules) to test whether any realistic QEC/factory regime allows Streaming Regev to cross below single-shot Shor in physical qubit-hours or minimum feasible Q_max.
- KT2: Ragavan-Vaikuntanathan corrupted-shot lattice post-processing & Fibonacci-IQPE run-count optimization (sweeping tolerated corrupted-run fraction eta in [0.05, 0.45], BKZ classical post-processing cost, and physical gate error p_phys in [10^-4, 2*10^-3]) to test whether tuning (R_runs, eta, d) unlocks >= 2 odd distance-step drops without catastrophic batch survival collapse.
- KT3: Asymptotic-to-concrete crossover & subquadratic multiplier constant sensitivity (sweeping RSA bit-length n from 1,024 up to extreme theoretical scales 2^16..2^24 and subquadratic Toffoli constant c_mult in [0.25, 10.0]) to locate the exact finite-size crossover n*(c_mult, p_phys) where Regev's O(n^{3/2}) / O(n^{1/2 + log2 3}) scaling finally overtakes single-run O(n^2 log n) / subquadratic Shor, verifying why n* lies orders of magnitude beyond cryptographic key sizes.
- KT4: NIST MAXDEPTH (2^40, 2^64, 2^96) depth-capped parallel Grover / AES & SHA-256 symmetric search + fault-tolerant factory-throttled RSA factoring under coherent QFT rotation noise (arXiv:2609.24316) and finite factory buffer congestion (cross-checking Z3 SMT Optimize + formal opt-1 UNSAT proofs against SciPy HiGHS MILP and 55-digit mpmath negative-binomial / incomplete-beta survival oracles).

## 4. Verification & Domain-of-Validity Contract
- [x] Analytical derivation + dimensional / limiting-case checks (`01_derive.py` -> `01_derive.json`: Theorems 1--3 proved symbolically in `SymPy` and verified in `55`-digit `mpmath` & exact `fractions.Fraction`)
- [x] Un-clamped conservation / Ward / Bianchi / Gauss residuals logged in `results.json` (`0.0` across all 7 symbolic, baseline-tally, and Lean-kernel invariants)
- [x] Independent dual-solver or high-precision oracle cross-check (`243 / 243` discrete instances cross-checked over all consecutive integers $N_{\text{fact}} \in \{1,\dots,128\}$ between `Z3` `SMT` with `opt - 1` `UNSAT` proof and `SciPy HiGHS` `MILP` at `0` discrepancy; `1.12e-55` `mpmath.betainc` vs. `Fraction` max diff)
- [x] Matched negative control (`MC1` Two-Tier Footprint Inversion, `MC2` `BDP` Factory Carve-Out vs. $N_{\text{fact}}=1$ Starvation, `MC3` `RNS` Shor vs. Streaming Regev across `SC` & `BB-qLDPC`, `MC4` Cultivation vs. `15-to-1` Distillation)
- [x] EFT / UV / truncation boundaries disclosed explicitly (`domain_of_validity` in `results.json` and Section 5 of `REPORT.md`)
- [x] Cold `referee-critic` audit passed (0 P0, 0 P1; Round 4 `c93a71d5-d2e4-4811-92d4-07dff91e3bdf` `PASS`)
- [x] Claims promoted to `ledger/claims.json` (`CLM-WS04-01` `PROVEN_ANALYTIC`, `CLM-WS04-02` `CAVEATED`, preserving `CLM-WS04-RET-01` `RETRACTED`)
