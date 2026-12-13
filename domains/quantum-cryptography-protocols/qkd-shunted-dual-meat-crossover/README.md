# Exposing-Cone Boundary-Shunted Fenchel-Lagrangian Dual Certification, Ambient-Dimension Invariance, and Correlated-Source MEAT Crossovers in Imperfect-Device QKD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157956.svg)](https://doi.org/10.5281/zenodo.25157956)

**Scientific Realm:** Quantum Cryptographic Protocols (`domains/quantum-cryptography-protocols/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.25157956`](https://doi.org/10.5281/zenodo.25157956) | `v1.1.0` Record [`10.5281/zenodo.25157957`](https://zenodo.org/records/25157957)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`21` pages, `375` synced macros, `75` references)  
**Ledger Claims:** `CLM-WS05-01` (`PROVEN_ANALYTIC`), `CLM-WS05-02` (`CAVEATED`), `CLM-WS05-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Quantum key distribution (QKD) turns faint laser pulses into shared cryptographic keys whose security is certified by convex optimization bounds. Real optical hardware never matches idealized textbook models: tiny stray reflections, modulator cross-talk, or detector leakage slightly distinguish transmitted states (`xi` around `1e-5` to `5e-3`), and high-speed lasers retain memory of earlier pulse settings over a correlation span `l_c`. Can small below-cutoff optical imperfections or global smoothing shortcuts quietly cause a security proof to over-certify unsafe key rates or wipe out real key capacity in high-dimensional optical spaces, and when do pulse-to-pulse correlations drive finite-sample key generation down to zero?

**What failed and what worked.** Testing un-clamped convex duals across `8`- to `208`-dimensional QKD key maps and multi-stream finite-key Markov accumulation exposed two failing shortcuts and proved clean replacements:
1. *Why cutoff facial reduction and zero-extended duals fail (`CLM-WS05-RET-01` preserved):* Discarding eigenvalues below a numerical cutoff (`tau_FR = 2e-3`) overlooks coherent attacks scaling as `sqrt(xi)`, falsely inflating certified key entropy by `+0.00293` to **`+0.06763 bits/round` (`+23.39%` false-clear overshoot at `xi = 5e-3`)**. Meanwhile, naively zero-extending reduced-space dual variables back into the full space (`arXiv:2104.03847` `cor:lowerboundpert`) violates dual positive semidefiniteness (`min_eig = -1.9752..-1.9618 < 0`, down to `-38.86` on rank-deficient maps), and uniform global depolarization (`Winick 2018` / `arXiv:2603.21843`) pays a linear dimension penalty that erases **`100%` (`-0.000754` raw rate)** of a `30 km` discrete-modulated QPSK key rate at Fock cutoff `N_c = 12`.
2. *How Exposing-Cone Boundary Shunting fixes both at zero silent clamping:* Keeping the active face unsmoothed while shifting dual multipliers along the exposing cone of the nullspace face (whenever the active core retains positive margin) restores strict raw dual PSD across every protocol (`min_eig >= +9.50e-8 > 0` in `50`-digit `mpmath`, Euler residual `<= 2.00e-15`, `CLARABEL == SCS <= 8.44e-7`), locks `d' = 8..128` embedding gaps flat in `[4.03e-5, 4.10e-5] bits` (**`247.8x` tighter** than Winick `eps = 1e-6` at `d' = 128`, `0.0 < 1e-45` extra-mode `20x20` gradient), matches Kossmann-Schwonnek SDPs on detector-mismatched leaky BB84 (`0.20087`--`0.19995` bits), and certifies **`0.015762 net bits/round`** at `30 km` QPSK DM-CV-QKD.
3. *When pulse memory kills finite-key satellite passes:* Splitting `N` correlated signals into `L = l_c + 1` interleaved Markov Entropy Accumulation (`MEAT`, `arXiv:2611.10817`) chains yields a closed-form critical memory span `l_c*(N)`: at `N = 10^6`, `l_c >= 35` pulses drives certifiable rate to `0.0000` (whereas unscaled `L = 1` accounting claims `0.170112 bits/round`), contracting across `{0, 25, 50} km` (`N = 10^7`) to `l_c* = {354, 35, 3}` pulses.

**Why it matters.** Security engineers receive an un-clamped, dimension-invariant dual certification workflow scaling from `8`-dimensional discrete BB84 to `208`-dimensional CV-QKD without global depolarization erasure, paired with an exact closed-form engineering budget connecting transmitter memory span `l_c`, fiber attenuation, and minimum sample size `N_min(l_c)`.

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`21` pages, Plain-Language Summary, `2` theorems + exposing-cone proposition, un-clamped `CLARABEL`/`SCS`/`50d mpmath` multi-protocol tables, and `4` kill-tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and cold referee audit log.
- `01_derive.py` (`01_derive.json`): `SymPy` and `50`-digit `mpmath` proofs of Puiseux `O(sqrt(xi))` Trojan collapse (`c_{1/2} = 0.018394 bits/sqrt(xi)`), rank-deficient `log2(eta)+1` gradient failure, Schur-complement exposing-cone shunting, isometric embedding zero extra-mode gradient, linear Winick scaling, and closed-form `MEAT` `l_c*(N)` & `N_min(L)`.
- `02_solve.py` (`02_solve.json`): Un-clamped primal-dual verification (`CLARABEL` vs. `SCS <= 8.44e-7`, `50d mpmath`) across `pmBB84` (`d'=8..128`), Detector-Mismatched Leaky BB84 + Kossmann-Schwonnek (`d_B=3, d_rho=12`), `4`-state `QPSK DM-CV-QKD` (`N_c in {8, 10, 12}`), and `(N, l_c)` `MEAT` grid.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): `KT1` cutoff-FR overshoot & zero-extended PSD refutation, `KT2` `d'=8..128` + explicit `20x20` `mp50` embedding check, `KT3` multi-protocol SDP parity & `30 km` DM-CV-QKD erasure rescue, and `KT4` correlated `MEAT` `l_c*(N)` crossovers.
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1.png`--`fig4.png`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain quantum-cryptography-protocols
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini / Claude models (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy` and `50`-digit `mpmath`, all SDPs are cross-checked un-clamped between `CLARABEL` and `SCS` and synchronized into LaTeX macros, and all references were verified against upstream arXiv/DOI records. The author takes full responsibility for all scientific content.
