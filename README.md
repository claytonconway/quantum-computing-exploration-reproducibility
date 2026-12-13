# Quantum Computing & Cryptography Exploration: Open Reproducibility Archive (`v1.1.0`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An open, domain-organized, self-verifying computational research archive for **Quantum Error Correction & Fault Tolerance** (`domains/qec-fault-tolerance/`), **Post-Quantum Cryptography & Quantum Cryptanalysis Resource Bounds** (`domains/pqc-quantum-cryptanalysis/`), and **Quantum Cryptographic Protocols** (`domains/quantum-cryptography-protocols/`). Across Campaign 1 (`v1.1.0`), all **6 / 6** Wave 1 scouts graduated into standalone dual-family audited studies (`24 / 24` kill-tests passed, `18` ledger claims including `6` permanently preserved `RETRACTED` entries, `6` `jheppub.sty` preprints, and `6` Zenodo-ready open capsules).

***

## Transparency & Verification Standard

This archive is produced through a **human-directed, AI-assisted falsification-first symbolic and numerical workflow** designed so that nothing relies on credentials or authority:

- **Falsify first, promote second:** Every exploration begins as a disposable fast-falsification scout tasked with breaking its own headline hypothesis against matched negative controls before any formal derivation or report is written.
- **Self-verifying proofs & dual solvers:** Every analytical theorem and numerical table is backed by executable Python, `SymPy`, `Stim`, `PyMatching`, `ldpc` (`BP-OSD`), `galois` (`GF(2)`), `Z3`, `fractions.Fraction`, `CVXPY` (`SCS`/`Clarabel`), `SciPy` (`HiGHS`), and `50`-digit `mpmath` scripts with independent solver cross-checks and un-clamped algebraic/SDP residuals logged in `results.json`.
- **Permanent negative-result memory:** The Claim Ledger permanently preserves **retracted / falsified claims (`RETRACTED`)** and their quantitative root causes so others never waste time repeating dead ends.
- **Plain-Language Accessibility:** Every technical report begins on Page 2 with a jargon-free **Plain-Language Summary** explaining what question was asked, what failed, what worked, and why it matters.

***

## Plain-Language Guide to the Archive

All `6` graduated Campaign 1 domain studies and preserved Wave 1 negative-result walls (`CLM-WS01-RET-01`..`CLM-WS06-RET-01`) are indexed below by scientific domain:

- **Quantum Error Correction & Fault Tolerance (`domains/qec-fault-tolerance/`):**
  - **Track I (`WS-02`, `domains/qec-fault-tolerance/bb-skipgate-leakage-kickback/`, `32 pp`, `CLM-WS02-01/02`, `CLM-WS02-RET-01`):** Proves `100%` (`3,726/3,726`) single-skip odd-overlap anticommutation across girth-6 Bivariate-Bicycle `qLDPC` codes, `936/936` Depth-7 ancilla-kickback no-go (`36.23%` noiseless coupled-basis flips) vs. Split-12 + `GF(2)` Super-Check exact cancellation (`0/4,096` flips, winning continuous mid-flight reloading up to `1.79` idle-to-gate ratio), single-coset rational Farkas distance certification (`Z3 == HiGHS`), and cycle-avoiding `[A1,A2,A3,B3,B1,B2]` hook-distance restoration across `[[72,12,6]]`--`[[144,12,12]]`.
  - **Track IV (`WS-01`, `domains/qec-fault-tolerance/bposd-false-snap-nullspace-gate/`, `21 pp`, `CLM-WS01-01/02`, `CLM-WS01-RET-01`):** Proves golden-ratio girth-4 single-fault false snaps on `[[7,1,3]]` (`p_crit = 10.69%`) vs. `0 / 30,049` sub-$d/2$ false snaps on girth-6 `BB` codes (`24n + 4C_4` 2D Fourier trace law), cures `4.5%`--`94.0%` monolithic `k_max = 40` `Stim` DEM inconsistency down to `0.0%` at `>10^5x` lower cubic work via check-disjoint self-stress nullspace gating (`329/330` `Z3 == HiGHS` ML optimality), and locates the `7.61%`--`8.49%` cluster percolation threshold.
- **Post-Quantum Cryptography & Quantum Cryptanalysis Walls (`domains/pqc-quantum-cryptanalysis/`):**
  - **Track II (`WS-04`, `domains/pqc-quantum-cryptanalysis/two-tier-shor-vs-qldpc-regev/`, `31 pp`, `CLM-WS04-01/02`, `CLM-WS04-RET-01`):** Certifies `243/243` discrete (`N_fact = 1..128`) `Z3 == HiGHS` hardware allocations proving Two-Tier Physical Footprint Inversion at `Q_max = 10^6` (`849,192`-qubit cold-yoked Shor `SAT` vs. `1.73M`--`1.93M` wide-workbench Shor & `12.66M`--`17.30M` Streaming Regev `UNSAT`, plus a `2,199`-logical `<` `2,050`-logical physical rank flip), `38.6x` Kleinrock `BDP` factory speedup defeating Unit-Karatsuba Streaming Regev by `180x`--`1,328x` (`9,321x`--`239,264x` vs. Luo-$4n$) across `RSA-2048..32768`, `<= 1` net profitable corrupted-shot odd distance step, and `2^{50.24}`-qubit `MAXDEPTH = 2^{64}` `AES-128` walls.
  - **Track V (`WS-03`, `domains/pqc-quantum-cryptanalysis/hqc-bivariate-saddlepoint-weak-keys/`, `20 pp`, `CLM-WS03-01/02`, `CLM-WS03-RET-01`):** Proves microcanonical cyclic block-hit conservation, `5.86e-56` rational bivariate `GF` vs. `55d` contour parity, `84.4%` random-key `GF(2)` suppression (`0.7755x` vs. `i.i.d.`, `CLM-WS03-RET-01`) vs. `22.86x` / `+141.00`--`+373.92`-bit block-stride `AP` weak-key `DFR` inflation (`FFP-NK` preserved below `2^{-526}` vs. conditioned `FFP-NG` mitigated by `O(n(w+n_1))` two-tier filtering), and exact `+d_gcd` non-invertible ideal-codimension `KL` excess.
- **Quantum Cryptographic Protocols (`domains/quantum-cryptography-protocols/`):**
  - **Track III (`WS-06`, `domains/quantum-cryptography-protocols/pauli-unclonable-npa-shortened-certdel/`, `29 pp`, `CLM-WS06-01/02`, `CLM-WS06-RET-01`):** Proves depolarized noncommutative operator `NPA` SOS tightness `(3+sqrt(3))/6 = 78.87%` (diagnosing `sqrt(2)` Schur-resolvent slack vs. `90.82%`), general-$n$ full-Pauli Level-1 `NPA` bounds & $n=2$ `M=9` (`7/9`, `1.000 ebit`) vs. `M=15` (`71.55%`, `0.000 ebit`) entanglement dichotomy, unconditional `3.01 dB` (`15.05 km`) unheralded fiber-loss collapse vs. `264`--`327 km` pre-challenge heralded `SNSPD` reach, and closed-form `PG(r-1, F_2)` Mobius shortened-Hamming rank laws solving `arXiv:2607.02989` Sec. IV (`339/128` bits/block, `1.986x` threshold doubling to `4.02%`, `3.51x`--`3.55x` finite-key turn-on compression).
  - **Track VI (`WS-05`, `domains/quantum-cryptography-protocols/qkd-shunted-dual-meat-crossover/`, `21 pp`, `CLM-WS05-01/02`, `CLM-WS05-RET-01`):** Proves `O(sqrt(xi))` sub-cutoff Trojan overshoot (`+23.39%` at `xi = 5e-3`) and zero-extended `cor:lowerboundpert` dual PSD failure (`-1.975..-1.962 < 0`), restores raw `50d` PSD feasibility (`>= +9.50e-8`) & `d'=8..128` invariance (`247.8x` tighter than Winick `eps=1e-6`, rescuing `100%` Winick erasure on `30 km` `QPSK DM-CV-QKD` at `0.015762 net bits`), and derives closed-form `L = l_c + 1` `MEAT` critical correlation spans (`l_c*(10^6) = 35` pulses).

***

## Running the Smoke Verification Suite

```bash
python3 -B run_smoke_tests.py
python3 -B run_smoke_tests.py --domain qec-fault-tolerance
```

***

## Published Archives & Minted Zenodo DOIs (`v1.1.0`)

- **Public GitHub Mirror:** [`claytonconway/quantum-computing-exploration-reproducibility`](https://github.com/claytonconway/quantum-computing-exploration-reproducibility) (`v1.1.0`)

| Track | Domain Capsule | Concept DOI | `v1.0.0` / `v1.1.0` Version Record |
| :---: | :--- | :--- | :--- |
| **I (`WS-02`)** | [`bb-skipgate-leakage-kickback`](domains/qec-fault-tolerance/bb-skipgate-leakage-kickback/) | [`10.5281/zenodo.25157896`](https://doi.org/10.5281/zenodo.25157896) | [`10.5281/zenodo.25157897`](https://zenodo.org/records/25157897) |
| **II (`WS-04`)** | [`two-tier-shor-vs-qldpc-regev`](domains/pqc-quantum-cryptanalysis/two-tier-shor-vs-qldpc-regev/) | [`10.5281/zenodo.25157879`](https://doi.org/10.5281/zenodo.25157879) | [`10.5281/zenodo.25157880`](https://zenodo.org/records/25157880) |
| **III (`WS-06`)** | [`pauli-unclonable-npa-shortened-certdel`](domains/quantum-cryptography-protocols/pauli-unclonable-npa-shortened-certdel/) | [`10.5281/zenodo.25157930`](https://doi.org/10.5281/zenodo.25157930) | [`10.5281/zenodo.25157931`](https://zenodo.org/records/25157931) |
| **IV (`WS-01`)** | [`bposd-false-snap-nullspace-gate`](domains/qec-fault-tolerance/bposd-false-snap-nullspace-gate/) | [`10.5281/zenodo.25157910`](https://doi.org/10.5281/zenodo.25157910) | [`10.5281/zenodo.25157911`](https://zenodo.org/records/25157911) |
| **V (`WS-03`)** | [`hqc-bivariate-saddlepoint-weak-keys`](domains/pqc-quantum-cryptanalysis/hqc-bivariate-saddlepoint-weak-keys/) | [`10.5281/zenodo.25157865`](https://doi.org/10.5281/zenodo.25157865) | [`10.5281/zenodo.25157866`](https://zenodo.org/records/25157866) |
| **VI (`WS-05`)** | [`qkd-shunted-dual-meat-crossover`](domains/quantum-cryptography-protocols/qkd-shunted-dual-meat-crossover/) | [`10.5281/zenodo.25157956`](https://doi.org/10.5281/zenodo.25157956) | [`10.5281/zenodo.25157957`](https://zenodo.org/records/25157957) |
