# Bivariate Microcanonical Saddlepoint, GF(2) Rare-Tail Sign-Reversal, Ideal-Codimension KL Divergence, and Weak-Key QROM Bounds in Concatenated Quasi-Cyclic KEMs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157865.svg)](https://doi.org/10.5281/zenodo.25157865)

**Scientific Realm:** Post-Quantum Cryptography & Fault-Tolerant Quantum Cryptanalysis (`domains/pqc-quantum-cryptanalysis/`)  
**Zenodo Technical Note:** Concept DOI [`10.5281/zenodo.25157865`](https://doi.org/10.5281/zenodo.25157865) | `v1.1.0` Record [`10.5281/zenodo.25157866`](https://zenodo.org/records/25157866)  
**Standalone Technical Report:** [report.pdf](report.pdf) (`20` pages, `399` synced macros, `54` references)  
**Ledger Claims:** `CLM-WS03-01` (`PROVEN_ANALYTIC`), `CLM-WS03-02` (`CAVEATED`), `CLM-WS03-RET-01` (`RETRACTED`)

***

## Plain-Language Summary

**The everyday question.** Post-quantum key lockboxes based on error-correcting codes, such as Hamming Quasi-Cyclic encryption selected for standardization, protect secret messages by hiding them inside deliberately noisy codewords and decoding them in two stages. First, dozens of inner proofreaders fix small local blocks of bits; second, a master outer proofreader repairs whichever local blocks still fail. Standard security guarantees assume those inner block failures behave like independent coin flips, even though every block is scrambled by rotated copies of the very same sparse secret key pattern. Does hidden correlation across rotated blocks quietly undermine the lockbox's failure safety margin, or does binary modulo-2 arithmetic protect ordinary keys while leaving only special rhythmic keys exposed?

**What failed and what worked.** Exact symbolic proofs, fifty-five-digit contour integrals, and exhaustive enumerations over more than fourteen million binary noise vectors overturned simple one-sided intuitions in three ways:
1. *Why fears about ordinary random keys failed (`CLM-WS03-RET-01` preserved):* Because a fixed budget of noise pulses is rotated across all message blocks, the raw total number of pulse hits summed over the ring is strictly conserved (`sum S_b + S_pad = W d`). Whenever one block receives extra hits, neighboring blocks must lose hits; furthermore, whenever two noise pulses land on the exact same bit position, binary addition (`1 + 1 = 0`) cancels both pulses out. Across thirty-two uniform random fixed-weight keys (`12,063,744` exact binary noise vectors), `27` out of `32` (`84.4%`) suffered **fewer** overall decryption failures than the standard independent-coin-flip formula predicts (`0.7755x` ensemble-mean ratio).
2. *What worked instead to pinpoint dangerous keys:* Counting how many times each input bit strikes target blocks yields an exact rational bivariate generating function (`5.86e-56` parity with 55-digit contour integration) and a Schur-convex two-dimensional saddlepoint bound. For rhythmic "block-stride" weak keys whose active bits repeat at inner block spacing, adjacent cyclic shifts replicate coherently across blocks without cancelling out, flipping rare-tail failure rates **`22.86x` higher** than random keys (`4.36x` above own independent-block formula, `65.29x` 3-block joint; reaching `92.01x` at higher load) and widening `128`-bit, `192`-bit, and `256`-bit security parameter saddlepoint tails by **`+141.00` to `+373.92` bits** (yet flipping back below coin-flip predictions at `0.7987x` above the binomial median crossover `0.3471`).
3. *Why shared algebraic ring factors break single-bit noise tests:* If a cyclic multiplier shares a nontrivial ring factor `d_gcd = deg gcd(t, X^n - 1) > 0`, single-bit marginals remain identically zero-error (`0.0`), yet output patterns collapse onto an exponentially smaller ideal (`16` out of `128` patterns in a 7-bit example), adding up to `+d_gcd` bits of hidden Kullback-Leibler divergence missed by invertible-only formulas.

**Why it matters.** For cryptographers auditing standardized code-based lockboxes, standard independent-block failure bounds remain genuinely conservative for uniformly random keys (and combinatorial locked-block weak keys occur at negligible densities below $2^{-526}$ at the `128`-bit level, preserving average-key `QROM` Fujisaki-Okamoto `FFP-NK` tightness). However, in worst-case per-key `FFP-NG` reductions or fault-biased key generation, a lightweight `O(n(w + n_1))` two-tier multiplicity guardrail (filtering contiguous blocks and per-shift largest `m_fail` blocks) rejects near-full locked weak keys while falsely rejecting fewer than `1` in `1,700` random keys at `128`-bit security (`3.35e-11` at `192`-bit, `2.18e-5` at `256`-bit).

***

## Capsule Contents & Quick Verification

- `report.pdf`: Standalone technical report (`20` pages, Plain-Language Summary, `3` theorems + weak-key measure proposition, `> 14.7M`-vector `GF(2)` census, `55`-digit contour & NIST `HQC-128/192/256` verification, and `4` kill-tests).
- `CHARTER.md`, `REPORT.md` & `REFEREE_AUDIT.md`: Stream hypothesis charter, verification report, and cold referee audit log.
- `01_derive.py` (`01_derive.json`): Symbolic `SymPy` and `55`-digit `mpmath` proofs of microcanonical block-hit conservation & Karamata 2D saddlepoint dominance, `GF(2)` intra-block XOR loss & binomial-median crossover uniqueness, and non-invertible ideal-codimension `KL` chain-rule decomposition.
- `02_solve.py` (`02_solve.json`): Exact `fractions.Fraction` bivariate `GF` vs. `55`-digit `mpmath` 2D Cauchy contour integration (`5.86e-56` discrepancy), `> 14.7M` exhaustive `GF(2)` concatenated `RM+RS` enumerations, exact $2^n$ `KL` tables across `n in {7, 9, 11, 15}`, and NIST `HQC-128/192/256` `FHT-ML` + 2D saddlepoint bounds.
- `03_kill_tests.py` (`03_kill_tests.json`, `results.json`): `KT1` contour & Karamata tightness, `KT2` two-regime `GF(2)` sign-reversal & bulk crossover, `KT3` ideal-codimension `KL` limit, and `KT4` combinatorial weak-key density, `QROM` `FFP-NK` vs. `FFP-NG` bounds, and two-tier `KeyGen` rejection filter rates.
- `04_figures.py` & `figures/`: `300 DPI` publication figures (`fig1`--`fig4`).

```bash
# Run domain-isolated smoke check from reproducibility archive root:
python3 -B run_smoke_tests.py --domain pqc-quantum-cryptanalysis
```

***

## AI-Assisted Workflow Disclosure

Subquadratic's `SubQ Savant 1.4` (`subq-savant-1.4`) assisted with full-text multi-paper literature synthesis and independent cross-family auditing of code-to-equation parity and prior-art attribution, and Google Gemini / Claude models (via Google Antigravity) assisted with workflow orchestration, code scaffolding, manuscript drafting, and multi-round blinded adversarial critique. No analytical theorem, numerical value, or bibliographic citation rests on unverified model output: all theorems are proved explicitly and verified symbolically in `SymPy` and exact `Fraction` / `55`-digit `mpmath` arithmetic, all enumerations are deterministic, and all references were verified against upstream arXiv/ePrint/DOI/NIST records. The author takes full responsibility for all scientific content.
