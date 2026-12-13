# Stream Charter: ws_03_hqc_bivariate_saddlepoint_and_weak_keys

**Title:** Bivariate Microcanonical Saddlepoint, `GF(2)` Rare-Tail Sign-Reversal, Ideal-Codimension `KL` Divergence, and Weak-Key `QROM` Bounds in Concatenated Quasi-Cyclic `KEM`s (`HQC`)
**Graduated:** 2026-12-12
**Status:** active

***

## 1. Core Hypothesis & Exact Conventions

In concatenated quasi-cyclic code-based `KEM`s (`HQC` duplicated `RM(1,7)^m + RS(n_1, k_RS)` over $\mathbb{F}_2[X]/(X^n - 1)$), modeling inner `RM` block decoding failures as `i.i.d.` Bernoulli trials obscures two opposing exact mechanisms:
1. **Average-Case Suppression (`CLM-WS03-RET-01`):** Exact global integer block-hit conservation ($\sum_{b=0}^{n_1 - 1} S_b(r; e) + S_{\mathrm{pad}}(r; e) = W \cdot d$, with $S_{\mathrm{pad}} \equiv 0$ when $n = n_1 n_2$) forces negative inter-block covariance $\operatorname{Cov}(S_M, S_{M^c}) = -\operatorname{Var}(S_M) \le 0$, while intra-block `GF(2)` modulo-2 XOR cancellation ($1 \oplus 1 = 0$, $W_b^{\mathbb{F}_2} = S_b - 2 \sum_{i \in I_b} \lfloor c_i / 2 \rfloor \le S_b$) further suppresses true outer-`RS` `DFR` strictly below its own `i.i.d.`-block binomial formula for typical uniform random fixed-weight keys (`84.4%` of random keys in exact exhaustive `GF(2)` tests, ensemble mean ratio `0.7755x`), falsifying generic average-case `DFR` underestimation.
2. **Two-Regime `GF(2)` Rare-Tail Sign Reversal & Bivariate Saddlepoint Amplification:** Input-slot multiplicity $G_j(M) := |\{i \in M : (i - j) \bmod n \in \operatorname{supp}(e)\}|$ yields the exact rational bivariate microcanonical generating function
   $$\Pr_{r \leftarrow \mathcal{W}_{n, W}}\!\left[S_M(r; e) = s\right] = \frac{[z^W t^s] \prod_{\mu=0}^{d} (1 + z \, t^\mu)^{n_\mu(M)}}{\binom{n}{W}}$$
   and a 2D Legendre-Fenchel saddlepoint upper bound that is Schur-convex in $G(M)$. On block-stride arithmetic-progression (`AP`) weak keys whose stride aligns with block size $n_2$, non-colliding cyclic shifts replicate coherently across blocks without intra-block mod-2 cancellation, flipping true `GF(2)` rare-tail `DFR` strictly above both random-key ensembles (`> 20x`) and the key's own `i.i.d.`-block binomial baseline (`> 4x` in 6-block scaled tests; `> 60x` 3-block joint excess; `+141.00`-bit 16-block `HQC-128` 2D saddlepoint shift) below the binomial fixed-point crossover $p_{\mathrm{cross}}$ (bulk-median inversion above $p_{\mathrm{cross}}$). While such weak keys occupy combinatorially negligible measure ($\ll 2^{-128}$ under uniform `KeyGen`, preserving average-key `QROM` `FO` `FFP-NK`), conditioning on an unfiltered weak key degrades per-instance `FFP-NG` / worst-case `FFP-CPA` tightness (`arXiv:2203.10182`) unless bounded by an $O(n(w + n_1))$ two-tier contiguous plus top $m_{\mathrm{fail}}$ multiplicity filter (covering near-full $m_{\mathrm{fail}}$ block locked keys, while intermediate `Partial-AP` keys sit below the low-overhead filter thresholds).
3. **Ideal-Codimension `KL` Law (`arXiv:2501.02626` Extension):** Dropping coprimality $\gcd(t(X), X^n - 1) = 1$ in Bombar, Resch, and Wiedijk (`arXiv:2501.02626`, `thm:deptR`) preserves exact single-bit marginal equality (`0` residual) while collapsing $\operatorname{supp}(t R)$ to the ideal $C = (t(X))$ of dimension $n - d_{\gcd}$ ($d_{\gcd} := \deg \gcd(t(X), X^n - 1)$), adding exact kernel-coset fiber entropy $H(R \mid t R) \in [0, d_{\gcd}]$ ($\lim_{\omega \to \infty} D(t R \| I) = d_{\gcd}$ bits).

**Declared Information & Ring Conventions:**
- Entropy and `KL` divergence use base-2 logarithms ($\log_2$, units: `bits`); tail probabilities and `DFR` ceilings use $\log_2(\cdot)$ alongside natural-log ($\ln$, `nats`) saddlepoint exponents.
- Polynomial multiplication is cyclic convolution in $\mathcal{R}_n = \mathbb{F}_2[X]/(X^n - 1)$; integer-lifted convolution uses $\mathbb{Z}[X]/(X^n - 1)$.
- All `DFR` and `QROM` bounds are strictly defensive mathematical parameter/proof bounds (zero attack or exploit implementation code).

***

## 2. Prior-Art Triage (Primary `.tex` Sources & Textbooks)

- **Bombar, Resch & Wiedijk (2025)** [`arXiv:2501.02626`]: `lem:divDependence` and `thm:deptR` proving $D(t R \| I) = n(\tilde{h}(\operatorname{wt}(t)\omega) - \tilde{h}(\omega))$ for invertible $t(X) \in \mathbb{F}_2[X]/(X^n - 1)$.
- **Cai & Zhang (2026)** [`arXiv:2603.20156`]: Section II Table I (`HQC-128/192/256` `RM+RS` parameters) and Section IV Eq. (1) assuming `i.i.d.` inner `RM` block outputs into outer `RS` Chernoff-`KL` bounds.
- **Annechini, Barenghi & Pelosi (2024/2026)** [`arXiv:2401.16919`]: Negative parity-check covariance $\operatorname{Cov}(\mathcal{S}_a, \mathcal{S}_b) < 0$ for iterative bit-flipping decoding of regular binary codes.
- **Hövelmanns, Hülsing & Majenz (2022)** [`arXiv:2203.10182`]: `thm:PKEDerand:FFPCPA`, `thm:PKEDerand:FFPNoKey`, `cor:main-result`, and `lem:Spreadness:HQC` (`QROM` Fujisaki-Okamoto `FFP-NK` / `FFP-NG` decryption-failure bounds and `HQC-128/192/256` spreadness).
- **Matthews & McMillon (2024)** [`arXiv:2410.11111`]: Combinatorial weak-key avoidance via Tanner-graph 4-cycles in `BIKE`.
- **NIST Round-4 `HQC` Specification (Melchor et al.)**: `HQC-128` ($n=17,669, n_1=46, n_2=384, w=66, w_r=w_e=75$), `HQC-192` ($n=35,851, n_1=56, n_2=640, w=100, w_r=w_e=114$), `HQC-256` ($n=57,637, n_1=90, n_2=640, w=131, w_r=w_e=149$).
- **Textbooks:** Gallier & Quaintance (2024), Ch. `PID` Modules & Polyhedral Cones (`book-shelf`); MacKay (2003), Ch. 47--48 Sparse-Graph Error Floors (`book-shelf`).

***

## 3. Explicit Kill-Tests (Attempts to Falsify)

- **KT1 (Bivariate Microcanonical `GF` & 2D Saddlepoint Tightness vs. Exact `GF(2)` & Cauchy Contour):** Cross-check exact rational `Fraction` extraction $[z^W t^s] \prod_{\mu=0}^d (1 + z t^\mu)^{n_\mu(M)} / \binom{n}{W}$ against `55`-digit `mpmath` 2D Cauchy root-of-unity contour integration (`max_discrepancy <= 1e-48`) and quantify 2D Legendre-Fenchel saddlepoint prefactor slack across random, dispersed, and block-stride `AP` keys up to `HQC-128/192/256` scale.
- **KT2 (Two-Regime `GF(2)` Rare-Tail Sign Reversal vs. Average-Case Depletion & Bulk-Median Inversion):** Exhaustively enumerate `>= 12M` exact `GF(2)` concatenated `RM+RS` vectors across `32` uniform random fixed-weight keys, coprime-stride `AP` keys, block-stride `AP` weak keys, and bulk-load regimes ($p_{\mathrm{blk}} > p_{\mathrm{cross}}$), verifying `0` conservation residual ($\sum_b S_b = W d$), average random-key suppression (`CLM-WS03-RET-01`), bulk-median inversion below binomial, and `> 20x` / super-independent rare-tail amplification under block-stride `AP` weak keys.
- **KT3 (Non-Invertible Ideal Rank-Collapse `KL` Theorem vs. `arXiv:2501.02626` `thm:deptR`):** Verify the exact identity $D(t R \| I) = n(\tilde{h}(\operatorname{wt}(t)\omega) - \tilde{h}(\omega)) + H(R \mid t R)$, exact Fourier-Hadamard coset law over $K^\perp$, and two-sided $d_{\gcd}$ bounds across exact $2^n$ distributions for $d_{\gcd} = 0$ (`<= 1e-48` diff vs. `thm:deptR`) and $d_{\gcd} > 0$ (`0.0` marginal error, `>= +0.5` bits `KL` excess converging to $d_{\gcd}$ as $\omega \to \infty$).
- **KT4 (Weak-Key Combinatorial Measure & `QROM` `FO` `FFP` Tightness Across `HQC-128/192/256`):** Compute exact `55`-digit `mpmath` hypergeometric and `AP`/locked-block combinatorial measures of high-multiplicity weak keys, verify average-key `QROM` `FFP-NK` preservation vs. per-instance `FFP-NG` / `FFP-CPA` degradation on conditioned weak keys, and certify the two-tier $O(n(w + n_1))$ contiguous plus top $m_{\mathrm{fail}}$ rejection filter with $< 10^{-3}$ combined false-rejection rate across all three levels.
***
## 4. Verification & Domain-of-Validity Contract

- [x] Analytical derivation + dimensional / limiting-case checks (`01_derive.py`)
- [x] Un-clamped conservation & probability-mass residuals logged in `results.json`
- [x] Independent dual-solver or high-precision oracle cross-check (`Fraction` vs `55`-digit `mpmath` vs `SymPy`)
- [x] Matched negative controls (`coprime-stride`, `uniform random ensemble`, `i.i.d.-block binomial`, `dispersed HQC keys`)
- [x] Domain-of-validity boundaries & caveats disclosed explicitly
- [x] Cold `referee-critic` audit passed (`0 P0, 0 P1`)
- [ ] Claims ready for Control Tower promotion (`CLM-WS03-01`, `CLM-WS03-02`, preserving `CLM-WS03-RET-01`)
