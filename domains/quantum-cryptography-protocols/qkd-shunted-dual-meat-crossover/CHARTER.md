# Stream Charter: ws_05_qkd_exposing_cone_shunted_dual_and_meat

**Title:** Exposing-Cone Boundary-Shunted Fenchel-Lagrangian Dual Certification, Ambient-Dimension Invariance, and Correlated-Source MEAT Crossovers in Imperfect-Device QKD
**Graduated:** 2026-12-12
**Status:** active

***

## 1. Conventions & Core Hypothesis

- **Information & Numerical Units:** All quantum relative entropies $D(\rho \| \sigma) = \operatorname{Tr}(\rho(\log_2 \rho - \log_2 \sigma))$ and asymptotic/finite-size secret key rates are expressed in base-2 **bits per round** (with $\ln 2$ explicitly tracked in Fréchet derivatives and second-order Rényi Taylor expansions). All density matrices, CPTP maps, and dual slack operators $\bar{Z}$ are audited **raw without silent eigenvalue clamping** (`min_eig` logged directly in double precision and 50-digit `mpmath`).
- **Core Hypothesis:** In numerical prepare-and-measure (`pmBB84`), leaky-receiver asymmetric `BB84` (`arXiv:2608.09674` App. B `eq:map_leakage`), and discrete-modulated `4`-state `QPSK` `CV-QKD` (`arXiv:2409.02630`) security proofs:
  1. **Theorem 1 (Sub-Cutoff $O(\sqrt{\xi})$ Collapse & Zero-Extended Dual PSD Failure):** Spectral-cutoff Facial Reduction (`arXiv:2104.03847` `cor:lowerbound`, `remark:lowerbound`) under sub-cutoff coherent Trojan/modulator-bypass distinguishability $\lambda_{\min}(\rho_A) \propto \xi < \tau_{\mathrm{FR}}$ ignores $O(\sqrt{\xi})$ $V$-to-$N$ coherences and produces a strictly positive $+O(\sqrt{\xi})$ false-clear key-rate overshoot (`+0.00293` to `+0.06763` bits/round, `+23.39%` at $\xi = 5\times 10^{-3}$), while zero-extended dual lifting (`arXiv:2104.03847` `cor:lowerboundpert`, `eq:generalZpsd`) fails dual PSD feasibility outright ($\lambda_{\min}(\bar{Z}_\phi) < 0$: `-1.9618` to `-1.9752` across $\eta \in [10^{-12}, 10^{-3}]$ on `pmBB84`, and logarithmic divergence whenever $\mathcal{G}(N N^\dagger)$ leaks outside $\operatorname{supp}(\mathcal{G}(\hat{\rho}_0))$).
  2. **Proposition 2 (Schur-Complement Exposing-Cone Boundary-Shunted Dual & Embedding Invariance):** Under the active-core strict interior condition $\bar{Z}_{VV} \succ \lambda_m I_V$, shifting dual multipliers along the exposing cone of the nullspace facial face restores strict 50-digit `mpmath` PSD feasibility ($\lambda_{\min}(\bar{Z}) > 0$) by Schur-complement sufficiency without altering any $V$-subspace constraints, guarantees $0\%$ false-clear overshoot across all $\xi$, and achieves **exact isometric embedding invariance** (`0` symbolic residual under $d' \to d' + k$, verified numerically at `4.92e-07` bits for $8 \to 20$), eliminating the $\Theta(\epsilon d' \log_2(1/\epsilon))$ Winick-Lütkenhaus-Coles (`arXiv:1710.05511` Lemma 8 & Theorem 2 / `arXiv:2603.21843` Sec. II.C) global-depolarization penalty (`247.8x` tighter than `eps = 1e-6` at $d' = 128$, and progressively tighter across truncated Fock spaces $N_c \in \{8, 10, 12\}$ with key-map output dimension $d_G = 16(N_c + 1) \in \{144, 176, 208\}$ in `DM-CV-QKD`).
  3. **Theorem 3 (Closed-Form $L$-Stream Correlated-Source `MEAT` Crossover):** Under Tupkary & Arqand (`arXiv:2611.10817` `theorem:meatwithsourcecorrelations`, `eq:keylengthformula`) with $L = l_c + 1$ interleaved streams, optimizing $\alpha = 1 + \mu$ with base-2 EAT variance scale $c_2 = \frac{\ln 2}{2} V^2$ ($V = \log_2(2 d_K^2 + 1) + \sqrt{2 + \mathrm{Var}[f]}$, evaluated at the idealized $\mathrm{Var}[f] \to 0$ floor $c_2 \approx 7.2830$) yields an exact closed-form critical correlation span $l_c^*(N) = \lceil L^*(N) - 1 \rceil$ and minimum turn-on blocklength $N_{\min}(l_c)$ above which $L$-scaled Rényi privacy amplification drives finite-key rates identically to zero ($l_c^* = 35$ pulses at $N = 10^6$, refuting unscaled $L = 1$ `MEAT` accounting and motivating strict pulse-correlation scaling analogous to the $l_c + 1$ partitioning in `arXiv:2606.29943`).

***

## 2. Prior-Art Triage (arXiv / OpenAlex / Textbooks)

- Hu, Im, Lin, Lütkenhaus & Wolkowicz (2021/2022), `arXiv:2104.03847` (`cor:lowerbound`, `remark:lowerbound`, `cor:lowerboundpert`, `thm:optcondfinalprob`)
- Winick, Lütkenhaus & Coles, *Quantum* 2, 77 (2018), `arXiv:1710.05511` (Lemma 8, Theorem 2)
- Wooltorton, Upadhyaya & Razavi (2026), `arXiv:2603.21843` (Sec. II.C global depolarization $2\zeta_\epsilon$, Sec. II.D dimension reduction & bypass channels)
- Tupkary & Arqand (2026), `arXiv:2611.10817` (`theorem:meatwithsourcecorrelations`, `eq:alphafinaldefined`, `eq:keylengthformula`)
- Sixto, Currás-Lorenzo, Pereira, Zapatero, Navarrete & Curty (2026), `arXiv:2606.29943` (EUR + Azuma `l_c + 1` pulse-correlation partitioning)
- Koßmann & Schwonnek (2024), `arXiv:2404.17016` (`prop:mainprop`, `eq:relaxation_lower_bound_qkd`, `cor:qkd`); Fawzi-Saunderson-Parrilo Gauss-Radau matrix-rational SDP
- Primaatmaja, Kon & Lim (2024), `arXiv:2409.02630` (`thm: GEAT`, `eq: final SDP`, App. B `eq: XZ_distribution` for 4-state `QPSK` `DM-CV-QKD`); Navarrete et al. (2026), `arXiv:2608.09674` (App. B `eq:map_leakage` leaky-receiver phase error)
- Kamin, Arqand, George, Lütkenhaus et al. (2024), `arXiv:2406.10198`; Navarro et al. (2025), `arXiv:2511.10584`; Tan, Regula & Tomamichel (2026), `arXiv:2609.38306`

***

## 3. Explicit Kill-Tests (Attempts to Falsify)

- **KT1 (Sub-Cutoff Trojan/Bypass $O(\sqrt{\xi})$ False-Clear Overshoot & Zero-Extended Dual PSD Failure vs. Shunted Dual):** Test cutoff FR ($\tau_{\mathrm{FR}} = 2\times 10^{-3}$), zero-extended `cor:lowerboundpert` across $\eta \in [10^{-12}, 10^{-3}]$, block-diagonal dual decoupling, and full exposing-cone Shunted Dual across $\xi \in [10^{-5}, 5\times 10^{-3}]$, logging raw un-clamped $\lambda_{\min}(\bar{Z})$ in 50-digit `mpmath`.
- **KT2 (Ambient Dimension Invariance $d' = 8..128$ vs. Global Depolarization Continuity Loss):** Verify exact invariance of the Shunted Dual gap vs. $2\zeta_\epsilon = 4\epsilon(d' - 1)\log_2\frac{d'}{\epsilon(d' - 1)}$ across $d' \in \{8, 16, 32, 64, 128\}$ and $\epsilon \in \{10^{-6}, 10^{-8}\}$.
- **KT3 (Multi-Protocol Un-Clamped Dual-Solver Closure: `pmBB84` Bypass, Leaky-Receiver Asymmetric `BB84` & `4`-State `QPSK` `DM-CV-QKD`):** Cross-check 9-node right-pinned Gauss-Radau `CLARABEL` vs. `SCS` SDPs ($\le 10^{-6}$) and Shunted Dual across all three protocols, including Fock cutoff $N_c \in \{8, 10, 12\}$ ($d_\rho \in \{36, 44, 52\}$, $d_G \in \{144, 176, 208\}$) in `DM-CV-QKD` vs. Winick $\epsilon$-depolarization.
- **KT4 ($L$-Stream Correlated-Source `MEAT` Finite-Key Crossover $l_c^*(N)$ vs. Unscaled Accounting):** Verify closed-form $l_c^*(N)$ and $N_{\min}(l_c)$ against 50-digit `mpmath` optimization across $N \in [10^5, 10^{10}]$, $l_c \in [0, 500]$, $\varepsilon_{\mathrm{PA}} = \varepsilon_{\mathrm{EV}} = 10^{-12}$, and fiber channel losses.

***

## 4. Verification & Domain-of-Validity Contract

- [x] Analytical derivation + dimensional / limiting-case checks (`01_derive.py`)
- [x] Un-clamped conservation / PSD / Euler residuals logged in `results.json`
- [x] Independent dual-solver (`CLARABEL` vs. `SCS`) and 50-digit `mpmath` oracle cross-check
- [x] Matched negative controls (`Winick` $\mathcal{D}_\epsilon$, cutoff FR, unscaled $L=1$ PA, block-diagonal decoupling)
- [x] Single-photon + vacuum subspace truncation (`d_B = 3` under $\eta_0 \neq \eta_1$), Fock cutoff truncation, and second-order Rényi boundaries disclosed explicitly
- [x] Cold `referee-critic` audit passed (0 P0, 0 P1; Round 3 `PASS`)
- [ ] Claims promoted to `ledger/claims.json` by Control Tower (`PROVEN_ANALYTIC | CAVEATED | RETRACTED`)
