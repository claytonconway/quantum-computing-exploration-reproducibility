# Cold Adversarial `referee-critic` Audit Log: `ws_06_pauli_unclonable_npa_and_shortened_certdel`

**Stream:** `ws_06_pauli_unclonable_npa_and_shortened_certdel`  
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1, 0 open P2`)**  
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed, `83` verified quantities)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `409682cc-8ad9-4ce7-b410-7f27fc4efaff` | `FAIL` | `4 P0, 4 P1, 3 P2` | All 11 findings remediated across `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `results.json`, `CHARTER.md`, and `REPORT.md` |
| **Round 2** | `c5181152-319d-48fe-a1f4-67fe88365a22` | `FAIL` | `1 P0, 4 P1, 3 P2` | All 8 findings (Theorem 2(2) $1 - \eta_{\min} > 0$ feasibility, Theorem 3(3) $k \ge 1$ condition, `1sDI` vs. Search-UE attribution & `2611.09504` Thm. 3/5 Cor. 4 numbering, `0 + 5 = 5` Bell sum & universal `2/3` product proof, sharp factor-1 hyperplane bounds, figure polish) remediated |
| **Round 3** | `23f81ee0-8076-4e99-a06a-98f38ed87cf8` | `FAIL` | `0 P0, 3 P1, 2 P2` | All 5 findings (Theorem 1(3) $0 < \beta < \beta_{\text{crit}}$ interior-x proof, dual-solver Choi SDP `2/3` covariant cloner vs. `3/5` $d = 4$ Werner on $n = 2, M = 9$, `Figure 3(a)` & `Figure 4(a)` legend clearance, prose polish) remediated |
| **Round 4** | `23a36a51-e1f4-406a-bda6-d65ab3ac76c1` | `FAIL` | `0 P0, 2 P1, 2 P2` | All 4 findings (full $2^M$ vectorized sign-maximizer census `96/512` & `640/32,768`, `65`-digit `mpmath` interior dual `min_eig` & `(2K - 1) eps_dual` objective slack formula, balanced $m_b$ partition in Theorem 3(3), Choi-cloner diff aggregation) remediated |
| **Round 5** | `e4ff57ed-8708-4925-bc1b-27568e52347a` | **`PASS`** | **`0 P0, 0 P1, 1 P2`** | **Cleared for Control Tower ledger promotion** (the 1 minor `P2` inline comment polish was also applied) |

Each round invokes `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths (`CHARTER.md`, `REPORT.md`, `REFEREE_AUDIT.md`, `01_derive.py`, `01_derive.json`, `02_solve.py`, `02_solve.json`, `03_kill_tests.py`, `03_kill_tests.json`, `04_figures.py`, `results.json`, `figures/`, and read-only `ledger/claims.json` + reference `.tex` corpus) without justifying chain-of-thought.

***

## Round 1 (`409682cc-8ad9-4ce7-b410-7f27fc4efaff`): `FAIL` (`4 P0, 4 P1, 3 P2`)

### Findings & Falsifiable Resolutions

1. **`P0-1` (Algebraic transcription errors in Theorem 1(3)'s proof and $n = 1$ $\ker(\Pi_P)$ eigenvalue multiplicity statement in `REPORT.md`):**
   - *Defect:* In `REPORT.md` Theorem 1(3), $\pm 2^{n-1}$ multiplicities on $\ker(\Pi_P)$ were not stated explicitly (at $n = 1$, $m_+ = 0$ and $m_- = 4$, so only $-1$ occurs on $\ker(\Pi_P)$), and the proof paragraph transcribed $\frac{1}{8M} - \beta\,2^{n-1}(2^n - 1) \ge 0$ (instead of $\frac{1}{4M} - \beta\,2^{n-1}(2^n - 1) \ge 0$), an algebraically corrupted $\lambda(\beta)$, $2^n - 1 \le \sqrt{2^n + 1}$ (which fails at $n = 2$ since $3 > \sqrt{5}$, whereas the true inequality is $2^n - 1 \le 2\sqrt{2^n + 1}$), and omitted the Branch II ($\beta > \beta_{\max}$) convexity check ruling out an interior minimum for $n \ge 3$.
   - *Resolution:* Added explicit symbolic `SymPy` proofs in `01_derive.py` (`symbolic_k_anti_multiplicity_sum_residual = 0`, `symbolic_k_anti_trace_residual = 0`, `symbolic_npa1_branch1_residual = 0`, `symbolic_npa1_branch2_residual = 0`, `symbolic_npa1_branch2_slope_at_bmax = 7/18 > 0` for $n \ge 1$) proving exact multiplicities $m_\pm = 2^{n-1}(4^n \mp 2^n - 2)$ ($m_+ = 0, m_- = 4$ at $n = 1$), exact regime split $\beta_{\max} = \frac{1}{4 M 2^{n-1}(2^n - 1)}$, Branch I objective $\lambda_{\text{I}}(\beta) = \frac{1}{2} + \frac{1}{32 M\,2^{n-1}(2^n + 1)\,\beta} + 2^n M \beta$ with $\beta^* \le \beta_{\max} \iff 2^n - 1 \le 2\sqrt{2^n + 1} \iff n \in \{1, 2\}$, and Branch II objective $\lambda_{\text{II}}(u) = \frac{1}{4} + u + \frac{1}{32 u}$ strictly increasing ($\lambda_{\text{II}}'(u) > 0$) across all $u \ge \frac{2^n + 1}{4(2^n - 1)} > \frac{1}{4}$, and synchronized Theorem 1(3) and its proof in `REPORT.md`.

2. **`P0-2` (Heuristic constants `2.5` and `0.985` in `lemma7_min_nblk` omitting $S_{\text{cap}} - \bar{s}_3 N_{\text{blk}}$, and prose misattribution of $\nu = 0$ conditional curves in `03_kill_tests.py` & `REPORT.md`):**
   - *Defect:* `lemma7_min_nblk` in `03_kill_tests.py` inserted magic constants `2.5` and `0.985` into an asymptotic scaling approximation $\propto (1 - 2\bar{s}_3/7)^{-2}$ without accounting for the finite-size syndrome typicality shift $S_{\text{cap}} - \bar{s}_3 N_{\text{blk}} = +O(\sqrt{N_{\text{blk}}\log(1/\varepsilon_{\text{del}})})$, while `REPORT.md` Section 4.3 described the $\nu = 0$ conditional curves (`N_blk = 32..8,192`) as if they included phase-error smoothing.
   - *Resolution:* Deleted `lemma7_min_nblk` and all heuristic constants from `03_kill_tests.py`; implemented `solve_exact_coupled_3term_delta` and `find_exact_coupled_turn_on_nblk`, which directly optimize $(\nu \in (0, \frac{1}{2} - \delta],\, S_{\text{cap}} \in \mathbb{Z})$ over Theorem 3(3)'s exact 3-term non-asymptotic sum (Leftover-Hash + Serfling phase-error tail + exact 2D Markov-GF atypical-syndrome tail, using Robbins' exact non-asymptotic Stirling factorial lower bound on $\ln\binom{L_{\text{out}}}{m_C}$ for $L_{\text{out}} > 4,096$ and asserting exact 3-term sum $\le \varepsilon_{\text{del}}$ at runtime). This establishes exact non-asymptotic turn-on block counts `11,408 vs. 40,082` (`3.5135x` at $2^{-40}$), `22,376 vs. 79,138` (`3.5367x` at $2^{-80}$), and `35,536 vs. 126,012` (`3.5460x` at $2^{-128}$), and `5.2265x` higher end-to-end $\delta^*$ at $N_{\text{blk}} = 131,072, 2^{-80}$ (`2.370% vs. 0.453%`, plotted directly in `Figure 4(b)`), while isolating the $\nu = 0$ curves explicitly as an auxiliary known-phase-error conditional benchmark.

3. **`P0-3` (Citation accuracy & prior-art attribution boundary for noiseless pairwise-anticommuting SOS bounds):**
   - *Defect:* `CHARTER.md` and `REPORT.md` cited inaccurate author/year metadata on `arXiv:2607.28602` and framed noiseless $\gamma = 0$ pairwise-anticommuting $K \le 7$ SOS tightness as new without attributing Botteron, Broadbent, Culf, Nechita, Pellegrini & Rochette (*Quantum* 10, 2157, July 2026, `arXiv:2410.23064`) and Botteron, Designolle & Fawzi (`arXiv:2607.28602`, July 2026).
   - *Resolution:* Corrected all bibliographic metadata across `CHARTER.md`, `REPORT.md`, and `results.json`, explicitly crediting `arXiv:2410.23064` for noiseless $\gamma = 0$ pairwise-anticommuting $K \le 7$ SOS tightness (and `arXiv:2410.23064` + `arXiv:2607.28602` for noiseless lower bounds), and sharply delineating Theorem 1's four contributions: (i) depolarized $\gamma \in [0, 1/2]$ noncommutative operator SOS tightness throughout $(K - 2)(1 - 2\gamma) \le 2\sqrt{K}$, (ii) Gram-matrix diagnosis of the $\sqrt{2}$ Schur-resolvent bias slack at $n = 1$, (iii) exact general-n full $(4^n - 1)$ Pauli anticommutation kernel $\mathcal{K}_{\text{anti}}^2$ and global Pauli-invariant Level-1 `NPA` law $\lambda_{\text{NPA-1}}^*(n)$ across all $n \ge 1$, and (iv) the $n = 2$ `M = 9` (`1.0`-ebit Bell jump `2/3 -> 7/9`) vs. `M = 15` (`0.0`-ebit product-octahedral `(9+sqrt(3))/15`) entanglement dichotomy.

4. **`P0-4` (Plain-Language Summary confusion between zero-shortened-codeword-dimension blocks $m = s$ and parity-check rank-deficient blocks $s < r$):**
   - *Defect:* On `[7, 4, 3]` Hamming, the `57 / 128 = 44.53%` blocks with zero shortened logical codeword dimension ($m = s$) have full column rank $s = m$, so their m-bit syndrome determines all $m$ local computational bits (`0` remaining conditional entropy), whereas the reduction in parity leakage from `3.0000` to `339 / 128 = 2.6484375` bits/block comes strictly from the **`36 / 128 = 28.125%` parity-check rank-deficient blocks** ($s \le 2$: `1` at $s = 0$, `7` at $s = 1$, `28` at $s = 2$).
   - *Resolution:* Added `rank_deficient_count` (`36`) and `rank_deficient_fraction` (`0.28125`) directly to `01_derive.py`, `01_derive.json`, and `results.json`, and updated `REPORT.md` (Plain-Language Summary, Table 2, and `CLM-WS06-01`) and `Figure 3(a)` (`36/128 = 28.125% rank-deficient`).

5. **`P1-1` (Explicit operational probability event for unheralded per-click joint non-failure in Section 1.1 & Theorem 2(1)):**
   - *Resolution:* Defined $p_{\text{win,unheralded}} := \min_{r \in \{B, C\}} \Pr[(\text{B clicks} \Rightarrow b = a) \wedge (\text{C clicks} \Rightarrow c = a) \mid r \text{ clicks}]$ explicitly in Section 1.1 and Theorem 2(1) (separating the two-receiver unheralded UE routing LP from single-receiver unheralded certified-deletion selective retention).

6. **`P1-2` (Separation of syndrome-free parallel MoE verification reach from syndrome-subtracted forward-decrypted noisy UE reach in `KT2`, `Figure 2(b)`, and `REPORT.md`):**
   - *Resolution:* Added exact `60`-digit `mpmath` roots of $D(\gamma \| \gamma_*) = h_2(\gamma)$ in `03_kill_tests.py` and `results.json` (`1.9590%` -> `249.96 km` for $K = 2$ `BB84`; `2.8256%` `TFKW13` -> `264.33 km` and `3.1328%` i.i.d. -> `267.85 km` for $K = 3$ All-Pauli), plotted the syndrome-assisted All-Pauli UE curve alongside identical-answer and non-identical ($\gamma_*/2$) syndrome-free MoE curves in `Figure 2(b)`, and reported both regimes plus `TFKW13` parallel-repetition reach (`324.14 km`) transparently across Table 3, Section 5, and `CLM-WS06-02`.

7. **`P1-3` (Three prose-vs.-JSON numeric sync discrepancies & unlogged 1D NA Chernoff tail value):**
   - *Resolution:* Logged `na_1d_chernoff_ub` in `03_kill_tests.py` (`tail_bound_verifications`), and synchronized `REPORT.md` identically to `30` $(\eta, \gamma)$ grid points in `02_solve.json` (plus `11` points in `03_kill_tests.json`), `4.99966` empirical $r = 5$ Monte Carlo mean (`1.52` SE), and exact $N_{\text{blk}} = 64, S \ge 183$ tail values (`9.98e-06` exact vs. `9.68e-04` 2D Markov-GF and `7.99e-03` 1D NA Chernoff, `8.26x` tightening).

8. **`P1-4` (Visual overlap of `Figure 3(a)` green callout box with the `r = 3` Codim-2 bar, plus legend clearance polish across `Figure 2` & `Figure 4(b)`):**
   - *Resolution:* Repositioned `Figure 3(a)`'s green callout box into open whitespace at `(1.94, 3.0e-2)` with `va="bottom"` above the Codim-2 and Codim-3 bars, widened `Figure 2(a)` (`ylim 0.685..1.025`) and `Figure 4(b)` (`ylim -0.18..5.45` with a 2-column top legend above `4.02%`) so zero callouts or legends touch any plotted bars or curves, and verified all 4 PNGs visually.

9. **`P2-1`, `P2-2` & `P2-3` (Microcanonical concentration step in Theorem 3(2), `arXiv:2607.02989` Section III.A Lemma 1 / Section IV numbering, `5 / 6` subset Schur-resolvent bound on $n = 2, M = 9$, `76`-certificate docstring, Python `==` tokens in figure legends, and Plain-Language Summary anti-jargon polish):**
   - *Resolution:* Added the explicit fixed-weight microcanonical concentration proof via Part (3)'s 2D bivariate GF at $u_0 = (1 - \epsilon)/\epsilon$ in Theorem 3(2); updated all `arXiv:2607.02989` section/lemma references (`Section III.A Lemma 1`, `Section IV`); added the exact subset Schur-resolvent bound `5 / 6 = 0.83333333` ($\lVert\Gamma\rVert = 4, \lvert\Theta\rvert = 9$) across `01_derive.py`, `02_solve.py`, `Figure 1(b)`, and Table 1; updated `03_kill_tests.py` docstring (`76` certificates); removed Python `==` tokens from `04_figures.py`; and stripped all symbolic equations and raw braces-in-backticks from `REPORT.md`.

***

## Round 2 (`c5181152-319d-48fe-a1f4-67fe88365a22`): `FAIL` (`1 P0, 4 P1, 3 P2`)

### Findings & Falsifiable Resolutions

1. **`P0-1` (Theorem 2(2) feasibility inequality placed $(1 - p_{\text{dark}})$ on the wrong side of $\frac{1}{2} - \gamma_{\text{crit}}$ vs. $\frac{1}{2} - \gamma_0$):**
   - *Defect:* Theorem 2(2) in `REPORT.md` wrote $(1 - p_{\text{dark}})(\frac{1}{2} - \gamma_{\text{crit}}) < \frac{1}{2} - \gamma_0$, which only guarantees $\eta_{\min} > 0$ (positive denominator) while allowing $\eta_{\min} \ge 1$ when $\gamma_{\text{eff}}(1, \gamma_0, p_{\text{dark}}) = \gamma_0(1 - p_{\text{dark}}) + \frac{1}{2} p_{\text{dark}} \ge \gamma_{\text{crit}}$.
   - *Resolution:* Added a symbolic `SymPy` proof in `01_derive.py` (`symbolic_one_minus_eta_min_feasibility_residual = 0`) establishing $1 - \eta_{\min} = \frac{(1 - p_{\text{dark}})(1/2 - \gamma_0) - (1/2 - \gamma_{\text{crit}})}{(1 - p_{\text{dark}})[(1/2 - \gamma_0) - (1/2 - \gamma_{\text{crit}})(1 - p_{\text{dark}})]}$, and replaced the condition in Theorem 2(2), its proof, and `CLM-WS06-01` (`REPORT.md`) with $\frac{1}{2} - \gamma_{\text{crit}} < (1 - p_{\text{dark}})(\frac{1}{2} - \gamma_0)$ (equivalently $\gamma_0(1 - p_{\text{dark}}) + \frac{1}{2}p_{\text{dark}} < \gamma_{\text{crit}}$), which simultaneously guarantees positive denominator and $0 < \eta_{\min} < 1$.

2. **`P1-1` (Explicit $m_C(1 - h_2(\delta + \nu)) \ge S_{\text{cap}} + 1$ hypothesis and OW vs. hashed IND distinction in Theorem 3(3)):**
   - *Resolution:* Added the explicit condition $m_C(1 - h_2(\delta + \nu)) \ge S_{\text{cap}} + 1$ ($k \ge 1$) to Theorem 3(3), its proof, and `CLM-WS06-01` in `REPORT.md` (noting explicitly that unhashed one-way guessing obeys $2^{-k} \le 2^{-(k+1)/2} = \frac{1}{2}\sqrt{2^{-k+1}}$ whenever $k \ge 1$, while 1-bit universal-2 hashed `IND` certified-deletion advantage satisfies $\frac{1}{2}\sqrt{2^{-k+1}}$ unconditionally via Leftover Hash), and added runtime assertions `assert k_min_ent >= 1.0` in `03_kill_tests.py`.

3. **`P1-2` (Protocol attribution of $D(\gamma \| \gamma_*) > h_2(\gamma)$ to `1sDI-QKD` key extraction / conservative asymmetric UE vs. symmetric two-pirate Search/GL-UE $D(0 \| \gamma_*) > h_2(\gamma)$, plus compiled theorem/corollary numbering in `arXiv:2611.09504`):**
   - *Resolution:* Added exact `60`-digit `mpmath` symmetric two-pirate Search/GL-UE thresholds $D(0 \| \gamma_*) = -\log_2(1 - \gamma_*) > h_2(\gamma)$ in `03_kill_tests.py` and `results.json` (`3.7018%` -> `273.25 km` at $K = 2$; `5.6504%` TFKW -> `285.98 km` and `6.3838%` i.i.d. -> `289.52 km` at $K = 3$); reframed $D(\gamma \| \gamma_*) > h_2(\gamma)$ (`1.9590%` -> `249.96 km` at $K = 2$; `2.8256%` TFKW -> `264.33 km` / `3.1328%` i.i.d. -> `267.85 km` at $K = 3$) accurately across `REPORT.md`, `03_kill_tests.py`, `results.json`, and `Figure 2(b)` as `1sDI-QKD` key extraction (`arXiv:2611.09504` Eq. 12 & Sec. 5) / conservative asymmetric syndrome-assisted UE; and corrected `arXiv:2611.09504` citations from `Theorems 1 & 3, Corollary 2` to `Theorems 3 & 5, Corollary 4` (accounting for shared `Lemma 1, 2` counter).

4. **`P1-3` (`0 + 5 = 5.000` Bell expectation on $M = 15$, universal `2/3` separable ceiling proof on $M = 9$, Werner cloning fidelity vs. shrinking factor, and `2607.21551` Sec. 1.1 attribution):**
   - *Resolution:* Corrected `1 + 5 = 6.000` to `0 + 5 = 5.000 < 6.4641` ($p_{\text{win}} = 2/3$) in `REPORT.md` Section 4.1; added the symbolic & analytical Cauchy-Schwarz proof $\lVert\vec{a}\rVert_1 \lVert\vec{b}\rVert_1 \le \sqrt{3}\cdot\sqrt{3} = 3 \implies p_{\text{win}}^{\text{sep}} \le 2/3$ across all product states and separable POVMs in `01_derive.py` and `REPORT.md`; stated both pure-state fidelity $\mathcal{F}_{1\to 2}(d) = \frac{d + 3}{2(d + 1)}$ and Bloch shrinking / simultaneous Pauli-UE probability $p_{\text{win}}^{\text{Werner}}(d) = \frac{d + 2}{2(d + 1)}$ in Section 1.3; and cited `2607.21551` Section 1.1 for constant-degree `NPA`/SOS while noting separately that `2607.21551` and `2607.21811` modeled lossless channels.

5. **`P1-4` (Sharpening Theorem 3(2)'s two-sided hyperplane rank-deficit bounds by removing the extraneous factor of $r$):**
   - *Resolution:* Proved pointwise $r - s \le 2^{r - s} - 1 = \#\{W < \mathbb{F}_2^r : \dim W = r - 1,\, U \le W\}$ in `01_derive.py` and `REPORT.md` Theorem 3(2), tightening the two-sided inequality to $(2^r - 1)\,2^{-2^{r-1}} - \binom{2^r - 1}{2} 2^{-3\cdot 2^{r-2}} \le r - \bar{s}_r(1/2) \le (2^r - 1)\,2^{-2^{r-1}}$ and proving $r - \bar{s}_r(1/2) \sim (2^r - 1)\,2^{-2^{r-1}}$ rigorously.

6. **`P2-1`, `P2-2` & `P2-3` (`3.99e-16` isometry residual sync, $\beta \le 0$ & twirling remark in Theorem 1(3), and `Figure 3(a)` / `Figure 4(a)` callout & legend clearance):**
   - *Resolution:* Synchronized `REPORT.md` Section 4.1 to `3.99e-16` (matching `02_solve.json`); added the Clifford + $B \leftrightarrow C$ swap twirling and $\beta \le 0 \implies \lambda \ge 1$ proof step in `01_derive.py` and `REPORT.md` Theorem 1(3); pointed `Figure 3(a)`'s arrow cleanly from `(1.88, 8.0e-2)` to the dominant `Hyperplane` (`28/128`) rank-deficient bar; and adjusted `Figure 4(a)` (`xlim 1.76..3.06`, `ylim 1e-24..0.8`, callout `y = 2.2e-1`) so every curve clears both the legend and callout frame completely.

***

## Round 3 (`23f81ee0-8076-4e99-a06a-98f38ed87cf8`): `FAIL` (`0 P0, 3 P1, 2 P2`)

### Findings & Falsifiable Resolutions

1. **`P1-1` (Explicit interior-x minimization proof for $0 < \beta < \beta_{\text{crit}}$ in Theorem 1(3)):**
   - *Defect:* Eliminating $y = \frac{1}{32 M s}$ with $s := x - \frac{1}{8M} + \beta\,2^{2n-1} > 0$ yields $\frac{\partial g_\beta}{\partial x} = 2 M - \frac{1}{32 M s^2} \ge 0 \iff s \ge \frac{1}{8M}$, so setting $x = x^*(\beta) = \frac{1}{8M} + \beta\,2^{n-1}$ minimizes $g_\beta(x)$ over $x \ge x^*(\beta)$ only for $\beta \ge \beta_{\text{crit}} := \frac{1}{8 M 2^{n-1}(2^n + 1)}$, leaving $0 < \beta < \beta_{\text{crit}}$ unproved in `REPORT.md`.
   - *Resolution:* Added symbolic `SymPy` proofs in `01_derive.py` and the full 3-subinterval analysis in `REPORT.md` Theorem 1(3): for $0 < \beta < \beta_{\text{crit}}$, the interior point $s = \frac{1}{8M}$ ($x_{\text{int}}(\beta) = \frac{1}{4M} - \beta\,2^{2n-1} > x^*(\beta)$) minimizes $g_\beta(x)$ over $x \ge x^*(\beta)$ with value $1 - \beta M 2^{2n} > 1 - \frac{2^n}{4(2^n + 1)} = \lambda_{\text{I}}(\beta_{\text{crit}}) > \frac{3}{4}$, while $\beta^*, \beta_{\max} > \beta_{\text{crit}}$ ensures $x = x^*(\beta)$ is exact throughout $[\beta_{\text{crit}}, \infty)$.

2. **`P1-2` (Dual-solver Choi-SDP verification of the `2/3` optimal covariant $B_\theta = C_\theta = Q_\theta$ cloner vs. `3/5` universal $d = 4$ Werner and `1/2` product $d = 2$ Werner cloners on $n = 2, M = 9$):**
   - *Resolution:* Implemented and verified all three coherent quantum cloners on $n = 2, M = 9$ ($\{X, Y, Z\}^{\otimes 2}$) in `02_solve.py` (`operator_npa_and_cloners.n2_tensor_pauli_m9`): (i) universal $d = 4$ symmetric Werner cloner (`0.60000000 = 3/5`), (ii) 2-fold tensor product of single-qubit $d = 2$ Werner cloners (`0.50000000 = 1/2`), and (iii) exact Choi-Jamiolkowski CPTP SDP for the ensemble-specific optimal fixed-observable ($B_\theta = C_\theta = Q_\theta$) coherent cloner solved by both `CLARABEL` and `SCS` (`0.66666667 = 2/3` to `< 1e-10`, logging raw `min_eig_choi_raw` and `trace_BC_residual = 0.0`). Exported both `2/3` and `3/5` quantities to `results.json` (`83` quantities) and distinguished them explicitly in `REPORT.md` Table 1, Section 4.1, and `CLM-WS06-02`.

3. **`P1-3` (Legend-box clearance above the green callout box in `Figure 3(a)`):**
   - *Resolution:* Widened `ax1.set_ylim(2e-10, 800.0)` and positioned `xytext=(1.92, 6.5e-2)` in `04_figures.py`, separating the `upper right` legend (`y > 10^1`) from both the `Full rank r` bars (`<= 1.0`) and the green callout box by over a decade of whitespace, and visually verified `fig3_projective_shortened_hamming_thresholds.png`.

4. **`P2-1` & `P2-2` (Missing space/comma in `Sec. 5, which` on `REPORT.md:178`, `Figure 4(a)` top-legend layout clearing lower-left PMF tails, and explicit SNSPD benchmark qualifier on `REPORT.md:189`):**
   - *Resolution:* Fixed `Sec. 5(which` to `Sec. 5, which` in `REPORT.md`; moved `Figure 4(a)`'s legend to a 2-column top header (`loc="upper center", ncol=2` inside `ylim(1e-19, 3.0e4)` with vertical reference lines bounded at `y <= 0.75`) so zero PMF curves or scatter markers pass behind the legend; and added the explicit SNSPD benchmark qualifier ($p_{\text{dark}} = 10^{-7}, \gamma_0 = 1\%$) with exact deltas (`+9.87` to `+12.85 km` MoE, `+12.73` to `+16.27 km` symmetric Search/GL-UE, `+14.37` to `+17.89 km` `1sDI` / asymmetric UE) in `REPORT.md` Section 4.2.

***

## Round 4 (`23a36a51-e1f4-406a-bda6-d65ab3ac76c1`): `FAIL` (`0 P0, 2 P1, 2 P2`)

### Findings & Falsifiable Resolutions

1. **`P1-1` (Exact full $2^M$ sign-pattern maximizer census `96 / 512` on $M = 9$ and `640 / 32,768` on $M = 15$ in `03_kill_tests.py` and `REPORT.md`):**
   - *Defect:* `03_kill_tests.py` looped over half-hypercubes (`1 << (M - 1)`) using strict `>` tie-breaking without counting tied maximizers, while `REPORT.md` quoted `144 / 512` on $M = 9$ (the true count of $\det(S) = -4$ sign matrices with $\lambda_{\max} = 5$ is `96 / 512`) and `64 / 32,768` on $M = 15$ (`64` counts only the local-Clifford `0.000`-ebit product-octahedral maximizers inside the full 2-qubit Clifford orbit of `640 / 32,768` maximizers).
   - *Resolution:* Upgraded `03_kill_tests.py` (`KT1`) to enumerate **all** $2^M$ sign vectors directly (`512` on $M = 9$ and `32,768` on $M = 15$), logging `maximizer_sign_pattern_count`, `unentangled_0ebit_maximizer_count`, `maximally_entangled_1ebit_maximizer_count`, and `entangled_nonbell_maximizer_count` with runtime assertions: `96 / 512` maximizers on $M = 9$ (all `96` with `1.000` ebits, `0` unentangled) and `640 / 32,768` maximizers on $M = 15$ (`64` unentangled `0.000`-ebit product-octahedral states, `576` entangling-Clifford images at `0.550048` ebits, and `0` `1.000`-ebit Bell states, confirming entanglement yields zero winning-probability gain over `0.000`-ebit product-octahedral broadcast on $M = 15$). Synchronized `REPORT.md` Section 4.1 identically.

2. **`P1-2` (Exact `65`-digit `mpmath` interior dual eigenvalue computation in `02_solve.py` and exact `(2K - 1) eps_dual + O(eps_dual^2)` objective slack formula in `REPORT.md`):**
   - *Defect:* `analytical_strict_interior_level1_dual_cert` in `02_solve.py` cast `Z_mat` to `float64` before `np.linalg.eigvalsh`, and `REPORT.md:203` wrote `+ 1e-7` for the objective slack whereas shifting both diagonal multipliers $x, y$ by $\varepsilon_{\text{dual}} = 10^{-7}$ shifts the dual objective $\frac{1}{4} + y + 2 K x$ by $(2K - 1)\varepsilon_{\text{dual}} + O(\varepsilon_{\text{dual}}^2)$ (`3.000002e-07` at $K = 2$ to `1.300000e-06` at $K = 7$).
   - *Resolution:* Evaluated the exact `65`-working-digit `mpmath` minimum eigenvalue across all four analytical invariant blocks of $Z_{K, \varepsilon}^*$ in `02_solve.py` (`min_eig_Z_interior_raw = float(min_eig_mp65)`, `min_eig_Z_interior_mp60_str`, cross-checked against full `float64` `eigvalsh` to `< 1e-13`), and updated `REPORT.md` Section 4.4 to report the exact $(2K - 1)\varepsilon_{\text{dual}} + O(\varepsilon_{\text{dual}}^2)$ objective slack (`3.000002e-07` to `1.300000e-06`).

3. **`P2-1` & `P2-2` (Balanced block partition $m_b \in \{\lfloor m_C / N_{\text{blk}} \rfloor, \lceil m_C / N_{\text{blk}} \rceil\}$ in Theorem 3(3) proof and `M = 9` Choi-cloner discrepancy aggregation in `02_solve.py`):**
   - *Resolution:* Specified the balanced block split $m_b \in \{\lfloor m_C / N_{\text{blk}} \rfloor, \lceil m_C / N_{\text{blk}} \rceil\}$ in Theorem 3(3)'s proof (`REPORT.md:121`), and included `abs(m9_cov_clar["opt_covariant_cloner_win"] - m9_cov_scs["opt_covariant_cloner_win"])` inside `max_clarabel_scs_diff` in `02_solve.py`.

***

## Round 5 (`e4ff57ed-8708-4925-bc1b-27568e52347a`): `PASS` (`0 P0, 0 P1, 1 P2`)

### 7-Axis Verification Verdict & Minor `P2` Comment Polish Applied

Cold adversarial `referee-critic` Round 5 independently verified all 7 formal physics & cryptography referee axes (`PASS`: **`0 P0, 0 P1, 1 P2`**) across `CHARTER.md`, `REPORT.md`, `REFEREE_AUDIT.md`, `01_derive.py`/`01_derive.json`, `02_solve.py`/`02_solve.json`, `03_kill_tests.py`/`03_kill_tests.json`, `04_figures.py`/`figures/fig1..fig4.png`, `results.json`, read-only `ledger/claims.json` (`CLM-WS06-RET-01` + staged `CLM-WS06-01`, `CLM-WS06-02`), and the full-text `.tex` corpus (`2607.21551.tex`, `2607.21811.tex`, `2607.02989.tex`, `2611.09504.tex`). The single optional `P2` polish item was also applied immediately:

1. **`P2-1` (Inline Python comment `Theorem 1 / Eq. 624` -> `Theorem 1 Eq. (3)` on `03_kill_tests.py:648`):**
   - *Polish Applied:* Updated the explanatory comment on `03_kill_tests.py:648` from `Eq. 624` (the `.tex` source line number) to `Theorem 1 Eq. (3)` (the compiled equation number in `arXiv:2607.02989`).
