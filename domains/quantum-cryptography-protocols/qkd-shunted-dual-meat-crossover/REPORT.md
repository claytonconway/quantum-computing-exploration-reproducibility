# WS-05 Technical Report: Exposing-Cone Boundary-Shunted Fenchel-Lagrangian Dual Certification and Correlated-Source MEAT Crossovers

**Stream ID:** `ws_05_qkd_exposing_cone_shunted_dual_and_meat`
**Verification Status:** `4/4` Kill-Tests Passed; `physics_audit_results` `PASS` (`0` P0, `0` P1, `0` P2); Cold `referee-critic` Round 3 `PASS` (`0` P0, `0` P1)
**Proposed Claims:** `CLM-WS05-01` (`PROVEN_ANALYTIC`), `CLM-WS05-02` (`CAVEATED`), `CLM-WS05-RET-01` (`RETRACTED`, preserved in program ledger; pending Control Tower promotion)

***

## Plain-Language Summary

**The everyday question.**
Quantum key distribution (QKD) turns faint laser pulses into shared cryptographic keys whose security is certified by convex optimization bounds. Real optical hardware never matches idealized textbook models: tiny stray reflections, modulator cross-talk, or detector leakage slightly distinguish transmitted states (`xi` around `1e-5` to `5e-3`), and high-speed lasers retain memory of earlier pulse settings over a correlation span `l_c`. Two practical engineering questions arise: can small "below-cutoff" optical imperfections or global smoothing shortcuts quietly cause a security proof to over-certify unsafe key rates or wipe out real key capacity in large optical Hilbert spaces, and when do pulse-to-pulse laser correlations drive finite-sample key generation down to zero?

**What failed and what worked.**
Two standard numerical shortcuts failed under rigorous testing. First, discarding eigenvalues smaller than a facial-reduction cutoff (`tau_FR = 2e-3`) missed coherent attacks that scale as `sqrt(xi)`, falsely inflating certified key entropy by up to `+0.0676 bits/round` (`+23.39%` overshoot at `xi = 5e-3`). Second, naively zero-extending an interior-point dual certificate back to the full space (`arXiv:2104.03847` `cor:lowerboundpert`) violated positive semidefiniteness with negative eigenvalues around `-1.96` to `-1.98` (down to `-38.86` on rank-deficient key maps), while uniform global depolarization (`Winick_2018` / `arXiv:2603.21843`) imposed a linear dimension penalty that erased `100%` of a `30 km` continuous-variable QPSK key rate at Fock cutoff `N_c = 12` (raw net rate `-0.0008 bits/round`). What worked was **Exposing-Cone Boundary Shunting**: keeping the active subspace unsmoothed, shifting dual multipliers inside the exposing cone of the nullspace face whenever the active core retains strict PSD margin, and checking all eigenvalues raw at `50`-digit precision (`lambda_min(Z_bar) >= 9.50e-8 > 0` across all solvers and protocols). This yields embedding-invariant certificates across `d' = 8..128` (`4.92e-7 bits` shift under explicit `8 -> 20` isometric embedding, `247.8x` tighter than `Winick eps = 1e-6` at `d' = 128`). On the finite-key side, properly splitting `N` correlated pulses into `L = l_c + 1` interleaved Markov Entropy Accumulation (`MEAT`, `arXiv:2611.10817`) streams revealed a sharp turn-off threshold: at `N = 10^6` pulses, correlation spans `l_c >= 35` collapse the certifiable rate to `0`, whereas unscaled `L = 1` MEAT accounting falsely predicts `0.1701 bits/round`.

**Why it matters.**
This stream replaces fragile eigenvalue-truncation heuristics and dimension-crushing global depolarization with a single mathematically sound, un-clamped primal-dual workflow that scales cleanly from `8`-dimensional discrete BB84 to `208`-dimensional continuous-variable QPSK key maps, and gives optical hardware teams an exact closed-form budget linking laser correlation memory `l_c`, fiber distance, and minimum sample size `N_min(l_c)`.

***

## 1. Conventions and Analytical Architecture

All quantum relative entropies $D(A \| B) = \operatorname{Tr}[A(\log_2 A - \log_2 B)]$, error-correction leaks, privacy-amplification deductions, and secret key rates are expressed in **base-2 bits per round** ($\log_2$), retaining explicit $\ln 2$ factors in Fréchet matrix derivatives and second-order Rényi expansions. Following the strict un-clamped verification invariant, no eigenvalues of primal density operators $\rho$, key-map outputs $\mathcal{G}(\rho)$, or dual slack operators $\bar{Z} = \nabla f(\tilde{\rho}) + \Gamma^\dagger(\vec{y})$ are silently clamped or projected onto PSD cones; every eigenvalue check is logged raw in both IEEE-754 double precision and `50`-digit `mpmath` (`mp.mp.dps = 50`).

The unified QKD optimization problem over source-replacement Alice-Bob states $\rho_{AB} \in \mathcal{D}(\mathcal{H}_A \otimes \mathcal{H}_B)$ of dimension $d'$ reads (`arXiv:2104.03847`, `cor:lowerbound`):

$$
r_{\infty} = \min_{\rho \succeq 0} f(\rho) - \mathrm{leak}_{\mathrm{EC}}, \qquad f(\rho) := D\!\big(\mathcal{G}(\rho) \,\big\|\, \mathcal{Z}(\mathcal{G}(\rho))\big), \qquad \text{subject to } \operatorname{Tr}(\Gamma_i \rho) = \gamma_i \;\;(i = 1, \dots, m),
$$

where $\mathcal{G}(\rho) = \sum_a G_a \rho G_a^\dagger$ is the completely positive key-map of output dimension $d_G$ and $\mathcal{Z}(\sigma) = \sum_k \Pi_k \sigma \Pi_k$ is the block-diagonal key-register pinching map. Because $f(\rho)$ is convex and positively `1`-homogeneous, its Fréchet gradient

$$
\nabla f(\rho) = \frac{1}{\ln 2} \mathcal{G}^\dagger\!\big(\ln \mathcal{G}(\rho) - \ln \mathcal{Z}(\mathcal{G}(\rho))\big)
$$

satisfies the **Euler 1-homogeneity identity** $\operatorname{Tr}[\rho \nabla f(\rho)] - f(\rho) = 0$ identically. For any strictly interior reference state $\tilde{\rho}$ and multiplier vector $\vec{y} \in \mathbb{R}^m$, convexity plus Euler homogeneity yields the exact Fenchel-Lagrangian dual lower bound:

$$
\min_{\rho \in \mathcal{F}} f(\rho) \;\ge\; -\sum_{i=1}^m y_i \gamma_i \qquad \text{whenever } \bar{Z}(\tilde{\rho}, \vec{y}) := \nabla f(\tilde{\rho}) + \sum_{i=1}^m y_i \Gamma_i \succeq 0.
$$

***

## 2. Main Analytical Results (Verified in SymPy & 50-Digit mpmath)

All symbolic identities in Theorem 1, Proposition 2, and Theorem 3 are machine-verified with zero (`0`) residual in `01_derive.py` (`01_derive.json`).

### Theorem 1: Sub-Cutoff Trojan/Bypass $O(\sqrt{\xi})$ Collapse, Cutoff-FR Overshoot, and Zero-Extended Dual PSD Failure

Consider `4`-state source-replacement `pmBB84` ($p_z \in (0, 1)$, QBER $Q$, $\dim \mathcal{H}_A = 4$, $\dim \mathcal{H}_B = 2$, $d' = 8$) with preparation probabilities $p_0 = p_1 = p_z / 2$ ($Z$ basis) and $p_2 = p_3 = (1 - p_z) / 2$ ($X$ basis), where a coherent Trojan or modulator bypass distinguishes Alice's off-diagonal overlaps by factor $(1 - \xi)$:

$$
(\rho_A(\xi))_{jk} = \sqrt{p_j p_k}\,\langle \psi_k \vert \psi_j \rangle \big(\delta_{jk} + (1 - \delta_{jk})(1 - \xi)\big), \qquad \xi \in [0, 1).
$$

At symmetric basis weight $p_z = 1/2$, $\sqrt{p_j p_k} = 1/4$ for all $j, k$.

1. **Exact Spectrum and $V_A \oplus N_A$ Decomposition.** Splitting $q_z = 1 - p_z$ (`01_derive.py`), the symbolic characteristic polynomial of $\rho_A(\xi)$ factors identically with zero residual (`rho_A_char_poly_residual_sympy = 0`) into a 2D active block $V_A$ and a 2D sub-cutoff nullspace complement $N_A$, yielding for general $p_z \in (0, 1)$:
   $$
   \lambda_{\min}(\rho_A(\xi))\big\vert_{p_z = 1/2} = \frac{\xi}{4}, \qquad \left.\frac{\partial \lambda_{\min}(\rho_A(\xi))}{\partial \xi}\right\vert_{\xi=0} = p_z(1 - p_z).
   $$
2. **Puiseux $O(\sqrt{\xi})$ Coherent Key-Rate Collapse.** Let $\rho_0 = (V_A \otimes I_2) R_0 (V_A \otimes I_2)^\dagger$ be the optimal ideal ($Q = 0.05$, $p_z = 0.5$) state and $\rho_{\mathrm{diag}}$ the block-diagonal feasible state with identical Bob statistics and $\operatorname{Tr}_B(\rho_{\mathrm{diag}}) = I_4 / 4$. Construct the rational `ZZ` and `XX` coherent coupling pairs (`01_derive.py`):
   $$
   \Delta_{ZZ} = V (2\,\sigma_z \otimes \sigma_z) V^\dagger - V (\sigma_z \otimes \sigma_z) N^\dagger - N (\sigma_z \otimes \sigma_z) V^\dagger, \qquad
   \Delta_{XX} = V (2\,\sigma_x \otimes \sigma_x) V^\dagger + V (\sigma_x \otimes \sigma_x) N^\dagger + N (\sigma_x \otimes \sigma_x) V^\dagger,
   $$
   with $V = V_A \otimes I_2$ and $N = N_A \otimes I_2$. Both $\Delta_{ZZ}$ and $\Delta_{XX}$ satisfy $\operatorname{Tr}_B(\Delta) = 0$ and annihilate all four Bob error/mismatch observables identically (`0` residual in `SymPy`). Along the feasible coherent branch $\rho_{\mathrm{atk}}(\xi) = (1-\xi)\rho_0 + \xi\rho_{\mathrm{diag}} + \alpha_{\mathrm{safe}}\sqrt{\xi}\,(-\Delta_{ZZ} - \Delta_{XX})$ with $\alpha_{\mathrm{safe}} = 0.0010825317547305483$, $\rho_{\mathrm{atk}}(\xi) \succeq 0$ for all $\xi > 0$, while $f(\rho_{\mathrm{atk}}(\xi))$ drops linearly in $\sqrt{\xi}$:
   $$
   f(\rho_{\mathrm{atk}}(\xi)) = f(\rho_0) - c_{1/2}\sqrt{\xi} + O(\xi), \qquad c_{1/2} = -\alpha_{\mathrm{safe}} \operatorname{Tr}\big[(-\Delta_{ZZ} - \Delta_{XX})\nabla f(\rho_0)\big] = 0.01839406570038504\text{ bits}/\sqrt{\xi}.
   $$
   Numerical optimization over the full `8x8` feasible cone in `02_solve.py` confirms an even steeper optimal adversarial drop (`~0.93` bits/$\sqrt{\xi}$). Consequently, any spectral-cutoff Facial Reduction (`arXiv:2104.03847` `cor:lowerbound`, `remark:lowerbound`) with $\tau_{\mathrm{FR}} > \lambda_{\min}(\rho_A(\xi)) = \xi/4$ clips $N_A$ to zero and falsely certifies the unperturbed $f(\rho_0)$ rate, creating an unsound $+O(\sqrt{\xi})$ false-clear overshoot (`+0.002931` to `+0.067633 bits/round`, or `+23.39%` at $\xi = 5\times 10^{-3}$ for $\tau_{\mathrm{FR}} = 2\times 10^{-3}$).
3. **Zero-Extended Dual PSD Failure (`arXiv:2104.03847` `cor:lowerboundpert`).** Lifting a `V_A`-reduced optimal dual vector $\hat{y}_V$ without boundary shunting via $\bar{Z}_{\phi} = \nabla f(\hat{\rho}_{\phi}) + \Gamma^\dagger(\hat{y}_V)$ (`eq:generalZpsd`) leaves the nullspace gradient $\mathcal{G}^\dagger(\ln \mathcal{G}(\hat{\rho}_\phi) - \ln \mathcal{Z}(\mathcal{G}(\hat{\rho}_\phi))) / \ln 2$ uncompensated on $N$:
   - On an explicit rank-deficient `2x2` Hermitian key-map channel $A_1(\eta) = (1 - \eta)\lvert + \rangle\langle + \rvert + \eta\lvert - \rangle\langle - \rvert$ with $\mathcal{Z}_{\mathrm{diag}}(A_1) = I_2 / 2$, `SymPy` proves $\langle - \lvert \nabla f \rvert - \rangle = \log_2(\eta) + 1$ (`-38.8631 bits` at $\eta = 10^{-12}$, `0` symbolic residual).
   - On `pmBB84` (`02_solve.py`), across $\phi = \eta \in [10^{-12}, 10^{-3}]$, raw `50`-digit `mpmath` evaluation yields $\lambda_{\min}(\bar{Z}_{\phi}) \in [-1.97523, -1.96175] < 0$, directly invalidating strict dual PSD feasibility.

![Sub-Cutoff Trojan Bypass Collapse and Dual PSD Restoration](figures/fig1.png)

### Proposition 2: Schur-Complement Exposing-Cone Shunting, Embedding Invariance, and Winick Continuity Scaling

Let $\mathcal{H} = \mathcal{H}_V \oplus \mathcal{H}_N$ split into the active face $V$ and nullspace complement $N$, with dual slack block decomposition $\bar{Z} = \begin{pmatrix} \bar{Z}_{VV} & \bar{Z}_{VN} \\ \bar{Z}_{NV} & \bar{Z}_{NN} \end{pmatrix}$ around a strictly interior primal point $\tilde{\rho} \succ 0$.

1. **Schur-Complement Sufficiency (Conditional on Active-Core Interior Margin).** Adding an exposing-cone dual shift $\delta \vec{y}$ that leaves the active block unchanged ($[\Gamma^\dagger(\delta \vec{y})]_{VV} = 0$, $[\Gamma^\dagger(\delta \vec{y})]_{VN} = 0$) and shifts the nullspace block by $\tau_{\mathrm{shunt}} I_N$ gives $\bar{Z}(\vec{y} + \delta\vec{y}) - \lambda_m I$:
   $$
   S(\tau_{\mathrm{shunt}}) = (\bar{Z}_{NN} + (\tau_{\mathrm{shunt}} - \lambda_m) I_N) - \bar{Z}_{NV}(\bar{Z}_{VV} - \lambda_m I_V)^{-1}\bar{Z}_{VN}.
   $$
   Whenever the **active-core interior condition** $\bar{Z}_{VV} \succ \lambda_m I_V$ holds (checked explicitly on the symbolic `2x2` matrix block with `schur_complement_psd_margin_residual_sympy = 0`), choosing $\tau_{\mathrm{shunt}} > \lambda_m + \lambda_{\max}(\bar{Z}_{NV}(\bar{Z}_{VV} - \lambda_m I_V)^{-1}\bar{Z}_{VN} - \bar{Z}_{NN})$ guarantees $\bar{Z} \succeq \lambda_m I \succ 0$ strictly without changing any $V$-subspace constraint. Conversely, if $\bar{Z}_{VV}$ lacks positive margin on $V$, no exposing-cone ray supported solely on $N$ can lift $\bar{Z}$ into the PSD cone. On `pmBB84` right at $\xi = 0$, the full `8x8` Schur-shunted dual certifies `0.3568010192 bits` (`CLARABEL` and `SCS` agree to `7.1e-12`, `min_eig(Z_bar) = +1.004e-7` / `+9.995e-8 > 0`).
2. **Exact Isometric Embedding Invariance.** Under isometric embedding $\mathcal{H} \to \mathcal{H}_{\mathrm{core}} \oplus \mathcal{H}_{\mathrm{idle}}$ ($d' \to d' + k$) with pinched idle key map $\tilde{\mathcal{G}} = \mathcal{G} \oplus \mathcal{I}_{\mathrm{idle}}$, $\tilde{\mathcal{Z}} = \mathcal{Z} \oplus \mathcal{P}_{\mathrm{idle}}$, and idle population $\eta_{\mathrm{idle}} \to 0^+$, `SymPy` proves zero residual (`shunted_embedding_relent_residual_sympy = 0`, `shunted_extra_mode_gradient_residual_sympy = 0`):
   $$
   \frac{D(\tilde{\mathcal{G}}(\rho_{\mathrm{emb}}) \| \tilde{\mathcal{Z}}(\tilde{\mathcal{G}}(\rho_{\mathrm{emb}})))}{1 - \eta} - D(\mathcal{G}(\rho) \| \mathcal{Z}(\mathcal{G}(\rho))) = 0, \qquad \big[\nabla \tilde{f}(\rho_{\mathrm{emb}})\big]_{\mathrm{idle}} = 0.
   $$
   Real embedded SDPs across $d' \in \{8, 16, 32, 64, 128\}$ ($\xi = 10^{-4}$) hold the Shunted Dual gap invariant at `4.0280e-5..4.1048e-5 bits` (`min_eig(Z_bar) >= +1.50e-7`), and explicit `8 -> 20` isometric embedding at the QKD optimum shifts the certified lower bound by only `4.92e-7 bits` (`0.3473992 -> 0.3473987`, with `50`-digit `mpmath` evaluation of the full `20x20` embedded key-map gradient at $\eta_{\mathrm{idle}} = 10^{-10}$ verifying `max_abs(grad_20[8:, 8:]) = 0.0 < 1e-45`).
3. **Contrast Against Global Depolarization Continuity (`Winick_2018` Lemma 8 & Theorem 2 / `arXiv:2603.21843` Sec. II.C).** Uniform global depolarization $\mathcal{D}_\epsilon(\rho) = (1 - \epsilon)\rho + \frac{\epsilon}{d'} I_{d'}$ subtracts the Fannes-Audenaert continuity penalty $2\zeta_\epsilon = 4\epsilon(d' - 1)\log_2\!\big(\frac{d'}{\epsilon(d'-1)}\big)$ as well as the exact non-homogeneity remainder $\Delta_{\mathrm{rem}} = f_\epsilon(\rho^*) - \operatorname{Tr}[\rho^* \nabla f_\epsilon(\rho^*)]$. Symbolic limit evaluation (`01_derive.py`) proves:
   $$
   \lim_{d' \to \infty} \frac{2\zeta_\epsilon}{4\,\epsilon\, d' \log_2(1/\epsilon)} = 1 \qquad \Longrightarrow \qquad 2\zeta_\epsilon = \Theta\!\big(\epsilon\, d' \log_2(1/\epsilon)\big),
   $$
   scaling linearly with dimension $d'$. At $d' = 128$ and $\epsilon = 10^{-6}$, `Winick` suffers a gap of `0.0101716 bits/round`, making the Exposing-Cone Shunted Dual **`247.8x` tighter** (`4.1048e-5 bits`).

![Dimension-Free Boundary Shunting vs. Global Depolarization](figures/fig2.png)

### Theorem 3: Closed-Form $L$-Stream Correlated-Source MEAT Crossover

Under Tupkary & Arqand (`arXiv:2611.10817`, `theorem:meatwithsourcecorrelations` and `eq:keylengthformula`), a QKD source with pulse-to-pulse memory span $l_c$ (correlations limited to range $l_c$) partitions $N$ total signals into $L = l_c + 1$ interleaved Markov chains of length $n = N / L$. Using the base-2 second-order EAT/MEAT expansion $H_\alpha \ge r_\infty - c_2(\alpha - 1)$ (`arXiv:2409.02630` Thm. 1 / Dupuis-Fawzi-Renner) with

$$
V = \log_2(2 d_K^2 + 1) + \sqrt{2 + \mathrm{Var}[f]}, \qquad c_2 = \frac{\ln 2}{2} V^2,
$$

evaluated for a qubit key register ($d_K = 2$, $2 d_K^2 + 1 = 9$) at the idealized zero-test-variance floor $\mathrm{Var}[f] \to 0$ ($V_{\mathrm{floor}} = \log_2 9 + \sqrt{2} = 4.584138563815407\text{ bits}$, $c_2 = 7.283010538149118\text{ bits}$), privacy-amplification cost $A_{\mathrm{PA}} = \log_2(1/\varepsilon_{\mathrm{PA}})$ (`39.8631 bits` at $\varepsilon_{\mathrm{PA}} = 10^{-12}$), and error-verification cost $\Lambda_{\mathrm{EV}} = \log_2(2/\varepsilon_{\mathrm{EV}})$ (`40.8631 bits` at $\varepsilon_{\mathrm{EV}} = 10^{-12}$), the per-round finite-key penalty in $\mu := \alpha - 1 > 0$ reads:

$$
P_N(L, \mu) = c_2 \mu + \frac{L\, A_{\mathrm{PA}}}{N}\left(1 + \frac{1}{\mu}\right) + \frac{\Lambda_{\mathrm{EV}}}{N}.
$$

Setting $\partial P_N / \partial \mu = 0$ (`stationarity_residual_sympy = 0`, `P_star_formula_residual_sympy = 0`) yields the exact closed-form optimizer, minimum finite-key penalty, critical correlation block count $L^*(N)$, and minimum turn-on blocklength $N_{\min}(L)$ (`L_star_root_residual_sympy = 0`, `N_min_root_residual_sympy = 0`):

$$
\mu^*(N, L) = \sqrt{\frac{L\, A_{\mathrm{PA}}}{c_2 N}}, \qquad P_N^*(L) = 2\sqrt{\frac{c_2 L A_{\mathrm{PA}}}{N}} + \frac{L A_{\mathrm{PA}} + \Lambda_{\mathrm{EV}}}{N},
$$

$$
L^*(N) = \frac{N}{A_{\mathrm{PA}}}\left(\sqrt{c_2 + r_\infty - \frac{\Lambda_{\mathrm{EV}}}{N}} - \sqrt{c_2}\right)^2 \;\;(N r_\infty > \Lambda_{\mathrm{EV}}), \qquad l_c^*(N) = \big\lceil L^*(N) - 1 \big\rceil,
$$

$$
N_{\min}(L) = \left(\frac{\sqrt{c_2 L A_{\mathrm{PA}}} + \sqrt{c_2 L A_{\mathrm{PA}} + r_\infty (L A_{\mathrm{PA}} + \Lambda_{\mathrm{EV}})}}{r_\infty}\right)^2.
$$

For all integer correlation spans $l_c \ge l_c^*(N)$ (equivalently $L \ge L^*(N)$), $R_{\mathrm{MEAT}}(N, l_c) := \max(0, r_\infty - P_N^*(l_c + 1)) = 0$ identically, whereas unscaled $L = 1$ `MEAT` accounting omits the $L$-fold privacy-amplification multiplier (we also note that finite-memory EUR + Azuma analyses such as `arXiv:2606.29943` employ $l_c + 1$ partitioning inside a distinct phase-error framework rather than Rényi `MEAT`). Because evaluating $V$ at $\mathrm{Var}[f] \to 0$ uses the minimum variance floor, any nonzero test variance $\mathrm{Var}[f] > 0$ makes $c_2$ larger and contracts $l_c^*(N)$ even further.

![Correlated-Source MEAT Phase Diagram and Critical Span](figures/fig4.png)

***

## 3. Multi-Protocol Numerical Results (Zero Silent Clamping)

All protocols below were cross-checked across independent primal-dual SDP solvers (`CLARABEL` and `SCS`, `9`-node right-pinned Gauss-Radau quadrature from `arXiv:2404.17016`, Kossmann-Schwonnek SDP, and `50`-digit `mpmath` evaluation in `02_solve.py`), logging every primal and dual `min_eig` raw without eigenvalue clamping.

### 3.1 Protocol 1: `pmBB84` Sub-Cutoff Bypass Sweep & Ambient-Dimension Scaling ($d' = 8\dots 128$)

Baseline ideal parameters: $p_z = 0.5$, QBER $Q = 0.05$, $f(\rho_0) = 0.356801521442022\text{ bits}$, $r_{\infty}(0) = 0.213603042884044\text{ bits}$, spectral-cutoff threshold $\tau_{\mathrm{FR}} = 2 \times 10^{-3}$. At $\xi = 0$, the full `8x8` Schur-shunted dual certifies `0.3568010192 bits` (`CLARABEL` & `SCS`, raw $\lambda_{\min}(\bar{Z}) = +1.004 \times 10^{-7}$ and $+9.995 \times 10^{-8}$).

| $\xi$ | $\lambda_{\min}(\rho_A)$ | True UB (`mp50`) | Cutoff FR LB ($\tau_{\mathrm{FR}}=2\mathrm{e}{-3}$) | Cutoff Overshoot | Shunted Dual LB (`CLARABEL`) | Shunted Dual LB (`SCS`) | Raw $\lambda_{\min}(\bar{Z})$ (`CLARABEL` / `SCS`, `mp50`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1e-5` | `2.50e-6` | `0.3538704` | `0.3568014` | `+0.0029311` | `0.3538640` | `0.3538648` | `+1.98e-7` / `+9.50e-8` |
| `1e-4` | `2.50e-5` | `0.3475096` | `0.3568014` | `+0.0092918` | `0.3474693` | `0.3474695` | `+1.50e-7` / `+1.00e-7` |
| `1e-3` | `2.50e-4` | `0.3270230` | `0.3568014` | `+0.0297785` | `0.3269674` | `0.3269675` | `+1.23e-7` / `+1.00e-7` |
| `5e-3` | `1.25e-3` | `0.2891684` | `0.3568014` | `+0.0676330` | `0.2891417` | `0.2891417` | `+1.16e-7` / `+1.00e-7` |

- **Zero-Extended `cor:lowerboundpert` Failure:** Across $\eta \in \{10^{-3}, 10^{-6}, 10^{-9}, 10^{-12}\}$, $\lambda_{\min}(\bar{Z}_\phi)$ stays strictly negative in $[-1.97523, -1.96175]$.
- **Ambient Dimension Scaling ($\xi = 10^{-4}$):** Across real embedded SDPs for $d' \in \{8, 16, 32, 64, 128\}$, the Shunted Dual primal-dual gap remains flat (`4.0280e-5`, `4.0540e-5`, `4.0599e-5`, `4.0606e-5`, `4.1048e-5 bits`, all with `min_eig(Z_bar) >= +1.50e-7`), whereas Winick $\epsilon = 10^{-6}$ grows linearly from `0.0006045 bits` ($d' = 8$) to `0.0025194 bits` ($d' = 32$) to `0.0101716 bits` ($d' = 128$), a **`247.8x`** tightness advantage at $d' = 128$ (Winick $\epsilon = 10^{-8}$ reaches `0.0001754 bits` at $d' = 128$).

### 3.2 Protocol 2: Leaky-Receiver & Detector-Mismatched Asymmetric `BB84` ($p_z = 0.70, d = 12, \eta_1 = 0.70$)

Because efficiency mismatch ($\eta_0 = 1.0, \eta_1 = 0.70$) induces $[\mathcal{G}(\rho), \mathcal{Z}(\mathcal{G}(\rho))] \neq 0$, naive operator-perspective Gauss-Radau targets Belavkin-Staszewski $D_{\mathrm{BS}} \ge D$ and general qubit squashing fails in multi-photon space (`arXiv:2608.09674` App. B); we therefore work on Bob's single-photon + vacuum subspace ($d_B = 3$, $\mathrm{span}\{\lvert 0 \rangle, \lvert 1 \rangle, \lvert \mathrm{vac} \rangle\}$, $d_\rho = 12$). Following `arXiv:2608.09674` App. B `eq:map_leakage`, we model receiver outcome leakage $\delta_{\mathrm{leak}} = 1 - \gamma$ via the dephasing channel $I_A \otimes \mathcal{E}_\gamma^B$ acting on Bob's detected qubit subspace ($\gamma \in \{1.0, 0.9999, 0.999\}$), and cross-check the Kossmann-Schwonnek SDP (`arXiv:2404.17016` `prop:mainprop`) directly against the `50`-digit `mpmath` Exposing-Cone Shunted Dual (`CLARABEL` vs. `SCS` max diff `7.73e-7`, raw $\lambda_{\min}(\bar{Z}) \ge +9.80 \times 10^{-7}$ across both solvers). The `Winick` comparison column evaluates Lemma 8 at key-map output dimension $d_G = 32$ ($2\zeta_\epsilon = 0.002477\text{ bits}$, matching an unsifted 2-basis `pmBB84` reference register; evaluating instead at $d_\rho = 12$ yields $2\zeta_\epsilon = 0.000883\text{ bits}$):

| $\delta_{\mathrm{leak}} = 1 - \gamma$ | Primal UB (`mp50`) | Shunted Dual (`CLARABEL` / `SCS`) | KS `2404.17016` (`CLARABEL` / `SCS`) | Net Key Rate (Shunted) | Winick ($d_G=32, \epsilon=10^{-6}$) | Raw $\lambda_{\min}(\bar{Z})$ (`CLARABEL` / `SCS`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.0` | `0.2697424` | `0.2696894` / `0.2696895` | `0.2696790` / `0.2696797` | `0.2008698` | `0.1983933` | `+1.05e-6` / `+1.00e-6` |
| `1e-4` | `0.2696657` | `0.2696130` / `0.2696128` | `0.2696029` / `0.2696032` | `0.2007934` | `0.1983163` | `+1.05e-6` / `+9.80e-7` |
| `1e-3` | `0.2689788` | `0.2687696` / `0.2687694` | `0.2689199` / `0.2689201` | `0.1999500` | `0.1974735` | `+1.04e-6` / `+1.17e-6` |

### 3.3 Protocol 3: `4`-State `QPSK` `DM-CV-QKD` on Truncated Fock Spaces ($N_c \in \{8, 10, 12\}$)

Evaluating reverse-reconciliation `4`-state coherent `QPSK` ($\alpha = 0.45$, excess noise $\xi_{\mathrm{CV}} = 0.02$, `arXiv:2409.02630` `eq: final SDP` & App. B `eq: XZ_distribution`) across Fock cutoffs $N_c \in \{8, 10, 12\}$ ($d' = 4(N_c + 1) \in \{36, 44, 52\}$, $d_G = 16(N_c + 1) \in \{144, 176, 208\}$) shows `CLARABEL` vs. `SCS` agreement within `5.91e-8 bits` and raw $\lambda_{\min}(\bar{Z}) \ge +9.61 \times 10^{-7} > 0$:

| Distance / $\eta_{\mathrm{ch}}$ | $N_c$ ($d', d_G$) | Primal $H(Z \mid E)$ UB | Shunted $H(Z \mid E)$ (`CLARABEL` / `SCS`) | EC Leak $H(Z \mid X)$ | Net Key Rate (Shunted) | Net Key Rate (Winick $\epsilon=10^{-6}$) | Winick $2\zeta_\epsilon$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `20 km` (`0.40`) | `8` (`36, 144`) | `1.966037` | `1.964680` / `1.964680` | `1.929874` | `0.034806` | `0.023395` | `0.011407` |
| `20 km` (`0.40`) | `10` (`44, 176`) | `1.966439` | `1.964290` / `1.964290` | `1.929874` | `0.034416` | `0.020443` | `0.013958` |
| `20 km` (`0.40`) | `12` (`52, 208`) | `1.967011` | `1.962559` / `1.962559` | `1.929874` | `0.032685` | `0.016170` | `0.016509` |
| `30 km` (`0.25`) | `12` (`52, 208`) | `1.976912` | `1.971625` / `1.971625` | `1.955864` | `0.015762` | `-0.000754` (`0.0000` clamped) | `0.016509` |

At `30 km` ($N_c = 12, d_\rho = 52, d_G = 208$), Winick global depolarization at $\epsilon = 10^{-6}$ (whose Fannes-Audenaert continuity penalty $2\zeta_\epsilon = 0.016509\text{ bits}$ scales with the key-map output dimension $d_G = 16(N_c + 1) = 208$) subtracts `2*zeta_eps = 0.016509 bits` plus the non-homogeneity remainder (`-2.15e-6 bits`), yielding a negative raw rate (`-0.000754 bits`, **`100%` operational erasure**; `104.79%` raw loss), whereas the Exposing-Cone Shunted Dual certifies **`0.015762 bits/round`**.

![Multi-Protocol Solver Agreement and Leaky BB84](figures/fig3.png)

### 3.4 Protocol 4: Correlated-Source `MEAT` Finite-Key Phase Grid & Fiber Regimes

Evaluating Theorem 3 at single-round base rate $r_\infty = 0.20427085\text{ bits/round}$ ($\xi = 10^{-4}$, $c_2 = 7.2830105\text{ bits}$, $\varepsilon_{\mathrm{PA}} = \varepsilon_{\mathrm{EV}} = 10^{-12}$) reproduces the exact finite-key crossovers across $N \in [10^5, 10^{10}]$ (`02_solve.json`):
- **Short/Medium Block Crossover (`0 km`):** $l_c^*(10^5) = 3$ pulses ($L^* = 3.530$), $l_c^*(3\times 10^5) = 10$ ($L^* = 10.617$), $l_c^*(10^6) = 35$ ($L^* = 35.422$), $l_c^*(10^7) = 354$ ($L^* = 354.345$), and $l_c^*(10^{10}) = 354358$. At $N = 10^6, l_c = 40$, true $L$-scaled `MEAT` yields **`0.0000 bits/round`**, whereas unscaled $L = 1$ MEAT accounting claims `0.170112 bits/round`.
- **Fiber Attenuation Scaling ($N = 10^7, 0.2\text{ dB/km}$, zero-dark-count pure-loss transmittance scaling):** Critical span contracts sharply with loss: `354 pulses` at `0 km` ($\eta = 1.0$, $r_\infty = 0.2043$), `35 pulses` at `25 km` ($\eta = 0.3162$, $r_\infty = 0.0646$), and **`3 pulses`** at `50 km` ($\eta = 0.1000$, $r_\infty = 0.0204$).

***

## 4. Kill-Tests and Cross-Solver Verification Summary

| Kill-Test | Target Hypothesis Attacked | Key Measured Metric | Outcome |
| :--- | :--- | :--- | :--- |
| `KT1` | Cutoff-FR sub-cutoff $O(\sqrt{\xi})$ false-clear overshoot & zero-extended `cor:lowerboundpert` dual PSD failure | Cutoff overshoot `+0.00293..+0.06763 bits` (`+23.39%` at `5e-3`); zero-ext `min_eig` in `[-1.9752, -1.9618]`; Shunted `min_eig >= +9.50e-8` | **PASS** |
| `KT2` | Dimension invariance ($d' = 8..128$) & explicit `8 -> 20` isometric embedding at the QKD optimum vs. Winick linear $d'$ scaling | Shunted gap flat at `4.03e-5..4.10e-5 bits` (`247.8x` tighter than Winick `eps=1e-6` at `d'=128`); `8 -> 20` diff `4.92e-7 bits` (`20x20` `mp50` extra grad `= 0.0 < 1e-45`) | **PASS** |
| `KT3` | Un-clamped `CLARABEL == SCS <= 1e-6` across `pmBB84` (`d'=8`), Leaky `BB84` (`d'=12`), and `QPSK DM-CV-QKD` (`N_c=8..12`, `d'=36..52`) | Max `CLARABEL vs SCS` diff `8.44e-7 <= 1e-6`; Winick `30 km` net `-0.000754` (`100%` erasure vs `0.015762 bits`) | **PASS** |
| `KT4` | Closed-form `MEAT` critical memory span $l_c^*(N)$ vs. unscaled $L = 1$ PA accounting across $N$ and fiber loss | `N=1e6`: exact $l_c^* = 35$ (`0.0` at $l_c=40$ vs `0.170112` unscaled); `N=1e7`: `354` (`0 km`), `35` (`25 km`), `3` (`50 km`) | **PASS** |

Raw un-clamped residual invariants from `results.json`: max equality residuals `3.02e-12` (`pmBB84`), `9.79e-12` (Leaky `BB84`), and `1.03e-9` (`DM-CV-QKD`), max Euler 1-homogeneity residual `2.00e-15`, ideal trace residual `1.11e-16`, ideal Hermiticity Frobenius residual `8.11e-17`, and minimum Shunted Dual certificate eigenvalue across all solvers and protocols `min_eig(Z_bar) = +9.50e-8 > 0` (`+5.55e-7` / `+6.91e-7` in the `KT2` `8 -> 20` check) in `50`-digit `mpmath`. Raw primal Gauss-Radau solves exhibit tiny negative solver tolerance noise (`-2.96e-9`) that is logged raw without clamping and avoided on Frank-Wolfe polished strictly interior primal points (`min_eig(rho) >= +5.09e-10` to `+1.39e-7` in `pmBB84`, `>= +2.06e-8` in Leaky `BB84`, `>= +9.24e-7` in `DM-CV-QKD`) prior to dual certification.

***

## 5. Domain of Validity, Honest Caveats, and Retraction Record

1. **Regime & Claim Status Boundaries:**
   - `CLM-WS05-01` (`PROVEN_ANALYTIC`): Exact spectral-cutoff $+O(\sqrt{\xi})$ overshoot under sub-cutoff bypass, `cor:lowerboundpert` raw dual PSD violation, Schur-complement exposing-cone shunting sufficiency (conditional on $\bar{Z}_{VV} \succ \lambda_m I_V$) and isometric embedding invariance, and exact closed-form `MEAT` critical span $l_c^*(N)$ (`01_derive.json`, `02_solve.json`, `results.json`).
   - `CLM-WS05-02` (`CAVEATED`): Multi-protocol primal-dual QKD verification (`pmBB84`, Leaky/Mismatched `BB84`, and `QPSK DM-CV-QKD`) holds strictly within the following boundary conditions:
     - **Spectral-Cutoff Regime:** Whenever $\tau_{\mathrm{FR}} \ll \lambda_{\min}(\rho_A)$ and full support is kept without clipping, cutoff overshoot disappears; $+O(\sqrt{\xi})$ overshoot occurs specifically when $\lambda_{\min}(\rho_A) < \tau_{\mathrm{FR}}$ triggers subspace truncation.
     - **Exposing-Cone Schur Requirement:** Proposition 2 relies on strict positive definiteness on the active core ($\bar{Z}_{VV} \succ \lambda_m I_V$); when $\bar{Z}_{VV}$ lacks positive margin on the active face, nullspace exposing-cone shifts alone cannot render $\bar{Z}$ strictly PSD.
     - **Truncated-Fock `DM-CV-QKD`:** Protocol 3 (`N_c in {8, 10, 12}`) establishes finite-dimensional equivalence on the truncated subspace (tail weight `< 1e-14` at $\alpha = 0.45, \eta_{\mathrm{ch}} \le 0.40$); infinite-dimensional deployment requires appending the dimension-reduction weight correction $W$ (`arXiv:2409.02630` Thm. 2).
     - **Non-Commuting Relative Entropy:** Under detector efficiency mismatch (`[G(rho), Z(G(rho))] != 0`), operator-perspective Gauss-Radau targets Belavkin-Staszewski $D_{\mathrm{BS}} \ge D$ rather than Umegaki $D$; valid lower bounds require Kossmann-Schwonnek (`arXiv:2404.17016` `prop:mainprop`) or direct Fenchel-Lagrangian shunted certification.
     - **Second-Order Rényi `MEAT`:** Theorem 3 uses the quadratic-plus-hyperbolic second-order expansion $H_\alpha \ge r_\infty - c_2(\alpha - 1)$ with $c_2 = (\ln 2 / 2) V^2$ evaluated at the idealized $\mathrm{Var}[f] \to 0$ floor (an optimistic upper bound on $l_c^*(N)$; nonzero $\mathrm{Var}[f] > 0$ tightens $l_c^*(N)$ further). Correlations with exponential tails beyond hard cutoff $l_c$ require an extra source-truncation trace-distance penalty (`arXiv:2611.10817` Sec. 4).
2. **Retracted Claim Record (`CLM-WS05-RET-01`):** Preserved permanently as `RETRACTED` in the program ledger (two initial misconceptions corrected during formal proof: naive uniform-cutoff facial reduction is unsound against coherent sub-cutoff bypasses, and Winick's continuity penalty scales linearly as $\Theta(\epsilon d' \log_2(1/\epsilon))$ rather than $\Theta(d' \log d')$).
