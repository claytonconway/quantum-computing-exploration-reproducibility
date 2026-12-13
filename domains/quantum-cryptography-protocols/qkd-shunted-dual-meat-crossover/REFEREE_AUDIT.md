# Cold Adversarial `referee-critic` Audit Log: `ws_05_qkd_exposing_cone_shunted_dual_and_meat`

**Stream:** `ws_05_qkd_exposing_cone_shunted_dual_and_meat`
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1`; 3 of 4 `P2` polishes applied cleanly in-scope, 1 parameter-naming `P2` deferred to preserve 6.5-min `02_solve.json` provenance)**
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `7f4dd485-f963-4c2f-affc-1f2a6692302a` | `FAIL` | `5 P0, 4 P1, 2 P2` | All 11 findings remediated across `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `CHARTER.md`, `REPORT.md` |
| **Round 2** | `943d1835-ce06-4b93-a572-1d69b88fa23b` | `FAIL` | `0 P0, 2 P1, 4 P2` | Both `P1` defects and all 4 `P2` clarifications fixed and re-executed |
| **Round 3** | `937225f7-6554-4f18-ab68-6877a272aa20` | **`PASS`** | **`0 P0, 0 P1, 4 P2`** | **Cleared for Control Tower ledger promotion** (`CLM-WS05-01` `PROVEN_ANALYTIC`, `CLM-WS05-02` `CAVEATED`, `CLM-WS05-RET-01` `RETRACTED`) |

Each round invoked `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths (`CHARTER.md`, `01_derive.py`, `01_derive.json`, `02_solve.py`, `02_solve.json`, `03_kill_tests.py`, `03_kill_tests.json`, `04_figures.py`, `results.json`, `REPORT.md`, and `figures/fig1.png`..`figures/fig4.png`) with zero justifying chain-of-thought.

***

## Round 1 (`7f4dd485-f963-4c2f-affc-1f2a6692302a`): `FAIL` (`5 P0, 4 P1, 2 P2`)

### Key Findings & Falsifiable Resolutions
1. **`P0-1` (Theorem 3 EAT/MEAT variance scale `c_2`):**
   - *Resolution:* Replaced `(\log_2 9)^2 / (2 \ln 2)` with the exact base-2 EAT/MEAT second-order coefficient $c_2 = \frac{\ln 2}{2} V^2$ using $V = \log_2(2 d_K^2 + 1) + \sqrt{2 + \mathrm{Var}[f]}$ (`arXiv:2409.02630` Thm. 1) at the idealized $\mathrm{Var}[f] \to 0$ floor (`c_2 = 7.283010538149118` bits), yielding `L*(10^6) = 35.4218`, `l_c*(10^6) = 35` pulses, and `l_c*(10^7) = 354, 35, 3` across `{0, 25, 50} km`.
2. **`P0-2` (Missing Winick non-homogeneity remainder in `DM-CV-QKD` & `50d` `mpmath` oracle):**
   - *Resolution:* Included the exact Winick Lemma 8 remainder $f_\epsilon(\rho^*) - \operatorname{Tr}(\rho^* \nabla f_\epsilon(\rho^*))$ (including the $3d \cdot \eta_G \log_2 \eta_G$ null-mode lift) in both `02_solve.py` and `01_derive.py`. At `30 km` ($N_c = 12, d_G = 208$), Winick $\epsilon = 10^{-6}$ drops to raw `-0.000754 bits/round` (`100%` operational erasure vs. `0.015762` Shunted Dual).
3. **`P0-3` (Protocol 2 leaky-receiver map `I_A (x) E_gamma^B`):**
   - *Resolution:* Corrected Protocol 2's receiver-leakage Kraus channel in `02_solve.py` to $I_A \otimes \mathcal{E}_\gamma^B$ acting on Bob's detected qubit subspace per `arXiv:2608.09674` App. B `eq:map_leakage` with sweep parameter $\delta_{\mathrm{rx\_leak}} = 1 - \gamma \in \{0.0, 10^{-4}, 10^{-3}\}$.
4. **`P0-4` (Proposition 2 Schur-complement margin condition & real embedded `d'=8..128` SDPs):**
   - *Resolution:* Restated Theorem 2 as `Proposition 2` with explicit `SymPy` Schur-complement sufficiency requiring $\bar{Z}_{VV} \succ \lambda_m I_V$, solved the unsmoothed full `8x8` Shunted Dual at $\xi = 0$ (`0.3568010192 bits`, `min_eig > 0`), solved full embedded `d' = 8..128` SDPs (`247.8x` tighter than Winick $\epsilon = 10^{-6}$ at $d' = 128$), and restored all 6 `E_im` constraints in `KT2` `8 -> 20` (`lb8 = 0.3473992 bits`).
5. **`P0-5`, `P1-1`..`P1-4`, `P2-1`..`P2-2`:**
   - Fixed `04_figures.py` Fig. 4(b) `L*(N)` formula, `2606.29943` vs. unscaled `L=1` MEAT attribution, `DM-CV-QKD` `Pz[n, np_]` `(n - np_)` phase-sign bug and Frobenius normalization (restoring monotone smooth `QPSK` key rates), `CLARABEL` & `SCS` raw `50d` `min_eig(Z_bar) > 0` audits on every protocol (`max diff = 8.44e-7`), explicit `2x2` rank-deficient channel gradient (`log2(eta) + 1`), and `REPORT.md` Eq. generalizations (`sqrt(p_j p_k)`, general `p_z`).

***

## Round 2 (`943d1835-ce06-4b93-a572-1d69b88fa23b`): `FAIL` (`0 P0, 2 P1, 4 P2`)

### Findings & Falsifiable Resolutions
1. **`P1-1` (Wiring of `pmbb84_ideal_shunted_dual_lb_bits` in `results.json` & `04_figures.py`):**
   - *Defect:* `03_kill_tests.py` and `04_figures.py` (`fig3.png` panel b) referenced `ideal_fr_dual_lb_bits` (`4x4` reduced face, diff `1.01e-7`) instead of the full `8x8` Schur-shunted dual `ideal_full8_shunted_clarabel_bits` (`0.3568010192`, diff `5.02e-7`).
   - *Resolution:* Updated `03_kill_tests.py` and `04_figures.py` to wire `ideal_full8_shunted_clarabel_bits`, re-ran `03_kill_tests.py` and `04_figures.py`, and visually verified `fig3.png` (`5.02e-07`).
2. **`P1-2` (Non-tautological `20x20` `mp50` extra-mode gradient check in `KT2`):**
   - *Defect:* `03_kill_tests.py` manually zero-padded `grad20[:8, :8] = grad8` before asserting `grad20[8:, 8:] == 0`.
   - *Resolution:* Built the explicit `20x20` Kraus key map $\tilde{\mathcal{G}} = \mathcal{G} \oplus \mathcal{I}_{12}$ and pinching $\tilde{\mathcal{Z}} = \mathcal{Z} \oplus \mathcal{P}_{12}$ on $\rho_{\mathrm{emb}} = (1 - \eta_{\mathrm{idle}})\rho_8 \oplus (\eta_{\mathrm{idle}}/12) I_{12}$ ($\eta_{\mathrm{idle}} = 10^{-10}$) in `50`-digit `mpmath`, evaluated $\nabla \tilde{f}(\rho_{\mathrm{emb}})$ via `mp.eighe` matrix logarithms, and asserted `extra_block_gradient_max_abs = 0.0 < 1e-45` (`8 -> 20` embedding diff `4.92e-7 bits`).
3. **`P2-1`..`P2-4`:** Fixed `REPORT.md:62` `\xi=0` subscript typo, clarified $d_G$ vs. $d_\rho$ conventions in Winick Protocol 2/3 comparisons, clarified `d_B = 3` single-photon + vacuum subspace truncation under $\eta_0 \neq \eta_1$, and aligned `REPORT.md` verification banner cleanly.

***

## Round 3 (`937225f7-6554-4f18-ab68-6877a272aa20`): **`PASS` (`0 P0, 0 P1, 4 P2`)**

### Outcome & Minor Polish Disposition
Cold `referee-critic` Round 3 verified all 14 stream artifacts and cited upstream `.tex` files across all 7 referee axes and issued **`PASS` (`0 P0, 0 P1`)**. Disposition of the four minor `P2` items:
1. **`P2-1` (`01_derive.py:13` docstring `log2(d')` -> `log2(1/eps)`):** Fixed and re-verified (`01_derive.py`).
2. **`P2-2` (`01_derive.py:476` relaxing `z_vn, z_nn` from `positive=True` to `real=True`):** Fixed and re-verified (`01_derive.py`).
3. **`P2-3` (`02_solve.py:714` local parameter name `gamma_rx_leak` -> `delta_rx_leak`):** Noted without mutating `02_solve.py` (`02_solve.json` already outputs `"delta_rx_leak"` cleanly; renaming is a zero-behavior cosmetic edit deferred so `02_solve.json` provenance stays untouched).
4. **`P2-4` (`REPORT.md:183` zero-dark-count pure-loss clarification):** Fixed directly in `REPORT.md`.
