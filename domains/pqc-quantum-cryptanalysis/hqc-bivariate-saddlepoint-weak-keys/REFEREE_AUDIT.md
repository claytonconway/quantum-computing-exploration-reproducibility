# Cold Adversarial `referee-critic` Audit Log: `ws_03_hqc_bivariate_saddlepoint_and_weak_keys`

**Stream:** `ws_03_hqc_bivariate_saddlepoint_and_weak_keys`  
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1, 0 open P2`)**  
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `c0834306-4870-46ca-ae69-3459d62f6a4a` | `FAIL` | `3 P0, 4 P1, 2 P2` | All 9 findings remediated in `CHARTER.md`, `03_kill_tests.py`, `04_figures.py`, `results.json`, and `REPORT.md` |
| **Round 2** | `a1807c5c-b7e3-449b-b053-d8270e20ac71` | `FAIL` | `0 P0, 3 P1, 4 P2` | All 3 P1 + 4 P2 findings remediated (`Partial-AP` filter boundary, Theorem 2(3) exact formula, `CLM-WS03-RET-01` reconciliation, `n`-cyclic measure, symbol cleanup, figure spacing) |
| **Round 3** | `68d77a22-a0fc-4e1e-b540-516c5ffeda9e` | **`PASS`** | **`0 P0, 0 P1, 3 P2`** | **Cleared for Control Tower ledger promotion** (all 3 minor `P2` polish items also applied) |

Each round invoked `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths without justifying chain-of-thought.

***

## Round 1 (`c0834306-4870-46ca-ae69-3459d62f6a4a`): `FAIL` (`3 P0, 4 P1, 2 P2`)

1. **`P0-1` (`REPORT.md` cross-artifact number sync):** Fixed `HQC-192` and `HQC-256` Partial-AP 2D saddlepoint entries from `-4.74, +2.28` to `-3.53, -0.19` and updated `q`-constraint residual from `2.87e-53` to `4.35e-48` matching `02_solve.json`, `03_kill_tests.json`, `results.json`, and `fig4`.
2. **`P0-2` (Theorem 2(2) $m_{\mathrm{fail}} = n_1$ boundary):** Restricted Theorem 2(2) crossover uniqueness strictly to $2 \le m_{\mathrm{fail}} \le n_1 - 1$, separating the unshortened boundary $m_{\mathrm{fail}} = n_1$ ($B_{\mathrm{tail}}(p) = p^{n_1} < p$ on $(0, 1)$).
3. **`P0-3` (Theorem 1(3) strict Schur-convexity hypotheses):** Added $1 \le W \le n - 1$ for $q^*(\theta) \in (0, 1)$, separated non-strict $\ge$ under general majorization from strict $>$ under strict majorization at interior thresholds $\mathbb{E}[S_M] < s < S_{\max}(e_1)$.
4. **`P1-1`..`P1-4` & `P2-1`..`P2-2`:** Generalized the `KeyGen` filter from contiguous-only to a two-tier $O(n(w + n_1))$ contiguous ($< \lfloor 0.75 w \rfloor$) + per-shift top-$m_{\mathrm{fail}}$ arbitrary-subset ($< \lfloor 0.90 w \rfloor$ / $\lfloor 0.85 w \rfloor$) guardrail; labeled $\sqrt{p_{\mathrm{blk}}}$ explicitly as the idealized full-period proxy; separated arbitrary-$M$ $2^{-34.02}$ integer concentration from balanced `RM` failure; replaced `\sk, \pk` with `\mathrm{sk}, \mathrm{pk}`; added $\omega > 0$ to Theorem 3; synced `CHARTER.md` to `+141.00-bit`; and polished `fig1`, `fig2`, `fig4` and notation.

***

## Round 2 (`a1807c5c-b7e3-449b-b053-d8270e20ac71`): `FAIL` (`0 P0, 3 P1, 4 P2`)

1. **`P1-1` (`Partial-AP` pass-through boundary):** Explicitly qualified `REPORT.md` and `results.json` so the `0.75w / 0.85--0.90w` two-tier filter explicitly covers near-full/full $m_{\mathrm{fail}}$-block locked keys while intermediate `Partial-AP` keys (`~64%--72%` of $w$, `G_max = 42, 65, 94`) pass undetected without incurring steep false-rejection penalties.
2. **`P1-2` (Theorem 2(3) exact prime-ring multiplicity):** Replaced qualitative *"close to $w$"* with the exact identity $G_0(M) = m_{\mathrm{fail}} t_0$ (or $w$ when remainder taps lie inside $M$).
3. **`P1-3` (Wave-1 `CLM-WS03-RET-01` reconciliation note):** Added an explicit reconciliation note in `REPORT.md` Section 5 and `results.json` (`domain_of_validity.caveats`) flagging the Wave-1 RNG `+140.61` vs. `+141.00` instance difference and `FFP-NK` vs. `FFP-NG` refinement for the Control Tower promotion gate (respecting worker write-scope lock on `ledger/claims.json`).
4. **`P2-1`..`P2-4`:** Clarified positive `log2` saddlepoint bounds ($> 1$ trivial Chernoff ceiling from omitting the Stirling/saddlepoint prefactor), added `locked_ap_all_cyclic_shifts_log2_measure_ub` (`-512.05`, `-700.08`, `-1057.95` bits), renamed multiplicity index $r \to \mu$ in Theorem 1, fixed `fig2` / `fig4` spacing, and removed KaTeX hyphen-math boundary collisions.

***

## Round 3 (`68d77a22-a0fc-4e1e-b540-516c5ffeda9e`): **`PASS` (`0 P0, 0 P1, 3 P2`)**

Cold `referee-critic` Round 3 verified all five formal axes across all scripts, JSONs, figures, and Markdown reports and issued an explicit **`PASS` (`0 P0, 0 P1`)**, clearing `CLM-WS03-01` (`PROVEN_ANALYTIC`) and `CLM-WS03-02` (`CAVEATED`, keeping `CLM-WS03-RET-01` permanently `RETRACTED`) for Control Tower promotion. All three minor `P2` polish suggestions were immediately applied and re-audited:
1. **`P2-1` (`REPORT.md:26`):** Clarified the $\mathrm{RM}(1, 7)^m$ `FHT-ML` weight-$d_{\mathrm{RM}}$ union bound explicitly omits the exponentially smaller antipodal term $p_{\mathrm{anti}} \lesssim 10^{-11}$.
2. **`P2-2` (`REPORT.md:18, 146` & `CHARTER.md:42`):** Replaced backticked LaTeX power expressions with `$...$` math.
3. **`P2-3` (`03_kill_tests.py:386` -> `results.json`):** Normalized `64%-72%` to `64%--72%`, re-ran `03_kill_tests.py`, and re-passed `physics_audit_results` (`0` errors, `0` warnings).
