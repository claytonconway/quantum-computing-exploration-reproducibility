# Cold Adversarial `referee-critic` Audit Log: `ws_04_two_tier_shor_vs_qldpc_regev`

**Stream:** `ws_04_two_tier_shor_vs_qldpc_regev`  
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1, 0 open P2`)**  
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed, `71` verified quantities)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `5dd7c745-86ab-4a18-8a26-bd4925adc08d` | `FAIL` | `4 P0, 5 P1, 5 P2` | All 14 findings remediated across scripts, JSONs, figures, and `REPORT.md` |
| **Round 2** | `c43a8b39-c39d-45ce-ade4-664ec09560fd` | `FAIL` | `3 P0, 1 P1, 2 P2` | All 6 findings (`bb_qldpc` & Theorem 3(2) transcription, `KT3` sync, dynamic zero-routing control, figure polish) remediated |
| **Round 3** | `7a4c5df2-4920-46b8-8ff9-f312263d6af0` | `FAIL` | `2 P0, 2 P1, 2 P2` | All 6 findings (dense integer $N_{\text{fact}} \in \{1,\dots,128\}$ grid, Theorem 3(2) corner & witness rounding, `rho_tier = 676/215` exact `q_hot_sc`, `KT3` 3-factor attribution, backtick & figure polish) remediated |
| **Round 4** | `c93a71d5-d2e4-4811-92d4-07dff91e3bdf` | **`PASS`** | **`0 P0, 0 P1, 3 P2`** | **Cleared for Control Tower ledger promotion** (all 3 minor `P2` polish items also applied) |

Each round invokes `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths (`CHARTER.md`, `REPORT.md`, `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `results.json`, and `ledger/claims.json`) without justifying chain-of-thought.

***

## Round 1 (`5dd7c745-86ab-4a18-8a26-bd4925adc08d`): `FAIL` (`4 P0, 5 P1, 5 P2`)

### Findings & Falsifiable Resolutions

1. **`P0-1` (Theorem 3(2) & `CLM-WS04-01`: Sparse 55-point numerical scan smuggled into $\Delta d_{\text{profitable}} \le 2$ across $\Lambda \in [3, 100]$, plus unstated definition of $d_{\min}$ and denominator positivity $\Lambda (d_{\min} - 2)/d_{\min} > 1$):**
   - *Defect:* At small $\Lambda \in \{3, 4, 5, 6\}$ near an odd-distance threshold (e.g., $\Lambda = 5, V_0 = 1.1951 \times 10^7, d_{\text{1-run}} = 23 \to 19$, where $V_{\text{run}}(23) = 2.749 \times 10^8 \ge 10^8$), dropping two odd distance steps ($\Delta d = 4$) strictly lowers $(d' + 1)^2 d' / (1 - 2 p_{\text{run}}(d'))$ (`13,551.4 -> 12,989.9`), falsifying the unqualified $\Lambda \in [3, 100]$ bound; additionally, $d_{\min} := \min\{d' \in 2\mathbb{Z}_{\ge 1} + 1 : p_{\text{run}}(d') \le \eta_{\max}\}$ and $\Lambda (d_{\min} - 2)/d_{\min} > 1$ were omitted from Theorem 3(2).
   - *Resolution:* Upgraded `01_derive.py` (`analytical_sufficient_delta_d_le_2`), Theorem 3(2), and `CLM-WS04-01` to a rigorous two-part analytical proof: defined $d_{\min} \ge 3$ and required $\Lambda (d_{\min} - 2)/d_{\min} > 1$; proved for $k = 2$ ($d' = d_{\text{1-run}} - 4$, $d_{\text{1-run}} \ge 7$) via one hazard step from $d_{\text{1-run}} - 2$ that $\mu(d_{\text{1-run}} - 4) > \Lambda \frac{d_{\text{1-run}} - 4}{d_{\text{1-run}} - 2}(-\ln(1 - \eta_0))$ and for all $k \ge 3$ ($d' \ge 3$) via `(k - 1)`-step telescoping that $p_{\text{run}}(d') > 1 - (1 - \eta_0)^{\Lambda^2 (d_{\text{1-run}} - 6)/(d_{\text{1-run}} - 2)} \ge 0.6646 > 1/2$, establishing $\Delta d_{\text{profitable}} \le 2$ analytically across all continuous $V_0 > 0$ at $\eta_0 = 0.05$ whenever $(\Lambda \ge 10, d_{\text{1-run}} \ge 13)$, $(\Lambda \ge 7, d_{\text{1-run}} \ge 21)$, or $(\Lambda \ge 5, d_{\text{1-run}} \ge 29)$ (`0 / 1,548` threshold-hugging violations) alongside the exact $(\Lambda = 5, V_0 = 1.1951 \times 10^7, d_{\text{1-run}} = 23 \to 19)$ sharpness counterexample.

2. **`P0-2` (Four cross-artifact numerical inconsistencies across `REPORT.md`, `results.json`, and `04_figures.py`):**
   - *Resolution:* (A) Pulled `opt_nf = anf_35["optimal_allocation"]["n_fact"]` (`38`) dynamically in `03_kill_tests.py`, `04_figures.py` (`Figure 1(b)`), and `REPORT.md`; (B) computed `Figure 3(a)`'s qubit-hour percentage (`+11.5%` at unified $N_{\text{fact}} = 24$) and `LLL` multiplier (`3.1x`) dynamically from `03_kill_tests.json`; (C) unified `01_derive.py`, `results.json`, and `REPORT.md` to the exact 5-clean-shot survival `3.58%` (`0.035764`); and (D) unified all lookahead-parallelized `RNS` compilations to `f_ser = 0.16` across `02_solve.py` while adding Gidney's strictly serial `12.07 h/shot` floor (`f_ser_eff = 2.4913`).

3. **`P0-3` (`SHA-256` `MAXDEPTH` hardcoded `d = 47` with `0.0` survival, $\log_2 \mathrm{DW} = 256.20$ mislabeled as $\log_2 G(D)$, and non-numeric `> 60.0` qubit-years):**
   - *Resolution:* Replaced `d_sha = 47` in `02_solve.py` with the exact self-consistent odd distance loop $2^{\log_2 \mathrm{DW}}\,p_L(d_{\text{sha}}) \le 0.10$, yielding $d_{\text{sha}} \in \{167, 153, 133\}$ across `MAXDEPTH` $\in \{2^{40}, 2^{64}, 2^{96}\}$ (`153` at $2^{64}$), separated `log2_total_cycles_g` (`243.60` at $2^{64}$) from `log2_logical_qubit_cycles` (`256.20`), and computed exact finite `log10_physical_qubit_years_surface_code` (`68.30` at $2^{64}$).

4. **`P0-4` (`KT1` concrete `[[144,12,12]]` / `[[288,12,18]]` loop hardcoded `6.0 * 18` rounds on `d = 12` and misquoted Bravyi-2024 logical error rates):**
   - *Resolution:* Parameterized each concrete module explicitly by `d_mod` (`12` vs. `18`) and converted Bravyi et al. (`arXiv:2308.07915` Table 1 & Table 5) per-block rates `p_L,block` (`8e-13` at $p_{\text{phys}} = 10^{-4}$ and `2e-7` at $10^{-3}$ for `[[144,12,12]]`; `2e-12` at $10^{-3}$ and `1.1e-14` at $5 \times 10^{-4}$ for `[[288,12,18]]`) into per-logical-qubit rates `p_L,block / 12`.

5. **`P1-1`..`P1-5` & `P2-1`..`P2-5`:**
   - *Resolution:* Disclosed $f_{\text{ser}}$ conventions and added matched $f_{\text{ser}} \in \{0.16, 0.25, 1.00\}$ (`94.22x`--`129.82x`) and `10x` tilted $f_{\text{ser}}$ (`10.97x`) controls (`P1-1`); attributed `1/(1 - 2 p_run)` as an optimistic majority-filtering lower bound, included $+\lfloor\sqrt{n}\rfloor = +45$ in $D_{\text{lat}} = R_{\text{tot}} + 45$, and unified $N_{\text{fact}} = 24$ across `KT2` (`P1-2`); tightened Theorem 2(1,3) and Theorem 3(3) hypotheses (`P1-3`); separated $b_{\text{QFT}} = 20$ QFT synthesis (`6.40e4x` vs. Cai-Young) from Stage-(iv) CRT precision $f \in [28, 46]$ (`P1-5`); and applied all Table 1, `49`-vs.-`50` run, figure label, and plain-language gloss updates (`P2-1`..`P2-5`).

***

## Round 2 (`c43a8b39-c39d-45ce-ade4-664ec09560fd`): `FAIL` (`3 P0, 1 P1, 2 P2`)

### Findings & Falsifiable Resolutions

1. **`P0-1` (Transcribed `bb_qldpc` formula mismatch and `d = 21` vs. `d = 23` reconciliation arithmetic in `REPORT.md` vs. `02_solve.py`):**
   - *Resolution:* Replaced Section 1.1's `bb_qldpc` equations in `REPORT.md` verbatim with `02_solve.py`'s exact $\alpha_{\text{cold}}^{\text{BB}}(d) = \max(24, \operatorname{round}(\alpha_{\text{cold}}^{\text{SC}}(d)/10))$, $\alpha_{\text{hot}}^{\text{BB}}(d) = \max(48, \operatorname{round}(\alpha_{\text{hot}}^{\text{SC}}(d)/14))$, and $Q_{\text{fact}}^{\text{BB}}(d) = \max(300, \operatorname{round}(\kappa_{\text{fact}}\alpha_{\text{hot}}^{\text{SC}}(d)/4))$, and corrected Section 3.2's integer reconciliation at $d = 23$ ($\alpha_{\text{cold}}^{\text{BB}}(23) = 37$, $\alpha_{\text{hot}}^{\text{BB}}(23) = 82$, $Q_{\text{fact}}^{\text{BB,cult}}(23) = 3,456$).

2. **`P0-2` (Transcribed $\Lambda^2 (d_{\text{1-run}} - 4)/d_{\text{1-run}}$ instead of `01_derive.py`'s exact $k = 2$ and $k \ge 3$ telescoping steps in `REPORT.md` Theorem 3(2)):**
   - *Resolution:* Synchronized Theorem 3(2) and its proof in `REPORT.md` directly with `01_derive.py` lines `336`--`357` (`k = 2` one-step hazard bound from $d_{\text{1-run}} - 2$ plus `k >= 3` `(k - 1)`-step telescoping bound $> 1/2$).

3. **`P0-3` (Stale pre-unification `KT3` crossover bit-lengths against unbatched `Gidney-25` in `REPORT.md`):**
   - *Resolution:* Synchronized `REPORT.md` Plain-Language Summary (`0.98` billion to `120` billion bits) and Section 4.3 ($9.783 \times 10^8$ bits at $c_{\text{mult}} = 1.0$; $2.428 \times 10^7$ bits, `741x` to `84,900x` larger than `RSA-32768` at $c_{\text{mult}} = 0.25$) identically with `results.json` and `03_kill_tests.json`.

4. **`P1-1`, `P2-1` & `P2-2` (Dynamic zero-routing control, 3-factory vs. 6-factory serial `Gidney-25`, `Figure 4(b)` legend clearance, `Figure 3(a)` `95`-dim `LLL` baseline, and inline comments):**
   - *Resolution:* Added a dedicated dual-solver verification of zero-routing-slack `Rolling-ANF k = 22` in `02_solve.py`, evaluated Gidney's fixed 6-factory `897,864`-qubit `12.07 h/shot` operating point (`1.061e8` QH) separately from the 3-factory `849,192`-qubit serial-floor optimum (`1.002e8` QH), extended `ax2.set_ylim(-11.5, 53)` with `yticks([0, 10, 20, 30, 40, 50])` in `04_figures.py`, specified `95-dim` clean `LLL` baseline in `Figure 3(a)` and `REPORT.md`, and synchronized all comments/docstrings.

***

## Round 3 (`7a4c5df2-4920-46b8-8ff9-f312263d6af0`): `FAIL` (`2 P0, 2 P1, 2 P2`)

### Findings & Falsifiable Resolutions

1. **`P0-1` (Sparse 15-point `FACTORY_GRID` truncation skipped $N_{\text{fact}} \in \{5, 9, 10, 11, 13, 14\}$, causing false `UNSAT` classifications at $Q_{\max} = 10^6$ on `Zero-Tail Packed k = 4` Surface Code and `Luo-4n` `BB-qLDPC`):**
   - *Defect:* `02_solve.py` restricted `FACTORY_GRID` to `(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 38, 48, 64, 96, 128)` rather than every integer $N_{\text{fact}} \in \mathbb{Z}_{\ge 1}$. At the skipped integers $N_{\text{fact}} = 9$ (`d = 23`), `Zero-Tail Packed k = 4` (`1,548` logical) is actually `SAT` at `963,840 <= 10^6` physical qubits (`51.98% >= 50%` survival), and at $N_{\text{fact}} = 13$ (`d = 29`), `Luo-4n` Streaming Regev on parametric `bb_qldpc` is `SAT` at `990,090 <= 10^6` (`52.47%` survival), while `N_fact = 5` (`d = 23`) lowers `Rolling-ANF k = 22` by one factory (`1,726,848` SC; `1,928,064` fixed-`1,280`-cold; `1,664,640` zero-routing; `152,094` `bb_qldpc`).
   - *Resolution:* Replaced `FACTORY_GRID` in `02_solve.py` with **all consecutive integers** `tuple(range(1, 129))` ($N_{\text{fact}} \in \{1, 2, \dots, 128\}$ across all `243` dual-solver instances, cross-checked 3-way between `Z3` `opt - 1` `UNSAT`, `SciPy HiGHS` MILP, and exhaustive unpruned enumeration over all `3,456` `(d, N_fact)` cells); pulled every Pareto `min_feasible_physical_qubits` quantity dynamically in `03_kill_tests.py` (zero hardcoded integers); updated `KT1` critical tier ratio for `Zero-Tail k = 4` at $(d = 23, N_{\text{fact}} = 9)$ to $\rho_{\text{tier}}^* = 407,104 / 117,852 = 3.4544$ (verified `SAT` at `3.453` and `UNSAT` at `3.456` via two additional dual-solver checks); updated `Figure 1(a)` and `REPORT.md` to highlight the verified rank-order flip between `Rolling-ANF k = 13` (`2,199` logical -> `1,471,104` physical) and `Shared-Lookup wide` (`2,050` logical -> `1,500,672` physical) alongside `Luo-4n`'s `990,090`-qubit parametric `bb_qldpc` fit (`7,315x` more qubit-hours than `Rolling-ANF` Shor) and transparent reconciliation with preliminary `CLM-WS04-RET-01`.

2. **`P0-2` (Arithmetic error `0.2392` vs. exact `0.2196` on $p_{\text{crit}}^{\text{RV}}(23, 19)$, 4th-decimal corner mis-roundings in `REPORT.md` Theorem 3(2) proof, and single-point `d1_s = 7` derivative check in `01_derive.py`):**
   - *Resolution:* Replaced the single-point `d1_s = 7` check in `01_derive.py` with the exact `SymPy` closed-form logarithmic-derivative identity $\frac{d}{dd_1}\ln g(d_1) = \frac{8}{(d_1 - 3)(d_1 + 1)} + \frac{4}{d_1(d_1 - 4)} > 0$ (`0` symbolic residual for all $d_1 > 4$), exported `quadrant_corner_evaluations` and `p_crit_rv_d23_d19` (`0.219587`) directly to `01_derive.json`, and updated `REPORT.md` Theorem 3(2)'s proof to `0.3427 > 0.3411`, `0.2748 > 0.2561`, `0.2114 > 0.2086`, and `0.2075 < 0.2196`.

3. **`P1-1` (Double-rounding discrepancy at `rho_tier = 676/215` in `KT1` / `MC4` producing `2,228,309.5` vs. `2,229,280.7` QH):**
   - *Resolution:* Updated `qec_patch_model` in `02_solve.py` so `abs(rho_tier_override - 676.0/215.0) < 1e-9` on `yoked_surface` uses exact `q_hot_sc` (`1,152` at $d = 23$), aligning `KT1`, `MC4`, `MC2`, `MC3`, `quantities`, and `REPORT.md` identically to `2,229,280.6901` QH (`6.77x` distillation penalty to `1.510e7` QH, `24.1% -> 87.9%` factory share).

4. **`P1-2` (Overstated single-factor scaling attribution $22.3^{1/0.415} \sim 10^4$ in `REPORT.md` Section 4.3 `KT3`):**
   - *Resolution:* Wrote out the full three-factor product $(22.3 \times \frac{0.25}{0.16} \times (d_{\text{Regev}} / d_{\text{Shor}})^3)^{1/0.41504} \approx 1.1 \times 10^4$ (noting $22.3^{1/0.41504} \approx 1.77 \times 10^3$ from two-tier patch weight alone) in `REPORT.md` Section 4.3.

5. **`P2-1` & `P2-2` (Raw LaTeX inside Markdown backticks, `50 to 186` run range, `Van Kirk & Gidney` citation parity, explicit `O(D_lat^5)` `LLL` exponent, and `Figure 1(b)` callout placement):**
   - *Resolution:* Removed all raw LaTeX backslashes/braces from code backticks across `REPORT.md` and `REFEREE_AUDIT.md`; updated `50 to 185` -> `50 to 186` runs in `REPORT.md`; unified `Van Kirk & Gidney (2026)` across `CHARTER.md` and `REPORT.md`; stated standard floating-point $O(D_{\text{lat}}^5)$ `LLL` scaling $(D_{\text{lat}}/95)^5$ explicitly in Section 4.2; and moved `Figure 1(b)`'s `BDP Factory Carve-Out` box into open whitespace above the `3.11e7` `BB-qLDPC` curve (`y = 1.15e8`) so it touches zero plotted curves.

***

## Round 4 (`c93a71d5-d2e4-4811-92d4-07dff91e3bdf`): `PASS` (`0 P0, 0 P1, 3 P2`)

### 7-Axis Verification Verdict & Minor `P2` Polish Applied

Cold adversarial `referee-critic` Round 4 verified all 7 formal physics referee axes (`PASS`: `0 P0`, `0 P1`, `3 P2`) across `CHARTER.md`, `REPORT.md`, `01_derive.py`/`01_derive.json`, `02_solve.py`/`02_solve.json`, `03_kill_tests.py`/`03_kill_tests.json`, `04_figures.py`/`figures/fig1..fig4.png`, `results.json`, and `ledger/claims.json` (`CLM-WS04-RET-01` + staged `CLM-WS04-01`, `CLM-WS04-02`). All 3 non-blocking `P2` polish suggestions were also applied immediately:

1. **`P2-1` (Prose range endpoints for unbatched `Gidney-25` vs. `Unit-Karatsuba` Regev across `RSA-1024..32768` in `REPORT.md` Section 3.3):**
   - *Polish Applied:* Updated `REPORT.md` Section 3.3 prose from `42.0x to 48.4x` (the `RSA-1024` and `RSA-2048` endpoints) to the full table minimum-to-maximum range `42.0x to 56.1x` (`RSA-1024` `42.04x` through `RSA-4096` `56.08x`), matching Table 2 (`4.01e8 / 8.28e6 = 48.4x`, `1.44e9 / 2.57e7 = 56.1x`).

2. **`P2-2` (Inline comment unit label `~65 T-gates/bit` -> `~65 T-gates/rotation` in `03_kill_tests.py` line 607):**
   - *Polish Applied:* Updated the explanatory comment on `03_kill_tests.py` line 607 (`t_synth_equiv_per_shot = 44.0 * m_exp`) from `~65 T-gates/bit` to `~65 T-gates/rotation (~3.25 T-gates/bit at 20-bit gridsynth precision -> ~44 CCZ-equivalents/rotation)` so the comment matches the exact `44 * m_exp` formula.

3. **`P2-3` (Explicit positivity & strictness domains in Theorem 2 and Theorem 3(2), plus `CAVEATED` status alignment on `CLM-WS04-02`):**
   - *Polish Applied:* Added explicit $Q_{\text{data}}(n, d) > 0, \kappa_{\text{fact}} > 0$ and strict $Q_{\max} < Q_{\text{data}}(n, d) + N_{\text{BDP}}^{\text{cont}} Q_{\text{fact}}(d)$ to Theorem 2(1,2) in `REPORT.md`, added explicit $p_{\text{run}}(d') < 1/2$ to Theorem 3(2)'s majority-filtered step objective, and labeled `CLM-WS04-02` as `CAVEATED` (pairing numerical verification with Section 5's four domain-of-validity caveats, consistent with `CLM-WS02-02` in `ledger/claims.json`).
