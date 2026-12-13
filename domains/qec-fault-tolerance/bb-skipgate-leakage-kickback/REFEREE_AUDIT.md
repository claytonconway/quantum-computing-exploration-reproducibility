# Cold Adversarial `referee-critic` Audit Log: `ws_02_bb_skipgate_leakage_hook_architecture`

**Stream:** `ws_02_bb_skipgate_leakage_hook_architecture`  
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1, 0 open P2`)**  
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed, `69` verified quantities)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `a72af411-cae5-4821-8df2-bd6c9afcf2ff` | `FAIL` | `2 P0, 4 P1, 2 P2` | All 8 findings remediated in code, proofs, JSONs, and figures |
| **Round 2** | `c0c3b42e-b192-4015-80a9-92e496f67dd8` | `FAIL` | `1 P0, 1 P1, 2 P2` | All 4 findings remediated via Stage 2D MILP/BP-OSD test & docstrings |
| **Round 3** | `181762d0-2bbd-4f5a-adb5-092d312ff11d` | `FAIL` | `1 P0, 2 P1, 2 P2` | All 5 findings remediated via Stage 2E 2-round space-time DEM & pointwise proof |
| **Round 4** | `ff30f5ac-f829-4a20-8d33-7738d72e7cbe` | **`PASS`** | **`0 P0, 0 P1, 2 P2`** | **Cleared for Control Tower ledger promotion** (both minor `P2` items also applied) |

Each round invoked `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths (`CHARTER.md`, `REPORT.md`, `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `results.json`, and `ledger/claims.json`) without justifying chain-of-thought.

***

## Round 1 (`a72af411-cae5-4821-8df2-bd6c9afcf2ff`): `FAIL` (`2 P0, 4 P1, 2 P2`)

### Findings & Falsifiable Resolutions
1. **`P0-1` (Non-linear integer-multiplication carry hash on rows `>= 64` of 72-row `[[144,12,12]]` in `gf2_check_bloom3_exact_distance`):**
   - *Defect:* `s_hi * np.uint64(0x9E3779B97F4A7C15)` introduced binary-addition carries across rows `64..71`, violating GF(2) linearity of the 26-bit Bloom index on `[[144,12,12]]`, while `flat_bidirectional_mitm_distance` capped `m_rows <= 62`.
   - *Resolution:* Replaced integer multiplication with a strictly GF(2)-linear 26-bit row-basis XOR projection `row_hash26[r]` (`0 <= r < m_rows`) verified by runtime multi-column XOR linearity assertions across rows `>= 64`, generalized `flat_bidirectional_mitm_distance` (`Oracle B1`) to 72-bit rows via 2D `np.void(10)` radix keys, and implemented a completely Bloom-free, hash-compression-free static-row exact GF(2) DFS solver `bloom_free_static_row_exact_distance` (`Oracle B2`) independently certifying full 360-column `[[144,12,12]]` matrices (`0` discrepancies).
2. **`P0-2` (Forward vs. backward Heisenberg Z-operator transpose sign/block in Theorem 2(1) and invalid pigeonhole count in Corollary 2.1):**
   - *Defect:* Forward step-7 Z-propagation $(U Z_Z U^\dagger)_X$ differs from $K_{\text{depth7}}^T$ by $K_{\text{full}}^T$, and Corollary 2.1's $6 + 6 - 8 = 4$ step-overlap argument did not establish $T^* = 9$.
   - *Resolution:* Derived both backward Heisenberg pull-back $(U^\dagger Z_Z U)_X \equiv K_{\text{depth7}}^T \pmod 2$ and forward step-7 propagation $(U Z_Z U^\dagger)_X \equiv K_{\text{depth7}}^T + K_{\text{full}}^T \pmod 2$ symbolically in `SymPy` and numerically across `494` `Stim.Tableau` forward/inverse circuits (`0` discrepancies), and replaced the Corollary 2.1 proof with the exact 3-step precedence-matrix proof ($P_L, P_R \in \{\mathbf{0}_{3\times 3}, \mathbf{1}_{3\times 3}\}$ + intact commutativity $P_L = P_R$ + degree-1 step disjointness $T \ge 6 + 3 = 9$, plus `Stim.Tableau` verification of pipelined Depth-9).
3. **`P1-1` (Unmeasured ancilla deferral, missing reset/measurement noise, and Round-1 syndrome discard in `02_solve.py` / `KT2`):**
   - *Resolution:* Added physical ancilla reset noise ($p_{\text{gate}}$) and ancilla/data measurement bit-flip noise ($p_{\text{gate}}$), implemented mid-cycle X-ancilla measurement/reset after step 6 and Z-ancilla initialization before step 7 in Split-12 (`8` vs. `2` surviving-data idle layers/round, zero deferred ancilla idling), built the 3-slice 2-round hook-aware space-time decoder $(d_1, d_2, d_3)$ retaining both Round-1 and Round-2 syndromes, and upgraded `KT2` to a 35-cell circuit-level non-destructive in-flight LRU crossover sweep (`260` X+Z shots/cell).
4. **`P1-2` (Transparent per-solver matrix coverage counts):**
   - *Resolution:* Exported exact `solver_matrix_coverage` dictionaries in `02_solve.json` and `03_kill_tests.json` and documented full-matrix vs. witness-submatrix coverage honestly in `REPORT.md`.
5. **`P1-3` (Prior-art attribution for CSS qubit-loss super-check contraction):**
   - *Resolution:* Cited Stace, Barrett & Doherty (*PRL* 102, 200501, 2009, `arXiv:0904.3556`), Barrett & Stace (*PRL* 105, 200502, 2010, `arXiv:1005.2456`), and Auger et al. (*PRA* 96, 042316, 2017, `arXiv:1706.04912`) in `CHARTER.md` and `REPORT.md` Sections 1.2 and 2.1.
6. **`P1-4` (Accurate description of retracted `CLM-WS02-RET-01` and interpolated Monte Carlo crossover uncertainty):**
   - *Resolution:* Matched `CLM-WS02-RET-01`'s description verbatim to `ledger/claims.json` and reported $\alpha_{\text{idle}}^* = 1.7857 \pm 0.2500$ as an interpolated Monte Carlo crossover throughout.
7. **`P2-1` & `P2-2` (Z-basis hook schedule audit & `742 / 2,048` vs. `742 / 4,096` denominator qualification):**
   - *Resolution:* Verified the involutive CSS ZX-isomorphism $J_N H_X \Pi_{ZX} = H_Z$ (`0` residual), certified both X- and Z-hook matrices across all four BB codes, updated Figure 3(a), and reported both `742 / 2,048 = 36.23%` (coupled basis) and `742 / 4,096 = 18.12%` (total X+Z super-check readings).

***

## Round 2 (`c0c3b42e-b192-4015-80a9-92e496f67dd8`): `FAIL` (`1 P0, 1 P1, 2 P2`)

### Findings & Falsifiable Resolutions
1. **`P0-1` (Misattributing `36 / 36` data-only `BpOsdDecoder(H_Z)` single-hook failures on `[[72,12,6]]` to weight-6 logical ties rather than weight-6 X-stabilizer-twin BP-OSD trapping, plus unlogged `36 / 36 -> 0 / 36` metric):**
   - *Defect:* If a single pure-block $s = 3$ hook $h_i = (A_i, 0)$ tied against a weight-6 logical X-operator, $d_{\text{hook}}$ on `[[72,12,6]]` would be $\le 1 + 3 = 4$, contradicting $d_{\text{hook}} = 6$; the unique weight-3 syndrome twin is $(0, B_i)$ where $(A_i, B_i) = H_X[i, :]$ is an X-stabilizer generator.
   - *Resolution:* Added deterministic Stage 2D in `02_solve.py` (exported to `02_solve.json` and `results.json`) testing all `36` single pure-block $s = 3$ hooks on `[[72,12,6]]`: verified `36 / 36` weight-6 X-stabilizer-twin pairs, proved via exact `HiGHS` MILP that minimum nontrivial logical completion data weight is `7` (`0` weight-3 or weight-5 logical completions), confirmed exact data-only `HiGHS` MILP ML achieves `0 / 36` logical failures (decoded weight `3`), confirmed data-only `BpOsdDecoder(H_Z)` suffers `36 / 36` logical failures (decoded weight `9` from $3 \leftrightarrow 3$ stabilizer-twin pivot repulsion), and confirmed hook-expanded DEM `BpOsdDecoder(H_Z E_hook)` achieves `0 / 36` failures. Updated `REPORT.md`, `03_kill_tests.py`, and `results.json`.
2. **`P1-1` (Stale Round-1 parameters and solver counts in top-of-file module docstrings of `02_solve.py` and `03_kill_tests.py`):**
   - *Resolution:* Synchronized module docstrings in `02_solve.py` and `03_kill_tests.py` with the executed Round-2 protocols (`8` vs. `2` data idle layers/round, $\alpha_{\text{idle}} = 0.10, p_{\text{skip}} = 0.030$ in `02_solve.py`, non-destructive in-flight LRU at $p_{\text{gate}} = 0.0030$ in `KT2`, and exact per-solver matrix counts).
3. **`P2-1` & `P2-2` (`20.8x` to `> 40x` LER ratio range, Fig. 2 `0.0%` label spacing & Panel (b) $p_{\text{gate}} = 0.3\%$ title, and software citations):**
   - *Resolution:* Updated prose ratio summary to `20.8x` to `> 40x` (`> 33x` across every code for Depth-7 + Super-Check), separated adjacent `0.0%` labels and added `($p_{\mathrm{gate}}=0.3\%$)` in `04_figures.py`, and cited `Stim` (Gidney 2021), BP-OSD / `ldpc` (Panteleev & Kalachev 2021; Roffe et al. 2020), and `PyMatching` (Higgott & Gidney 2025) in `REPORT.md` Section 1.2.

***

## Round 3 (`181762d0-2bbd-4f5a-adb5-092d312ff11d`): `FAIL` (`1 P0, 2 P1, 2 P2`)

### Findings & Falsifiable Resolutions
1. **`P0-1` (Single-slice non-interleaved hook matrix $H [E_{\text{hook}}(\pi) \mid I_n]$ attributed to Simultaneous Depth-7 rather than Non-Interleaved Split-12 reusing Table 2's order):**
   - *Defect:* In intact Simultaneous Depth-7 (`arXiv:2308.07915`), Round 6 executes `R->Z(A2)` after `X->R(B2, B1, B3)` (`R3..R5`), firing a nonzero concurrent Round-1 Z-detector $d_1 \neq 0$ on cross-block $s \in \{2, 3\}$ X-hooks so two-slice space-time decoding achieves $d_{\text{circ}} = 6$ on intact `[[72,12,6]]`. By contrast, $H [E_{\text{hook}}(\pi) \mid I_n]$ is the exact fault matrix once Non-Interleaved Split-12 removes cross-basis interleaving.
   - *Resolution:* Added Stage 2E in `02_solve.py` (exported to `02_solve.json` and `results.json`) building exact 2-round `Stim.Tableau` space-time X- and Z-fault DEMs (`72 x 504`) on `[[72,12,6]]` and certifying via dual `FlatMITM` and `Check-DFS` (`0` diff) that intact Simultaneous Depth-7 achieves `d_spacetime,X = d_spacetime,Z = 6`, Non-Interleaved Split-12 reusing Table 2's interleaved order degrades to `d_spacetime,X = d_spacetime,Z = 5`, and Non-Interleaved Split-12 with cycle-avoiding block `[A1,A2,A3,B3,B1,B2]` restores `d_spacetime,X = d_spacetime,Z = 6`. Updated `CHARTER.md`, `REPORT.md`, `03_kill_tests.py`, `04_figures.py` (`fig3(a)`), and `results.json`.
2. **`P1-1` (Explicit pairwise-distinct $\{A_r B_s\}$ hypothesis and irregular single-ancilla schedule generalization in Corollary 2.1):**
   - *Resolution:* Included Theorem 1's pairwise-distinct $\{A_r B_s\}$ hypothesis explicitly in Corollary 2.1 and `CLM-WS02-01`, and upgraded the $T^* = 9$ lower-bound proof to arbitrary (irregular, non-translation-invariant) single-ancilla-per-check Tanner-graph CNOT schedules via pointwise per-data-qubit $3 \times 3$ precedence matrices $P_L^{(q_0)}, P_R^{(q_1)} \in \{\mathbf{0}_{3\times 3}, \mathbf{1}_{3\times 3}\}$ and degree-1 CNOT exclusivity on the bottleneck data qubit $q^*$.
3. **`P1-2` (Backward X-observable Heisenberg pull-back & rank-1 non-vanishing proof in Theorem 2, plus explicit $d_a$ and dual logical basis hypothesis in Theorem 3):**
   - *Resolution:* Added symbolic `SymPy` and 494-circuit `Stim.Tableau` verification (`1,976` blocks, `0` diff) of $(U^\dagger X_X U)_Z = K_{\text{depth7}} + K_{\text{full}}$ in `01_derive.py` and Theorem 2, proved non-vanishing of both outer-product factors ($\operatorname{rank} = 1$) explicitly in Theorem 2(2), and defined the dual logical basis $\{L_a\}_{a=0}^{k-1}$ and sector distance $d_a$ inline in Theorem 3.
4. **`P2-1` & `P2-2` (RREF super-check Hamming weight 1 or 2 disclosure, control-to-target indexing clarification, and Fig. 2 pill `zorder` polish):**
   - *Resolution:* Disclosed rank-1 (Hamming weight 1 or 2 in RREF super-check coordinates) measurement slack in `REPORT.md` and `results.json`, added control-to-target vs. check-row tap indexing notation in Theorem 2(1), and elevated `fig2(b)` white rounded text pills (`alpha=0.90, zorder=5`) above the dashed zero-contour (`zorder=3`).

***

## Round 4 (`ff30f5ac-f829-4a20-8d33-7738d72e7cbe`): **`PASS` (`0 P0, 0 P1, 2 P2`)**

### Outcome & Final `P2` Polish Applied
Cold `referee-critic` Round 4 audited all seven formal verification axes across all code, JSON, figure, and Markdown artifacts and issued an explicit **`PASS` (`0 P0, 0 P1`)**, clearing `CLM-WS02-01` (`PROVEN_ANALYTIC`) and `CLM-WS02-02` (`VERIFIED_NUMERIC` / `CAVEATED`) for Control Tower promotion into `ledger/claims.json`. Both optional `P2` polish suggestions were also immediately applied:
1. **`P2-1` (`fig2(a)` `0.4%` label x-offset):** Centered `dx_nudge = -0.008` in `04_figures.py` and regenerated all 4 300-DPI PNGs so `0.4%` on `[[72,12,6]]` sits with balanced whitespace between the adjacent orange and green bar borders.
2. **`P2-2` (Self-contained *"Tanner-graph"* wording in Corollary 2.1(b)):** Inserted *"Tanner-graph"* into Corollary 2.1(b), `CLM-WS02-01`, and `CHARTER.md` (*"single-ancilla-per-check Tanner-graph CNOT schedules without mid-cycle reset"*).
