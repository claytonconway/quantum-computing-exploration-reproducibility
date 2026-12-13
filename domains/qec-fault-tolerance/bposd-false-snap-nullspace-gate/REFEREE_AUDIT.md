# Cold Adversarial `referee-critic` Audit Log: `ws_01_bposd_false_snap_and_cluster_nullspace_gate`

**Stream:** `ws_01_bposd_false_snap_and_cluster_nullspace_gate`  
**Final Referee Verdict:** **`PASS` (`0 P0, 0 P1, 0 open P2`)**  
**Automated Schema & Residual Gate (`physics_audit_results`):** **`PASS` (`0 P0, 0 P1, 0 P2`, `4 / 4` kill-tests passed)**

***

## Audit Round Summary

| Round | Blinded `referee-critic` Conversation ID | Verdict | Severity Breakdown | Outcome |
| :---: | :--- | :---: | :---: | :--- |
| **Round 1** | `050642df-eb13-4761-a3ea-2c8de33c72aa` | `FAIL` | `3 P0, 2 P1, 4 P2` | All 9 findings remediated in code, proofs, JSONs, and figures |
| **Round 2** | `4878e2f2-21be-417a-aa89-f649ada7cd54` | **`PASS`** | **`0 P0, 0 P1, 3 P2`** | **Cleared for Control Tower ledger promotion** (all 3 minor `P2` items also applied) |

Each round invoked `invoke_subagent(TypeName="referee-critic")` cold, passing only on-disk artifact paths (`CHARTER.md`, `REPORT.md`, `01_derive.py`, `02_solve.py`, `03_kill_tests.py`, `04_figures.py`, `results.json`, figures, and `ledger/claims.json`) without justifying chain-of-thought.

***

## Round 1 (`050642df-eb13-4761-a3ea-2c8de33c72aa`): `FAIL` (`3 P0, 2 P1, 4 P2`)

### Findings & Falsifiable Resolutions
1. **`P0-1` (Theorem 1(3) sign/inequality reversal, false 1-iteration $w = 2$ recovery claim, wrong `w = 1` polynomial, and trivial `0.5` root):**
   - *Defect:* $d^{(1)}(q_0) < 0$ requires $3\operatorname{atanh}(\tau^5) > \operatorname{atanh}(\tau)$ (reversed sign, $p < p_1^* \approx 0.091157$ where $u = \tau^2$ solves $u^6 + u^5 - 2u^4 - 2u^3 - 2u^2 + u + 1 = 0$), and `minimum_sum` requires $\alpha > 1/3$; `01_derive.py` evaluated the wrong polynomial and converged to the trivial root $p = 0.5$; for $w = 2$ sharing $c_0$, $d^{(1)}(q_i) > 0$ at $t=1$ ($\hat{e}^{(1)} = 0$) while $p_2^* \approx 0.039464$ governs the iteration-1 extrinsic message flip $m_{q_i \to c_0}^{(1)} < 0$; and `minimum_sum` iteration-2 bounds lacked an explicit graph derivation and `ldpc` cross-check.
   - *Resolution:* Corrected the exact `SymPy` factorization (`sympy_girth6_w1_poly_residual = 0`) and 50-digit `mpmath` root (`p1_star = 0.09115655947194207`) in `01_derive.py`, verified against `ldpc.BpDecoder(max_iter=1)` around $p_1^*$; derived the exact iteration-2 `minimum_sum` inequalities ($d^{(2)}(q_i) \le (1 - 2\alpha)(1 + \alpha)\Lambda_0 < 0$ for $\alpha > 1/2$ and $d^{(2)}(v) \ge \min(1 - \alpha, 1 + \alpha - 4\alpha^2, 1 + 3\alpha - 6\alpha^2)\Lambda_0 = (1 + \alpha - 4\alpha^2)\Lambda_0 > 0$ for $\alpha < (1 + \sqrt{17})/8$) from `max_bridges_per_sat_check <= 1`, cross-checking `1,394 / 1,394` pairs across all five Bravyi BB codes in `ldpc.BpDecoder(max_iter=2, ms_scaling_factor=0.625)`; and updated `REPORT.md`, `01_derive.json`, and `results.json`.
2. **`P0-2` (Theorem 3(2) Monolithic Cap Obstruction overstated for general $C_{\mathrm{mono}} \subseteq V$):**
   - *Defect:* A single column $j \in V \setminus C$ of weight $d_v$ can touch up to $d_v$ disjoint check blocks $M_i$, so $k_{\max} < r_{\mathrm{unsat}}$ fails when $C_{\mathrm{mono}}$ is unrestricted over $V$ unless the blocks belong to globally check-disjoint Tanner-graph components.
   - *Resolution:* Restricted $k_{\max} < r_{\mathrm{unsat}}$ explicitly to $C_{\mathrm{mono}} \subseteq C$ (and globally check-disjoint Tanner-graph components over $V$), added the exact general-$V$ lower bound $k_{\max} < \lceil r_{\mathrm{unsat}} / d_v^{\max} \rceil$, and added the global-$V$ verification assertion in `01_derive.py`.
3. **`P0-3` (Stale/contradictory `KT4` percolation threshold and metric in `results.json` `domain_of_validity.caveats`):**
   - *Defect:* `results.json:478` cited `~0.045--0.065` decreasing with code size and `max_i |C_i| / N_cols >= 0.50`, contradicting the measured `KT4` results (`p_perc* in [0.0761, 0.0849]` measured via `max_i |M_i| / M >= 0.50` and pivot-rank saturation).
   - *Resolution:* Updated `03_kill_tests.py` and re-emitted `results.json` with the exact measured `p_perc* in [0.0761, 0.0849]` and rank-saturation bounds.
4. **`P1-1` & `P1-2` (Theorem 3(1) closure hypotheses and per-stage `PC-NGC` hyperparameter documentation):**
   - *Resolution:* Added explicit row-closure ($M_i = M(C_i)$, $H[M^c, C] = 0$) and exterior-consistency ($\operatorname{supp}(\tilde{s}) \subseteq M$) hypotheses to Theorem 3(1) in `REPORT.md`, and exported `per_stage_overrides` in `results.json["parameters"]["pc_ngc_decoder"]` and `REPORT.md` Section 3.
5. **`P2-1`..`P2-4` (`280` -> `290` docstring count in `02_solve.py`, odd-$d_v$ $d_{\mathrm{cl}} = 6$ parity line in `REPORT.md`, `ylim(-7.5, 1.5)` in `04_figures.py` `fig1(a)`, and creating `REFEREE_AUDIT.md`):**
   - *Resolution:* Applied all four polish fixes across `02_solve.py`, `REPORT.md`, `04_figures.py`, and `REFEREE_AUDIT.md`, re-ran `01_derive.py`, `03_kill_tests.py`, and `04_figures.py`, and re-passed `physics_audit_results` (`0` errors, `0` warnings).

***

## Round 2 (`4878e2f2-21be-417a-aa89-f649ada7cd54`): **`PASS` (`0 P0, 0 P1, 3 P2`)**

### Outcome & Final `P2` Polish Applied
Cold `referee-critic` Round 2 audited all seven formal verification axes across all code, JSON, figure, and Markdown artifacts and issued an explicit **`PASS` (`0 P0, 0 P1`)**, clearing `CLM-WS01-01` (`PROVEN_ANALYTIC`) and `CLM-WS01-02` (`CAVEATED`, preserving `CLM-WS01-RET-01` as `RETRACTED`) for Control Tower promotion into `ledger/claims.json`. All three optional `P2` polish suggestions were also immediately applied and re-verified:
1. **`P2-1` (Open $\alpha$ endpoints avoiding exact zero-LLR tie boundaries at $\alpha = 1/2$ and $\alpha = 1$):** Restricted Theorem 1's unconditional `minimum_sum` intervals to $\alpha \in (1/2, 1)$ (Steane weight-4 false snap) and $\alpha \in (1/3, 1)$ (girth-6 $w=1$ / check-disjoint $w=2$ 1-iteration recovery) in `CHARTER.md` and `REPORT.md`.
2. **`P2-2` (Explicit global inconsistency aggregation across Stage 2C, Stage 2D, `KT2`, and `KT4`):** Updated `03_kill_tests.py` to compute `max_pc_ngc_all_incons` over all code-capacity, Stage 2D, `KT2`, and `KT4` sweeps (`0.0`), re-ran `03_kill_tests.py` (`185.6s`), and re-passed `physics_audit_results` (`0` errors, `0` warnings).
3. **`P2-3` (`fig1(b)` legend & summary-box spacing):** Placed the `fig1(b)` legend in 2 columns above `100%` (`ylim(-0.05, 250)`) and centered the summary box at `(0.97, 0.63)` in `04_figures.py` so the `[[7,1,3]]` `w = 2` (`85.7%`) marker and `[[90,8,10]]` curve are completely unobstructed.
