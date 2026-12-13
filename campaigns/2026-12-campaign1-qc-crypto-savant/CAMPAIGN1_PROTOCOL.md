# Campaign 1 Protocol: Quantum Computing & Cryptography White-Space Discovery & Dual-Family Verification (`subq-savant`)

**Campaign ID:** `2026-12-campaign1-qc-crypto-savant`  
**Workspace:** `quantum-computing-exploration` (dedicated QC & Cryptography Control Tower; cross-collides read-only with `../physics-exploration/science-exploration/ledger/CLAIMS.md`)  
**Execution Mode:** Mode A (Serial Control Tower dispatching isolated fresh-context `self` workers; atomic verification & git commit after every session)  
**Target Realms (`reproducibility/domains/`):** `qec-fault-tolerance`, `pqc-quantum-cryptanalysis`, `quantum-cryptography-protocols`  
**Lane / Track Allocation:** `WS-01`..`WS-06` (`sandbox/sbx_01_*`..`sbx_06_*`), graduating surviving or exact no-go lanes to `streams/ws_0X_*` and `papers/track1_*`..`track6_*`

***

## 1. Three Isolated Quantum Computing & Cryptography Pillars

1. **Pillar 1 (`C1-P1`, `WS-01` / `WS-02`, realm `qec-fault-tolerance`):** Quantum Error Correction, Homological & Floquet `qLDPC` Codes (` bivariate-bicycle`, hypergraph-product, quantum Tanner, dynamical/Floquet circuits), Biased / Correlated / Non-Markovian Hardware Noise Walls & Sub-Threshold Decoding Trade-Offs (`BP-OSD`, Union-Find, `MWPM`, localized window / erasure-assisted decoders, and magic-state cultivation/distillation).
2. **Pillar 2 (`C1-P2`, `WS-03` / `WS-04`, realm `pqc-quantum-cryptanalysis`):** Post-Quantum Cryptography (`ML-KEM` / `ML-DSA` module lattices, `NTRU`, code-based `HQC`/`Classic McEliece` syndrome decoding-failure tails, `QROM` / hybrid key-exchange reduction tightness) & Realistic Fault-Tolerant Quantum Cryptanalysis Resource Walls (`T`-count, magic-state routing congestion, and correlated/non-stationary noise ceilings on Shor, Regev multi-dimensional lattice factoring, and depth-bounded Grover/quantum-walk key search).
3. **Pillar 3 (`C1-P3`, `WS-05` / `WS-06`, realm `quantum-cryptography-protocols`):** Quantum Cryptographic Protocols: Finite-Key & Imperfect-Device `QKD` (`DI-QKD`, `MDI`/`Twin-Field`, and `CV-QKD` under realistic detector blinding/afterpulsing, phase drift, and trojan/modulator side-channels), Certified Deletion, Unclonable Encryption / Quantum Money, and Position / Commitment No-Go Escapes.

***

## 2. Standard 5-Step Per-Pillar Discovery + Wave 1 Scout Protocol

Each isolated pillar session (`C1-P1`, `C1-P2`, `C1-P3`) executes strictly inside its assigned write scope and obeys `.agents/rules/defensive_crypto_and_scope.md`:
1. **Full-Text Corpus Assembly (`archive/raw_inputs/campaign1_corpora/pillarN/`, gitignored):**
   - Query `literature-search-openalex` and `literature-search-arxiv` (`2021--2026` frontier preprints + canonical foundational papers across `quant-ph`, `cs.CR`, `cs.IT`, `cs.CC`).
   - Download `25--35` full-text papers (preferring arXiv `.tex` source via `paper-finder`, falling back to `paper-processing` PDF text) and emit `corpus_manifest.json` recording arXiv IDs, titles, years, and license URLs.
2. **Deterministic Bundling (`savant_bundle`, `\$0` local):**
   - Bundle the pillar `.tex` corpus + local `intent/global.md` + `ledger/CLAIMS.md` + `CONTROL_TOWER.md` + `~/.gemini/serendipity/sparks.jsonl`, passing `../physics-exploration/science-exploration/ledger/CLAIMS.md` via `--ref-paths` (`reference_paths`) and attaching verified `book-shelf` slices:
     - `C1-P1` (`QEC`): `mackay--information-theory-inference-and-learning-algorithms` (pp. `568--610`, Sparse Graph & `LDPC` Codes) + `gallier--algebra-topology-differential-calculus-and-optimization-theory` (pp. `971--1020` Symplectic/Bilinear Forms; pp. `1260--1310` PID Modules & Normal Forms).
     - `C1-P2` (`PQC & Cryptanalysis`): `gallier--algebra-topology-differential-calculus-and-optimization-theory` (pp. `1260--1310` Modules & Normal Forms; pp. `1640--1705` Polyhedral Cones & Farkas Lemma) + `mackay--information-theory-inference-and-learning-algorithms` (pp. `568--595` Parity-Check Decoding Floors).
     - `C1-P3` (`Quantum Protocols`): `gallier--algebra-topology-differential-calculus-and-optimization-theory` (pp. `1683--1705` Hilbert-Space Farkas; pp. `1775--1825` KKT & Convex Duality) + `mackay--information-theory-inference-and-learning-algorithms` (pp. `140--175` Channel Capacity & Relative Entropy).
   - Inspect `dry_run: true` first (keep cold bundle `< 2.5M` tokens and `<= \$0.35`).
3. **Warm-Prefix Savant Mining (`savant_cli.py` + `savant_query`):**
   - Run 1 cold `savant_audit` via `savant_cli.py` (`AGY_TIMEOUT=2700`, `reasoning_effort="low"`, `--confirm-cost`, `--out-file`) with `preset="serendipity_tension"` to surface `3--5` exact `(paper_id, section, theorem/equation)` cross-paper assumption collisions.
   - Immediately on the same warm `bundle_id` (`reasoning_effort` locked, `--out-dir` incremental flushing, strictly 1 focused question per call), run 3 sequential `savant_query` calls:
     - `Q1`: Cross-subfield regime contradiction matrix (which assumption in Paper A breaks under the realistic noise/side-channel/finite-blocklength regime of Paper B, and which apparent debates are already resolved in the corpus?).
     - `Q2`: Cross-program mathematical tool transfer from `science-exploration` (`49` claims + `19` `KillWall`s: rational Farkas `IIS` certificates, Tarjan cycle-curl quotients, rank-1 Dyson/Schur channel collapse, Cauchy/Parseval sum-rule walls, feedback-decoupled covariance cancellation), `sparks.jsonl`, and `book-shelf` (`MacKay` + `Gallier`).
     - `Q3`: Local dual-solver falsifiability triage (ranking candidate conjectures where exact `Stim`/`PyMatching`/`ldpc`/`galois`, `SymPy`/`Fraction`/`Z3`, or primal-dual `CVXPY`/`SCS` + `50`-digit `mpmath` oracles can execute a decisive 30-minute kill-test).
4. **Blinded 4-Lens Serendipity Divergence + Savant Novelty Gate:**
   - Run one full `serendipity-maximizer` v2.2 scan (`serendipity_plan_scan` -> 4 parallel blinded `orthogonal-lens` subagents -> `serendipity_evaluate_sparks` -> `serendipity_bind_sparks`) on the top domain-neutral `core_tension`.
   - Run `savant_audit(bundle_id=..., preset="spark_binding")` (or warm `savant_query` novelty check) against the full-text corpus to verify zero hidden prior-art overlap under alternate terminology before writing `probe.py`.
5. **Wave 1 Fast-Falsification Scouts (`sandbox/sbx_0X_<slug>/`):**
   - Execute 2 distinct fast-falsification scouts per pillar (`WS-01` & `WS-02` in `C1-P1`; `WS-03` & `WS-04` in `C1-P2`; `WS-05` & `WS-06` in `C1-P3`).
   - Each `probe.py` imports `enforce_thread_caps, stage_timeout` from `src.runtime_guard` (zero `/Users/` paths), runs under `.venv/bin/python -B`, checks un-clamped algebraic/SDP/stabilizer invariants + independent dual-solver parity + matched negative control + hostile kill-test, and emits canonical `probe_results.json` and `NOTES.md` (`<= 150` lines, zero em-dashes), alongside `campaigns/2026-12-campaign1-qc-crypto-savant/pillarN_report.md` (with 3-part **Plain-Language Summary** and literature compliance footer) and `pillarN_savant_telemetry.json`.

***

## 3. Wave 2 Dual-Family Verification & Publication Protocol

For every surviving, narrowed, or sharp analytical no-go lane ratified by the Commander at Control Tower Gate 1:
1. **Formal Stream (`streams/ws_0X_<slug>/`):** `CHARTER.md`, `01_derive.py`, `02_solve.py`, `03_kill_tests.py` (`>= 3` independent kill-tests), `04_figures.py` (300-DPI publication figures), `results.json`, and `REPORT.md`, passing `physics_audit_results` (`0` errors).
2. **Dual-Family Cold Audit (Target-Isolated `--ref-paths`):**
   - **Gemini blinded `referee-critic`:** Multi-round cold review of derivations, dual-solver code, `results.json`, and manuscript until `0` `P0`/`P1` findings.
   - **SubQ Savant whole-bundle audit (`savant_cli.py bundle --ref-paths` + `AGY_TIMEOUT=2700` `--out-dir`):** Wrap `streams/ws_0X_*/` + `papers/trackX_*/main.tex` + `generated_numbers.tex` inside `<TARGET_UNDER_REVIEW>` and full-text cited `.tex` prior-art sources inside `<PRIOR_ART_REFERENCE_READONLY>` (`0` cross-file identity bleed) to verify equation-to-code parity, theorem scope, and prior-art attribution.
3. **Publication & Zenodo Readiness:** `citation-checker`, `physics_sync_latex`, single-column `jheppub.sty` + Page-2 3-part **Plain-Language Summary** + **AI-Assisted Workflow Disclosure**, `physics_audit_manuscript(run_compile=true)`, clean 8-file arXiv `.tar.gz`, and `reproducibility/domains/<realm>/<study-slug>/` capsule (`README.md`, `zenodo.json`, smoke test) passing `.venv/bin/python -B verify_release.py`.
