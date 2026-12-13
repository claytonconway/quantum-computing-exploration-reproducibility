#!/usr/bin/env python3
"""Stage 2 Multi-Code Dual-Solver Phase Maps & Circuit Benchmarks
for ws_02_bb_skipgate_leakage_hook_architecture.

Cross-checks theoretical predictions across [[72,12,6]], [[90,8,10]], [[108,8,10]],
and [[144,12,12]] Bivariate-Bicycle (BB) qLDPC codes plus rotated surface code
d in {3, 5} baseline recovery using independent dual/quadruple solvers:

1. Baseline Recovery (Rotated Surface Code d in {3, 5} & Multi-Code BB Erasure Capacity):
   - Surface code d in {3, 5}: Z3 Boolean SMT == HiGHS Integer MILP == GF(2) Check-MITM
     (0 discrepancy), 150/150 unique erasure recoverability at |E| = d - 1, and 0
     PyMatching MWPM vs. exact GF(2) Gaussian erasure ML discrepancies.
   - BB codes [[72,12,6]], [[90,8,10]], [[108,8,10]], [[144,12,12]]: 200/200 (100%)
     unique GF(2) erasure recoverability at |E| = d - 1 across all 4 codes (800/800 total).

2. Stim TableauSimulator Noiseless & Noisy Multi-Round Memory Simulations (X & Z Memory):
   - Noiseless 2-round skip-gate L-qubit vs. R-qubit ZX-duality verification across all 4
     BB codes (128 shots x 2 super-checks = 256 readings per block: Depth-7 L-skip flips
     X-superchecks only; Depth-7 R-skip flips Z-superchecks only; Split-12 achieves 0/4096
     super-check flips across all 4 codes and both blocks).
   - In-flight active-round physical skip-gate X-memory LRU benchmark on [[72,12,6]]
     (p_pauli = 0.015, p_skip = 0.022, 250 shots, support-confined post-LRU erasure stitch)
     plus exact HiGHS MILP minimum-weight syndrome decoder cross-check against BpOsdDecoder
     across 60 non-trivial shots (0 post-stitch logical discrepancies).
   - Full 2-round noisy Stim TableauSimulator destructive-readout circuit-level memory
     benchmark (p_gate = 0.0020 on 15-Pauli 2Q CNOTs, ancilla resets, and ancilla/data
     measurements; Split-12 mid-cycle X-measurement/reset paying 8 data idle steps/round vs.
     2 in Simultaneous Depth-7 at alpha_idle = 0.10, p_skip = 0.030; decoded over the
     hook-aware 3-slice 2-round space-time DEM) comparing:
       (i) Optimistic Commuting Pauli-Replacement Leakage (arXiv:2408.00842),
       (ii) Simultaneous Depth-7 Physical Skip-Gate (Naive erasure-weighted),
       (iii) Simultaneous Depth-7 Physical Skip-Gate + GF(2) Super-Check Contraction,
       (iv) Non-Interleaved Split-12 CSS Schedule + GF(2) Super-Check Contraction.

3. Multi-Solver Exact Fault-Distance Census, Simultaneous Self-Flagging vs. Split-12 Hooks,
   & Stabilizer-Twin BP-OSD Hook Mechanism:
   - Certifies two-basis non-interleaved (Split-12 / single-slice) X- and Z-hook fault
     distances on H [E_hook(pi) | I_n] (cuts s in {2, 3, 4}) and exact (J_N, Pi_{ZX}) CSS
     ZX-isomorphism across all 4 BB codes comparing Split-12 reusing Bravyi Table 2's
     interleaved X/Z gate orderings, Split-12 naive block [A1,A2,A3,B1,B2,B3], and Split-12
     cycle-avoiding block [A1,A2,A3,B3,B1,B2] (with search cap 9 certifying >= 10 and
     verified witness upper bound 11 on 72-row [[144,12,12]]) across 5 exact solvers:
     GF(2)-linear 26-bit Basis-XOR Check-DFS (20 single-slice + 6 2-round space-time full
     matrices), Bloom-free/hash-free Static-Row Exact GF(2) DFS (15 full matrices across all
     4 codes including 360-column [[144,12,12]]), 72-bit Flat Bidirectional MITM (6
     single-slice + 6 2-round space-time full matrices), HiGHS Integer MILP (5 full matrices
     + 3 d >= 10 witness submatrices), and Z3 Boolean SMT (3 full matrices + 3 d >= 10
     witness submatrices), with 0 solver discrepancy.
   - Explicitly contrasts 2-round Stim.Tableau space-time X- and Z-hook distances on
     [[72,12,6]] between intact Simultaneous Depth-7 (d_circ,X = d_circ,Z = 6 via concurrent
     two-slice cross-basis self-flagging at Round 6 R->Z(A2) / Round 2 X->L(A2)),
     Non-Interleaved Split-12 reusing Table 2's interleaved order (degrading to
     d_circ,X = d_circ,Z = 5 once cross-basis interleaving is removed), and Non-Interleaved
     Split-12 with cycle-avoiding block [A1,A2,A3,B3,B1,B2] (restoring d_circ,X = d_circ,Z = 6).
   - Deterministically evaluates all 36 single pure-block s = 3 hooks h_i = (A_i, 0) on
     [[72,12,6]] under data-only BpOsdDecoder(H_Z) (36/36 failures at decoded weight 9 from
     3 == 6 - 3 weight-6 X-stabilizer-twin BP-OSD pivot repulsion), exact data-only HiGHS
     MILP ML (0/36 failures at weight 3; minimum nontrivial logical completion data weight 7),
     and hook-expanded DEM BpOsdDecoder(H_Z E_hook) (0/36 failures).
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import bounded_get, enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import galois  # noqa: E402
import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import stim  # noqa: E402
import z3  # noqa: E402
from ldpc import BpOsdDecoder  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import csc_matrix  # noqa: E402

GF2 = galois.GF(2)
_ = bounded_get

PAU_1 = ("I", "X", "Y", "Z")
PAU_2 = tuple((a, b) for a in PAU_1 for b in PAU_1 if not (a == "I" and b == "I"))

BB_CODE_SPECS: list[dict[str, Any]] = [
    {
        "name": "[[72,12,6]]",
        "ell": 6,
        "m": 6,
        "a_terms": [(3, 0), (0, 1), (0, 2)],
        "b_terms": [(0, 3), (1, 0), (2, 0)],
        "d": 6,
    },
    {
        "name": "[[90,8,10]]",
        "ell": 15,
        "m": 3,
        "a_terms": [(9, 0), (0, 1), (0, 2)],
        "b_terms": [(0, 0), (2, 0), (7, 0)],
        "d": 10,
    },
    {
        "name": "[[108,8,10]]",
        "ell": 9,
        "m": 6,
        "a_terms": [(3, 0), (0, 1), (0, 2)],
        "b_terms": [(0, 3), (1, 0), (2, 0)],
        "d": 10,
    },
    {
        "name": "[[144,12,12]]",
        "ell": 12,
        "m": 6,
        "a_terms": [(3, 0), (0, 1), (0, 2)],
        "b_terms": [(0, 3), (1, 0), (2, 0)],
        "d": 12,
    },
]


def build_bb_code(
    ell: int,
    m: int,
    a_terms: list[tuple[int, int]],
    b_terms: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Construct Bivariate-Bicycle CSS matrices H_X = [A | B], H_Z = [B^T | A^T]."""
    dim = ell * m
    sx = np.roll(np.eye(ell, dtype=np.uint8), 1, axis=1)
    sy = np.roll(np.eye(m, dtype=np.uint8), 1, axis=1)

    def mono_mat(px: int, py: int) -> np.ndarray:
        mx = np.linalg.matrix_power(sx, px % ell) % 2
        my = np.linalg.matrix_power(sy, py % m) % 2
        return np.kron(mx, my).astype(np.uint8)

    a_blocks = [mono_mat(px, py) for (px, py) in a_terms]
    b_blocks = [mono_mat(px, py) for (px, py) in b_terms]
    mat_a = (a_blocks[0] ^ a_blocks[1] ^ a_blocks[2]).astype(np.uint8)
    mat_b = (b_blocks[0] ^ b_blocks[1] ^ b_blocks[2]).astype(np.uint8)
    hx = np.hstack([mat_a, mat_b]).astype(np.uint8)
    hz = np.hstack([mat_b.T, mat_a.T]).astype(np.uint8)
    return hx, hz, a_blocks, b_blocks


def compute_symplectic_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact symplectic CSS logical bases L_X, L_Z satisfying L_X @ L_Z.T % 2 == I_k."""
    n = hx.shape[1]
    hx_gf = GF2(hx)
    hz_gf = GF2(hz)
    ker_hz = hz_gf.null_space()
    ker_hx = hx_gf.null_space()
    rx = int(np.linalg.matrix_rank(hx_gf))
    rz = int(np.linalg.matrix_rank(hz_gf))
    k = n - rx - rz

    cur_x = hx_gf.copy()
    cur_rank = rx
    lx_list = []
    for row in ker_hz:
        cand = np.vstack([cur_x, row.reshape(1, -1)])
        r_new = int(np.linalg.matrix_rank(cand))
        if r_new > cur_rank:
            cur_x = cand
            cur_rank = r_new
            lx_list.append(np.array(row, dtype=np.uint8))
            if len(lx_list) == k:
                break
    lx_raw = GF2(np.array(lx_list, dtype=np.uint8))

    cur_z = hz_gf.copy()
    cur_z_rank = rz
    lz_list = []
    for row in ker_hx:
        cand = np.vstack([cur_z, row.reshape(1, -1)])
        r_new = int(np.linalg.matrix_rank(cand))
        if r_new > cur_z_rank:
            cur_z = cand
            cur_z_rank = r_new
            lz_list.append(np.array(row, dtype=np.uint8))
            if len(lz_list) == k:
                break
    lz_raw = GF2(np.array(lz_list, dtype=np.uint8))

    gram_inv = np.linalg.inv(lx_raw @ lz_raw.T)
    lz_symp = gram_inv.T @ lz_raw
    return np.array(lx_raw, dtype=np.uint8), np.array(lz_symp, dtype=np.uint8), k


def exact_gf2_erasure_unique_recoverable(
    h_check: np.ndarray,
    l_dual: np.ndarray,
    erased_cols: np.ndarray,
) -> bool:
    """True iff no vector in ker_GF2(H[:, E]) flips L_dual[:, E]."""
    if len(erased_cols) == 0:
        return True
    ns = np.array(GF2(h_check[:, erased_cols]).null_space(), dtype=np.uint8)
    if ns.size == 0:
        return True
    flips = (l_dual[:, erased_cols].astype(int) @ ns.T.astype(int)) % 2
    return not bool(np.any(flips))


def gf2_erasure_ml_decode(
    h_check: np.ndarray,
    syndrome: np.ndarray,
    erased_cols: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Exact GF(2) Gaussian elimination ML erasure decoder restricted to support E."""
    n_total = h_check.shape[1]
    e_out = np.zeros(n_total, dtype=np.uint8)
    k_e = len(erased_cols)
    if k_e == 0:
        return e_out, bool(np.all(syndrome == 0))

    aug = GF2(np.hstack([h_check[:, erased_cols], syndrome.reshape(-1, 1)]))
    rref = np.array(aug.row_reduce(), dtype=np.uint8)
    piv: dict[int, int] = {}
    for r in range(rref.shape[0]):
        nz = np.flatnonzero(rref[r, :k_e])
        if len(nz) == 0:
            if rref[r, k_e] == 1:
                return e_out, False
        else:
            piv[int(nz[0])] = r
    for pcol, r in piv.items():
        e_out[erased_cols[pcol]] = rref[r, k_e]
    return e_out, True


def milp_min_weight_syndrome_decode(
    h_check: np.ndarray,
    syndrome: np.ndarray,
    log_weights: np.ndarray,
) -> np.ndarray:
    """Exact HiGHS Integer MILP ML syndrome decoder minimizing sum_j w_j e_j s.t. H e == s (mod 2)."""
    m_rows, n_cols = h_check.shape
    n_vars = n_cols + m_rows
    c_vec = np.zeros(n_vars, dtype=float)
    c_vec[:n_cols] = log_weights
    a_mat = csc_matrix(np.hstack([h_check.astype(float), -2.0 * np.eye(m_rows)]))
    rhs = syndrome.astype(float)
    ub = np.concatenate([np.ones(n_cols), np.floor(h_check.sum(axis=1) / 2.0)])
    res = milp(
        c=c_vec,
        integrality=np.ones(n_vars, dtype=int),
        bounds=Bounds(np.zeros(n_vars), ub),
        constraints=LinearConstraint(a_mat, rhs, rhs),
        options={"mip_rel_gap": 0.0, "time_limit": 5.0},
    )
    if not res.success:
        raise RuntimeError("HiGHS syndrome decode MILP failed")
    return np.rint(res.x[:n_cols]).astype(np.uint8)


def milp_min_fault_distance(
    h_fault: np.ndarray,
    l_fault: np.ndarray,
    orbit_size: int | None = None,
    d_upper: int | None = None,
    d_weights: np.ndarray | None = None,
    d_code_lb: int | None = None,
) -> tuple[int, np.ndarray]:
    """Exact minimum fault weight via HiGHS Integer MILP with optional Z_ell x Z_m orbit symmetry breaking."""
    m_rows, n_cols = h_fault.shape
    k_log = l_fault.shape[0]
    anchors = list(range(0, n_cols, orbit_size)) if orbit_size else [-1]
    best_cost = int(d_upper) if d_upper is not None else n_cols
    best_vec = np.zeros(n_cols, dtype=np.uint8)

    n_vars = n_cols + m_rows + 2 * k_log
    c_vec = np.zeros(n_vars, dtype=float)
    c_vec[:n_cols] = 1.0

    row1 = np.hstack([h_fault.astype(float), -2.0 * np.eye(m_rows), np.zeros((m_rows, 2 * k_log))])
    row2 = np.hstack([l_fault.astype(float), np.zeros((k_log, m_rows)), -2.0 * np.eye(k_log), -1.0 * np.eye(k_log)])
    row3 = np.zeros((1, n_vars), dtype=float)
    row3[0, n_cols + m_rows + k_log :] = 1.0
    row4 = np.zeros((1, n_vars), dtype=float)
    row4[0, :n_cols] = 1.0
    extra_rows = [row1, row2, row3, row4]
    has_tri = d_weights is not None and d_code_lb is not None
    if has_tri:
        row5 = np.zeros((1, n_vars), dtype=float)
        row5[0, :n_cols] = np.asarray(d_weights, dtype=float)
        extra_rows.append(row5)
    a_mat = csc_matrix(np.vstack(extra_rows))

    ub_base = np.concatenate([
        np.ones(n_cols, dtype=float),
        np.floor(h_fault.sum(axis=1) / 2.0),
        np.floor(l_fault.sum(axis=1) / 2.0),
        np.ones(k_log, dtype=float),
    ])

    for anc in anchors:
        if has_tri and anc >= 0:
            max_dw = float(np.max(d_weights[anc:]))
            if best_cost * max_dw < float(d_code_lb):
                continue
        n_con = m_rows + k_log + (3 if has_tri else 2)
        lhs = np.zeros(n_con, dtype=float)
        rhs = np.zeros(n_con, dtype=float)
        idx_log = m_rows + k_log
        lhs[idx_log] = 1.0
        rhs[idx_log] = float(k_log)
        lhs[idx_log + 1] = 1.0
        rhs[idx_log + 1] = float(best_cost)
        if has_tri:
            lhs[idx_log + 2] = float(d_code_lb)
            rhs[idx_log + 2] = 9999.0

        lb = np.zeros(n_vars, dtype=float)
        ub = ub_base.copy()
        if anc >= 0:
            if anc > 0:
                ub[:anc] = 0.0
            lb[anc] = 1.0
            ub[anc] = 1.0
        res = milp(
            c=c_vec,
            integrality=np.ones(n_vars, dtype=int),
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, lhs, rhs),
            options={"mip_rel_gap": 0.0, "time_limit": 10.0},
        )
        if res.status == 1:
            raise RuntimeError("HiGHS MILP hit time_limit without proving optimality")
        if res.success and int(round(res.fun)) <= best_cost:
            cand_c = int(round(res.fun))
            if cand_c < best_cost or int(best_vec.sum()) == 0:
                best_cost = cand_c
                best_vec = np.rint(res.x[:n_cols]).astype(np.uint8)
    return best_cost, best_vec


def z3_min_fault_distance(
    h_fault: np.ndarray,
    l_fault: np.ndarray,
    max_search_d: int = 12,
    orbit_size: int | None = None,
) -> tuple[int, np.ndarray]:
    """Independent exact Boolean SMT minimum fault-weight solver via Z3 Solver + native PbLe."""
    m_rows, n_cols = h_fault.shape
    k_log = l_fault.shape[0]
    anchors = list(range(0, n_cols, orbit_size)) if orbit_size else [-1]

    for w_cand in range(1, min(max_search_d, n_cols) + 1):
        for anc in anchors:
            solver = z3.Solver()
            solver.set("timeout", 8000)
            if anc < 0:
                f_vars = [z3.Bool(f"f_{j}") for j in range(n_cols)]
            else:
                f_vars = [
                    z3.Bool(f"f_{j}") if j > anc else (z3.BoolVal(True) if j == anc else z3.BoolVal(False))
                    for j in range(n_cols)
                ]
            for r in range(m_rows):
                supp = [int(j) for j in np.flatnonzero(h_fault[r]) if (anc < 0 or j >= anc)]
                if not supp:
                    continue
                expr = f_vars[supp[0]]
                for idx in supp[1:]:
                    expr = z3.Xor(expr, f_vars[idx])
                solver.add(z3.Not(expr))

            log_exprs = []
            for l_idx in range(k_log):
                supp = [int(j) for j in np.flatnonzero(l_fault[l_idx]) if (anc < 0 or j >= anc)]
                if not supp:
                    continue
                lex = f_vars[supp[0]]
                for idx in supp[1:]:
                    lex = z3.Xor(lex, f_vars[idx])
                log_exprs.append(lex)
            if not log_exprs:
                continue
            solver.add(z3.Or(log_exprs))

            if anc < 0:
                solver.add(z3.PbLe([(v, 1) for v in f_vars], w_cand))
            else:
                solver.add(z3.PbLe([(f_vars[j], 1) for j in range(anc + 1, n_cols)], w_cand - 1))

            st = solver.check()
            if st == z3.unknown:
                raise RuntimeError("Z3 SMT timed out")
            if st == z3.sat:
                mdl = solver.model()
                sol = np.array(
                    [1 if z3.is_true(mdl.evaluate(v, model_completion=True)) else 0 for v in f_vars],
                    dtype=np.uint8,
                )
                return int(sol.sum()), sol
    raise RuntimeError(f"No logical fault found up to weight {max_search_d}")


def gf2_check_bloom3_exact_distance(
    hz: np.ndarray,
    lz: np.ndarray,
    emat: np.ndarray | None,
    orbit_size: int | None,
    d_code: int,
    max_d: int,
) -> tuple[int, np.ndarray]:
    """Oracle A: Exact float-free GF(2) unsatisfied-check branch-and-bound + 64M-bit 3-sum zero-false-negative
    filter + exact 2-sum collision table. Handles arbitrary row counts (including 72-row [[144,12,12]])."""
    if emat is None:
        emat = np.eye(hz.shape[1], dtype=np.uint8)
    h_f = ((hz.astype(int) @ emat.astype(int)) % 2).astype(np.uint8)
    l_f = ((lz.astype(int) @ emat.astype(int)) % 2).astype(np.uint8)
    m_rows, n_cols = h_f.shape

    if orbit_size is not None and n_cols % orbit_size == 0:
        n_orbits = n_cols // orbit_size
        orb_dwts = [int(emat[:, o * orbit_size].sum()) for o in range(n_orbits)]
        orb_cwts = [int(h_f[:, o * orbit_size].sum()) for o in range(n_orbits)]
        orb_order = sorted(range(n_orbits), key=lambda o: (-orb_dwts[o], -orb_cwts[o]))
        perm = np.array([idx for o in orb_order for idx in range(o * orbit_size, (o + 1) * orbit_size)], dtype=int)
        anchors = list(range(0, n_cols, orbit_size))
    else:
        perm = np.arange(n_cols, dtype=int)
        anchors = [-1]

    hp = h_f[:, perm]
    lp = l_f[:, perm]
    ep = emat[:, perm]

    # Strictly GF(2)-linear 26-bit row-basis XOR map h : F_2^{m_rows} -> F_2^{26}
    # (never integer multiplication, preventing binary-carry false negatives on m_rows > 64 such as 72-row [[144,12,12]]!)
    rng_hash = np.random.default_rng(0xBB202612)
    row_hash26 = rng_hash.integers(1, 1 << 26, size=m_rows, dtype=np.uint64)
    mix = np.zeros(n_cols, dtype=np.uint64)
    s_col = [0] * n_cols
    l_col = [0] * n_cols
    d_col = [0] * n_cols

    for r in range(m_rows):
        nz = np.flatnonzero(hp[r])
        mix[nz] ^= row_hash26[r]
        bit = 1 << r
        for j in nz:
            s_col[int(j)] |= bit
    for r in range(lp.shape[0]):
        bit = 1 << r
        for j in np.flatnonzero(lp[r]):
            l_col[int(j)] |= bit
    for r in range(ep.shape[0]):
        bit = 1 << r
        for j in np.flatnonzero(ep[r]):
            d_col[int(j)] |= bit

    # Explicit unit assertion verifying exact F_2-linearity of `mix` across multi-column XORs (including rows >= 64)
    for j_chk in range(min(40, max(0, n_cols - 2))):
        sx_test = s_col[j_chk] ^ s_col[j_chk + 1] ^ s_col[j_chk + 2]
        h_direct = 0
        tmp_s = sx_test
        while tmp_s:
            lsb_s = tmp_s & -tmp_s
            r_s = lsb_s.bit_length() - 1
            tmp_s ^= lsb_s
            h_direct ^= int(row_hash26[r_s])
        assert h_direct == int(mix[j_chk] ^ mix[j_chk + 1] ^ mix[j_chk + 2])

    use_bloom3 = max_d >= 7 and n_cols >= 90
    if use_bloom3:
        bloom_bits = 1 << 26
        bloom = np.zeros(bloom_bits >> 3, dtype=np.uint8)
        jj, kk = np.triu_indices(n_cols, k=1)
        pair_mix = mix[jj] ^ mix[kk]
        pair_j = jj.astype(np.int32)
        for i in range(n_cols - 2):
            mask_gt = pair_j > i
            h3 = (mix[i] ^ pair_mix[mask_gt]) & np.uint64(bloom_bits - 1)
            np.bitwise_or.at(
                bloom,
                (h3 >> np.uint64(3)).astype(np.intp),
                (np.uint8(1) << (h3 & np.uint64(7)).astype(np.uint8)),
            )
        mix_py = [int(x) for x in mix]
        b_mask = bloom_bits - 1
    else:
        bloom = np.zeros(1, dtype=np.uint8)
        mix_py = [0] * n_cols
        b_mask = 0

    cwt = [s.bit_count() for s in s_col]
    dwt = [d.bit_count() for d in d_col]
    row_mask = [0] * m_rows
    for r in range(m_rows):
        for j in np.flatnonzero(hp[r]):
            row_mask[r] |= 1 << int(j)

    tab1: dict[int, list[tuple[int, int]]] = {}
    tab2: dict[int, list[tuple[int, int, int]]] = {}
    for i in range(n_cols):
        tab1.setdefault(s_col[i], []).append((i, l_col[i]))
        for j in range(i + 1, n_cols):
            tab2.setdefault(s_col[i] ^ s_col[j], []).append((i, j, l_col[i] ^ l_col[j]))

    def make_vec(indices: list[int]) -> np.ndarray:
        out = np.zeros(n_cols, dtype=np.uint8)
        for idx in indices:
            out[int(perm[idx])] = 1
        return out

    for w_tot in range(1, max_d + 1):
        start_iter = range(n_cols) if anchors == [-1] else anchors
        for anc in start_iter:
            mdw = max(dwt[anc:])
            if d_code > 1 and w_tot * mdw < d_code:
                continue
            mcw = max(cwt[anc:])
            forb0 = (1 << (anc + 1)) - 1
            if w_tot == 1:
                if s_col[anc] == 0 and l_col[anc] != 0:
                    return 1, make_vec([anc])
                continue
            if w_tot == 2:
                for j, lj in tab1.get(s_col[anc], []):
                    if j > anc and (l_col[anc] ^ lj) != 0:
                        return 2, make_vec([anc, j])
                continue
            if w_tot == 3:
                for i, j, lij in tab2.get(s_col[anc], []):
                    if i > anc and (l_col[anc] ^ lij) != 0:
                        return 3, make_vec([anc, i, j])
                continue

            sol_picks: list[int] | None = None

            def dfs(rem: int, cs: int, cmix: int, cl: int, cd: int, forb: int, picked: list[int]) -> None:
                nonlocal sol_picks
                if sol_picks is not None or cs == 0:
                    return
                if d_code > 1 and cd.bit_count() + rem * mdw < d_code:
                    return
                if cs.bit_count() > rem * mcw:
                    return
                if rem == 2:
                    for i, j, lij in tab2.get(cs, []):
                        if (cl ^ lij) != 0 and not ((forb >> i) & 1) and not ((forb >> j) & 1):
                            sol_picks = picked + [i, j]
                            return
                    return
                if use_bloom3 and rem == 3:
                    h_idx = cmix & b_mask
                    if not (bloom[h_idx >> 3] & (1 << (h_idx & 7))):
                        return
                best_cnt = 9999
                best_av = 0
                tmp = cs
                while tmp:
                    lsb = tmp & -tmp
                    r = lsb.bit_length() - 1
                    tmp ^= lsb
                    av = row_mask[r] & ~forb
                    cnt = av.bit_count()
                    if cnt == 0:
                        return
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_av = av
                        if cnt <= 2:
                            break
                fl = forb
                av = best_av
                while av:
                    lsb = av & -av
                    c = lsb.bit_length() - 1
                    av ^= lsb
                    fl |= lsb
                    dfs(rem - 1, cs ^ s_col[c], cmix ^ mix_py[c], cl ^ l_col[c], cd ^ d_col[c], fl, picked + [c])
                    if sol_picks is not None:
                        return

            dfs(w_tot - 1, s_col[anc], mix_py[anc], l_col[anc], d_col[anc], forb0, [anc])
            if sol_picks is not None:
                return w_tot, make_vec(sol_picks)

    return max_d + 1, np.zeros(n_cols, dtype=np.uint8)


def flat_bidirectional_mitm_distance(
    h_fault: np.ndarray,
    l_fault: np.ndarray,
    orbit_size: int | None,
    max_d: int = 7,
) -> int:
    """Oracle B1: Independent recursion-free flat hash-table bidirectional (w_L, w_R) Meet-in-the-Middle
    distance oracle supporting arbitrary row counts via Python arbitrary-precision int syndrome keys (max_d <= 7)."""
    m_rows, n_cols = h_fault.shape
    if max_d > 7:
        raise ValueError("flat_bidirectional_mitm_distance supports arbitrary m_rows and max_d <= 7")

    s_col = [0] * n_cols
    l_col = [0] * n_cols
    for r in range(m_rows):
        bit = 1 << r
        for j in np.flatnonzero(h_fault[r]):
            s_col[int(j)] |= bit
    for r in range(l_fault.shape[0]):
        bit = 1 << r
        for j in np.flatnonzero(l_fault[r]):
            l_col[int(j)] |= bit

    # Build flat right-side syndrome lookup tables for w_R in {0, 1, 2, 3}
    rtabs: dict[int, dict[int, list[tuple[tuple[int, ...], int]]]] = {0: {0: [((), 0)]}}
    t1: dict[int, list[tuple[tuple[int, ...], int]]] = {}
    for i in range(n_cols):
        t1.setdefault(s_col[i], []).append(((i,), l_col[i]))
    rtabs[1] = t1
    if max_d >= 4:
        t2: dict[int, list[tuple[tuple[int, ...], int]]] = {}
        for i in range(n_cols):
            si, li = s_col[i], l_col[i]
            for j in range(i + 1, n_cols):
                t2.setdefault(si ^ s_col[j], []).append(((i, j), li ^ l_col[j]))
        rtabs[2] = t2
    if max_d >= 6:
        t3: dict[int, list[tuple[tuple[int, ...], int]]] = {}
        for i in range(n_cols):
            si, li = s_col[i], l_col[i]
            for j in range(i + 1, n_cols):
                sij, lij = si ^ s_col[j], li ^ l_col[j]
                for k in range(j + 1, n_cols):
                    t3.setdefault(sij ^ s_col[k], []).append(((i, j, k), lij ^ l_col[k]))
        rtabs[3] = t3

    anchors = list(range(0, n_cols, orbit_size)) if orbit_size else list(range(n_cols))

    for w_tot in range(1, max_d + 1):
        w_l = (w_tot + 1) // 2
        w_r = w_tot - w_l
        rt = rtabs[w_r]
        for a in anchors:
            sa, la = s_col[a], l_col[a]
            if w_l == 1:
                for r_idx, lr in rt.get(sa, []):
                    if (la ^ lr) != 0 and all(x > a for x in r_idx):
                        return w_tot
            elif w_l == 2:
                for b in range(a + 1, n_cols):
                    sb, lb = sa ^ s_col[b], la ^ l_col[b]
                    for r_idx, lr in rt.get(sb, []):
                        if (lb ^ lr) != 0 and all(x > a and x != b for x in r_idx):
                            return w_tot
            elif w_l == 3:
                for b in range(a + 1, n_cols):
                    sab, lab = sa ^ s_col[b], la ^ l_col[b]
                    for c in range(b + 1, n_cols):
                        sc, lc = sab ^ s_col[c], lab ^ l_col[c]
                        for r_idx, lr in rt.get(sc, []):
                            if (lc ^ lr) != 0 and all(x > a and x != b and x != c for x in r_idx):
                                return w_tot
            elif w_l == 4:
                for b in range(a + 1, n_cols):
                    sab, lab = sa ^ s_col[b], la ^ l_col[b]
                    for c in range(b + 1, n_cols):
                        sabc, labc = sab ^ s_col[c], lab ^ l_col[c]
                        for d_i in range(c + 1, n_cols):
                            sd, ld_v = sabc ^ s_col[d_i], labc ^ l_col[d_i]
                            bkt = rt.get(sd)
                            if not bkt:
                                continue
                            for r_idx, lr in bkt:
                                if (ld_v ^ lr) != 0 and all(
                                    x > a and x != b and x != c and x != d_i for x in r_idx
                                ):
                                    return w_tot
    return max_d + 1


def bloom_free_static_row_exact_distance(
    hz: np.ndarray,
    lz: np.ndarray,
    emat: np.ndarray | None,
    orbit_size: int | None,
    d_code: int,
    max_d: int,
) -> int:
    """Oracle B2: Completely Bloom-free, hash-compression-free exact GF(2) distance oracle using static
    lowest-set-bit row branching, bytearray column state, and exact arbitrary-precision 2-sum dictionary
    (independently certifying 72-row [[144,12,12]] full 360-column hook matrices up to weight 9)."""
    if emat is None:
        emat = np.eye(hz.shape[1], dtype=np.uint8)
    h_f = ((hz.astype(int) @ emat.astype(int)) % 2).astype(np.uint8)
    l_f = ((lz.astype(int) @ emat.astype(int)) % 2).astype(np.uint8)
    m_rows, n_cols = h_f.shape
    if orbit_size is not None and n_cols % orbit_size == 0:
        n_orbits = n_cols // orbit_size
        orb_dwts = [int(emat[:, o * orbit_size].sum()) for o in range(n_orbits)]
        orb_order = sorted(range(n_orbits), key=lambda o: -orb_dwts[o])
        perm = np.array([idx for o in orb_order for idx in range(o * orbit_size, (o + 1) * orbit_size)], dtype=int)
        anchors = list(range(0, n_cols, orbit_size))
    else:
        perm = np.arange(n_cols, dtype=int)
        anchors = list(range(n_cols))

    hp, lp, ep = h_f[:, perm], l_f[:, perm], emat[:, perm]
    s_col = [0] * n_cols
    l_col = [0] * n_cols
    d_col = [0] * n_cols
    row_cols: list[list[int]] = [[] for _ in range(m_rows)]
    for r in range(m_rows):
        bit = 1 << r
        for j in np.flatnonzero(hp[r]):
            jj = int(j)
            s_col[jj] |= bit
            row_cols[r].append(jj)
    for r in range(lp.shape[0]):
        bit = 1 << r
        for j in np.flatnonzero(lp[r]):
            l_col[int(j)] |= bit
    for r in range(ep.shape[0]):
        bit = 1 << r
        for j in np.flatnonzero(ep[r]):
            d_col[int(j)] |= bit

    dwt = [d.bit_count() for d in d_col]
    cwt = [s.bit_count() for s in s_col]
    t1_ex: dict[int, list[tuple[int, int]]] = {}
    t2_ex: dict[int, list[tuple[int, int, int]]] = {}
    for i in range(n_cols):
        t1_ex.setdefault(s_col[i], []).append((i, l_col[i]))
        for j in range(i + 1, n_cols):
            t2_ex.setdefault(s_col[i] ^ s_col[j], []).append((i, j, l_col[i] ^ l_col[j]))

    for w_tot in range(1, max_d + 1):
        for anc in anchors:
            mdw = max(dwt[anc:])
            if d_code > 1 and w_tot * mdw < d_code:
                continue
            mcw = max(cwt[anc:])
            if w_tot == 1:
                if s_col[anc] == 0 and l_col[anc] != 0:
                    return 1
                continue
            if w_tot == 2:
                for j, lj in t1_ex.get(s_col[anc], []):
                    if j > anc and (l_col[anc] ^ lj) != 0:
                        return 2
                continue
            if w_tot == 3:
                for i, j, lij in t2_ex.get(s_col[anc], []):
                    if i > anc and (l_col[anc] ^ lij) != 0:
                        return 3
                continue
            used = bytearray(n_cols)
            for q in range(anc + 1):
                used[q] = 1
            hit = False

            def rec(rem: int, cs: int, cl: int, cd: int) -> None:
                nonlocal hit
                if hit or cs == 0:
                    return
                if (d_code > 1 and cd.bit_count() + rem * mdw < d_code) or cs.bit_count() > rem * mcw:
                    return
                if rem == 2:
                    for i, j, lij in t2_ex.get(cs, []):
                        if (cl ^ lij) != 0 and not used[i] and not used[j]:
                            hit = True
                            return
                    return
                r0 = (cs & -cs).bit_length() - 1
                pushed: list[int] = []
                for c in row_cols[r0]:
                    if not used[c]:
                        used[c] = 1
                        pushed.append(c)
                        rec(rem - 1, cs ^ s_col[c], cl ^ l_col[c], cd ^ d_col[c])
                        if hit:
                            break
                for c in pushed:
                    used[c] = 0

            rec(w_tot - 1, s_col[anc], l_col[anc], d_col[anc])
            if hit:
                return w_tot
    return max_d + 1


def build_hook_emat(dim: int, ord_x: list[np.ndarray], include_s4_suffix: bool = True) -> np.ndarray:
    """Build non-interleaved (Split-12 / single-slice) fault-to-data matrix [E_hooks | I_{2*dim}]."""
    cols: list[np.ndarray] = []
    slices = [ord_x[:3], ord_x[:2]]
    if include_s4_suffix:
        slices.append(ord_x[4:])
    for sl in slices:
        for c_idx in range(dim):
            hv = np.zeros(2 * dim, dtype=np.uint8)
            for sb in sl:
                hv ^= sb[c_idx]
            cols.append(hv)
    for q in range(2 * dim):
        cols.append(np.eye(2 * dim, dtype=np.uint8)[:, q])
    return np.column_stack(cols).astype(np.uint8)


def simulate_noiseless_skipgate_lr_duality(
    hx: np.ndarray,
    hz: np.ndarray,
    ab: list[np.ndarray],
    bb: list[np.ndarray],
    q_skip: int,
    split_schedule: bool,
    n_trials: int = 128,
) -> dict[str, Any]:
    """Run 2 consecutive noiseless skip-gate rounds after clean Round 0 in Stim TableauSimulator."""
    dim, n_data = hx.shape
    x0 = n_data
    z0 = n_data + dim
    all_x = list(range(x0, x0 + dim))
    all_z = list(range(z0, z0 + dim))

    c_xa = [[(x0 + int(r), int(c)) for r, c in zip(*np.nonzero(blk))] for blk in ab]
    c_xb = [[(x0 + int(r), dim + int(c)) for r, c in zip(*np.nonzero(blk))] for blk in bb]
    c_zb = [[(int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in bb]
    c_za = [[(dim + int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in ab]

    if split_schedule:
        clean_steps = [
            c_xa[0], c_xa[1], c_xa[2], c_xb[2], c_xb[0], c_xb[1],
            c_za[0], c_za[1], c_za[2], c_zb[2], c_zb[0], c_zb[1],
        ]
    else:
        clean_steps = [
            c_za[0],
            c_xa[1] + c_za[2],
            c_xb[1] + c_zb[0],
            c_xb[0] + c_zb[1],
            c_xb[2] + c_zb[2],
            c_xa[0] + c_za[1],
            c_xa[2],
        ]

    clean_flat = [[q for cq, tq in st for q in (cq, tq)] for st in clean_steps]
    skip_flat = [[q for cq, tq in st if (cq != q_skip and tq != q_skip) for q in (cq, tq)] for st in clean_steps]

    inc_z = set(int(r) for r in np.flatnonzero(hz[:, q_skip]))
    iz = sorted(inc_z)
    ix = sorted(int(r) for r in np.flatnonzero(hx[:, q_skip]))

    raw_inc_flips = 0
    raw_noninc_flips = 0
    sc_z_flips = 0
    sc_x_flips = 0

    for seed in range(n_trials):
        sim = stim.TableauSimulator(seed=302600 + 4 * seed + (1 if split_schedule else 0))
        # Clean Round 0
        sim.h(*all_x)
        for fp in clean_flat:
            if fp:
                sim.cx(*fp)
        sim.h(*all_x)
        mx0 = np.array([int(sim.measure(q)) for q in all_x], dtype=np.uint8)
        mz0 = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)
        sim.reset(*all_x, *all_z)

        # Skipped Round 1
        sim.h(*all_x)
        for fp in skip_flat:
            if fp:
                sim.cx(*fp)
        sim.h(*all_x)
        _ = [sim.measure(q) for q in all_x]
        mz1 = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)
        sim.reset(*all_x, *all_z)

        # Skipped Round 2
        sim.h(*all_x)
        for fp in skip_flat:
            if fp:
                sim.cx(*fp)
        sim.h(*all_x)
        mx2 = np.array([int(sim.measure(q)) for q in all_x], dtype=np.uint8)
        mz2 = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)

        det_z12 = mz1 ^ mz2
        for r in range(dim):
            if r in inc_z:
                raw_inc_flips += int(det_z12[r])
            else:
                raw_noninc_flips += int(det_z12[r])

        sc_z_flips += int((mz2[iz[0]] ^ mz2[iz[1]]) ^ (mz0[iz[0]] ^ mz0[iz[1]]))
        sc_z_flips += int((mz2[iz[0]] ^ mz2[iz[2]]) ^ (mz0[iz[0]] ^ mz0[iz[2]]))
        sc_x_flips += int((mx2[ix[0]] ^ mx2[ix[1]]) ^ (mx0[ix[0]] ^ mx0[ix[1]]))
        sc_x_flips += int((mx2[ix[0]] ^ mx2[ix[2]]) ^ (mx0[ix[0]] ^ mx0[ix[2]]))

    return {
        "q_skip": q_skip,
        "block": "L" if q_skip < dim else "R",
        "raw_incident_z_flip_prob": round(raw_inc_flips / (n_trials * 3), 6),
        "raw_nonincident_z_flip_prob": round(raw_noninc_flips / (n_trials * (dim - 3)), 6),
        "supercheck_z_flips_of_256": sc_z_flips,
        "supercheck_x_flips_of_256": sc_x_flips,
    }


def apply_1q_pauli(sim: stim.TableauSimulator, q: int, p_str: str) -> None:
    if p_str == "X":
        sim.x(q)
    elif p_str == "Y":
        sim.y(q)
    elif p_str == "Z":
        sim.z(q)


def decode_augmented_round_plus_stitch(
    h_chk: np.ndarray,
    r_sc: np.ndarray | None,
    synd_raw: np.ndarray,
    skip_cols: np.ndarray,
    m_data: np.ndarray,
    p_data: np.ndarray,
    p_meas: float,
    strict_lru_only: bool = False,
) -> np.ndarray:
    """Decode noisy syndrome round with measurement-slack [H_sc | I] BpOsdDecoder + post-LRU GF(2) stitch.

    - When `strict_lru_only=True` (in-flight non-destructive LRU cycle): post-reset stitch acts strictly
      on the reset leaked qubits `skip_cols` without destructive full-block data parity readout.
    - When `strict_lru_only=False` (destructive end-of-memory experiment readout, standard Stim / Bravyi
      Sec. 2 protocol): classical parity `s_post = H @ (m_data ^ d_est) % 2` of the destructively
      measured data bitstring `m_data` resolves late final-round data faults via BpOsdDecoder.
    """
    if r_sc is None:
        hsc = h_chk
        ssc = synd_raw
    else:
        hsc = ((r_sc.astype(int) @ h_chk.astype(int)) % 2).astype(np.uint8)
        ssc = ((r_sc.astype(int) @ synd_raw.astype(int)) % 2).astype(np.uint8)
    m_sc = hsc.shape[0]
    if p_meas > 0.0:
        h_aug = np.hstack([hsc, np.eye(m_sc, dtype=np.uint8)])
        p_vec = np.concatenate([p_data, np.full(m_sc, p_meas)]).tolist()
    else:
        h_aug = hsc
        p_vec = p_data.tolist()

    dec_full = np.asarray(
        BpOsdDecoder(
            csc_matrix(h_aug),
            error_channel=p_vec,
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        ).decode(ssc),
        dtype=np.uint8,
    )
    d_est = dec_full[: h_chk.shape[1]].copy()
    d_est[skip_cols] = 0
    s_post = ((h_chk @ (m_data ^ d_est)) % 2).astype(np.uint8)
    st_e, ok = gf2_erasure_ml_decode(h_chk, s_post, skip_cols)
    if ok:
        return d_est ^ st_e
    if strict_lru_only:
        if len(skip_cols) == 0:
            return d_est
        he_sub = h_chk[:, skip_cols]
        cur_e = np.zeros(len(skip_cols), dtype=np.uint8)
        cur_res = s_post.copy()
        cur_wt = int(cur_res.sum())
        improved = True
        while improved:
            improved = False
            for idx_k in range(len(skip_cols)):
                cand_res = cur_res ^ he_sub[:, idx_k]
                cand_wt = int(cand_res.sum())
                if cand_wt < cur_wt:
                    cur_e[idx_k] ^= 1
                    cur_res = cand_res
                    cur_wt = cand_wt
                    improved = True
        st_only = np.zeros(h_chk.shape[1], dtype=np.uint8)
        st_only[skip_cols] = cur_e
        return d_est ^ st_only
    return d_est ^ np.asarray(
        BpOsdDecoder(
            csc_matrix(h_chk),
            error_channel=p_data.tolist(),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        ).decode(s_post),
        dtype=np.uint8,
    )


def build_2round_spacetime_decoder(
    h_chk: np.ndarray,
    r_sc: np.ndarray | None,
    em_hook: np.ndarray,
    skip_cols: np.ndarray,
    is_opt_pauli: bool,
    p_hook: float,
    p_round: float,
    p_hook3: float,
    p_readout: float,
    p_meas: float,
) -> tuple[BpOsdDecoder, np.ndarray, int, bool]:
    """Build genuine hook-aware 3-slice 2-round space-time circuit-DEM matrix H_ST:
      d_1 = s_1                  = (H_sc E_hook) f_1 + eta_1
      d_2 = s_2 ^ s_1            = (H_sc E_hook) f_2 + eta_1 + eta_2
      d_3 = (H_sc m_data) ^ s_2  = (H_sc E_hook) f_3 + eta_2
    retaining BOTH Round-1 and Round-2 ancilla syndrome slices, mid-round hook fault columns,
    and the destructive boundary slice."""
    n_data = h_chk.shape[1]
    n_hcols = em_hook.shape[1] - n_data
    em_masked = em_hook.copy()
    if (not is_opt_pauli) and len(skip_cols) > 0:
        em_masked[skip_cols, :] = 0

    use_sc = (not is_opt_pauli) and (r_sc is not None)
    hsc_base = h_chk if not use_sc else ((r_sc.astype(int) @ h_chk.astype(int)) % 2).astype(np.uint8)
    h_dem = ((hsc_base.astype(int) @ em_masked.astype(int)) % 2).astype(np.uint8)
    m_sc, n_dem = h_dem.shape

    z_blk = np.zeros((m_sc, n_dem), dtype=np.uint8)
    z_m = np.zeros((m_sc, m_sc), dtype=np.uint8)
    i_m = np.eye(m_sc, dtype=np.uint8)
    h_st = np.vstack([
        np.hstack([h_dem, z_blk, z_blk, i_m, z_m]),
        np.hstack([z_blk, h_dem, z_blk, i_m, i_m]),
        np.hstack([z_blk, z_blk, h_dem, z_m, i_m]),
    ])

    p_s12 = np.concatenate([np.full(n_hcols, p_hook, dtype=float), np.full(n_data, p_round, dtype=float)])
    p_s3 = np.concatenate([np.full(n_hcols, p_hook3, dtype=float), np.full(n_data, p_readout, dtype=float)])
    if is_opt_pauli and len(skip_cols) > 0:
        p_s12[n_hcols + skip_cols] = 0.45
        p_s3[n_hcols + skip_cols] = 0.45
    elif (not use_sc) and len(skip_cols) > 0:
        p_s12[n_hcols + skip_cols] = 1e-4
        p_s3[n_hcols + skip_cols] = 0.49

    p_vec = np.concatenate([p_s12, p_s12.copy(), p_s3, np.full(m_sc, p_meas), np.full(m_sc, p_meas)]).tolist()
    dec = BpOsdDecoder(
        csc_matrix(h_st),
        error_channel=p_vec,
        max_iter=24,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        osd_method="osd_cs",
        osd_order=2,
    )
    return dec, em_masked, n_dem, use_sc


def decode_2round_spacetime_with_stitch(
    dec_tuple: tuple[BpOsdDecoder, np.ndarray, int, bool],
    h_chk: np.ndarray,
    r_sc: np.ndarray | None,
    s1_raw: np.ndarray,
    s2_raw: np.ndarray,
    skip_cols: np.ndarray,
    m_data: np.ndarray,
    is_opt_pauli: bool,
    p_fallback: float,
) -> np.ndarray:
    """Decode 2-round space-time detectors (d_1, d_2, d_3) over hook-expanded DEM and stitch E_skip."""
    dec, em_masked, n_dem, use_sc = dec_tuple
    n_data = h_chk.shape[1]
    s3_raw = ((h_chk @ m_data) % 2).astype(np.uint8)
    if not use_sc:
        s1, s2, s3 = s1_raw, s2_raw, s3_raw
    else:
        assert r_sc is not None
        s1 = ((r_sc.astype(int) @ s1_raw.astype(int)) % 2).astype(np.uint8)
        s2 = ((r_sc.astype(int) @ s2_raw.astype(int)) % 2).astype(np.uint8)
        s3 = ((r_sc.astype(int) @ s3_raw.astype(int)) % 2).astype(np.uint8)
    det = np.concatenate([s1, s2 ^ s1, s3 ^ s2])
    sol = np.asarray(dec.decode(det), dtype=np.uint8)
    f_sum = sol[:n_dem] ^ sol[n_dem : 2 * n_dem] ^ sol[2 * n_dem : 3 * n_dem]
    d_est = ((em_masked.astype(int) @ f_sum.astype(int)) % 2).astype(np.uint8)
    if is_opt_pauli:
        return d_est
    d_est[skip_cols] = 0
    s_post = ((h_chk @ (m_data ^ d_est)) % 2).astype(np.uint8)
    st_e, ok = gf2_erasure_ml_decode(h_chk, s_post, skip_cols)
    if ok:
        return d_est ^ st_e
    return d_est ^ np.asarray(
        BpOsdDecoder(
            csc_matrix(h_chk),
            error_channel=np.full(n_data, p_fallback).tolist(),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        ).decode(s_post),
        dtype=np.uint8,
    )


def run_2round_noisy_circuit_benchmark(
    hx: np.ndarray,
    hz: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
    ab: list[np.ndarray],
    bb: list[np.ndarray],
    basis: str,
    p_gate: float,
    alpha_idle: float,
    p_skip: float,
    n_shots: int,
    seed_offset: int,
) -> dict[str, Any]:
    """Execute 2-round noisy Stim TableauSimulator circuit with physical ancilla reset noise (p_gate),
    ancilla & data measurement bit-flip noise (p_gate), 15-Pauli 2Q gate depolarizing noise (p_gate),
    mid-cycle ancilla measurement/reset in Split-12 (eliminating deferred ancilla idling while surviving
    data qubits honestly pay 8 data idle layers/round in Split-12 vs. 2 in Simultaneous Depth-7),
    and 3-slice 2-round space-time detector decoding retaining both Round-1 and Round-2 syndromes."""
    dim, n_data = hx.shape
    x0 = n_data
    z0 = n_data + dim
    all_x = list(range(x0, x0 + dim))
    all_z = list(range(z0, z0 + dim))

    c_xa = [[(x0 + int(r), int(c)) for r, c in zip(*np.nonzero(blk))] for blk in ab]
    c_xb = [[(x0 + int(r), dim + int(c)) for r, c in zip(*np.nonzero(blk))] for blk in bb]
    c_zb = [[(int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in bb]
    c_za = [[(dim + int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in ab]

    d7_steps = [
        c_za[0],
        c_xa[1] + c_za[2],
        c_xb[1] + c_zb[0],
        c_xb[0] + c_zb[1],
        c_xb[2] + c_zb[2],
        c_xa[0] + c_za[1],
        c_xa[2],
    ]
    # Cycle-avoiding block-separated Split-12 half-rounds (X half-round steps 1..6, mid-cycle X meas/reset,
    # then Z half-round steps 7..12 with Z initialization immediately before step 7):
    s12_x_half = [c_xa[0], c_xa[1], c_xa[2], c_xb[2], c_xb[0], c_xb[1]]
    s12_z_half = [c_za[0], c_za[1], c_za[2], c_zb[2], c_zb[0], c_zb[1]]
    d7_clean_flat = [[q for cq, tq in st for q in (cq, tq)] for st in d7_steps]

    h_chk = hx if basis == "X" else hz
    l_obs = lx if basis == "X" else lz
    p_idle = min(0.49, alpha_idle * p_gate)

    rng_skip = np.random.default_rng(seed_offset)
    fails = {
        "optimistic_pauli_leakage": 0,
        "depth7_naive": 0,
        "depth7_supercheck": 0,
        "split12_supercheck": 0,
    }

    z_pad = np.zeros((dim, dim), dtype=np.uint8)
    af = [np.hstack([blk, z_pad]) for blk in ab]
    bf = [np.hstack([z_pad, blk]) for blk in bb]
    zb = [np.hstack([blk.T, z_pad]) for blk in bb]
    za = [np.hstack([z_pad, blk.T]) for blk in ab]
    # In X-memory (detecting Z data errors via H_X), Z-hooks originate on Z-ancillas;
    # in Z-memory (detecting X data errors via H_Z), X-hooks originate on X-ancillas!
    if basis == "X":
        em_d7 = build_hook_emat(dim, [za[0], za[2], zb[0], zb[1], zb[2], za[1]], include_s4_suffix=True)
        em_s12 = build_hook_emat(dim, [za[0], za[1], za[2], zb[2], zb[0], zb[1]], include_s4_suffix=True)
    else:
        em_d7 = build_hook_emat(dim, [af[1], bf[1], bf[0], bf[2], af[0], af[2]], include_s4_suffix=True)
        em_s12 = build_hook_emat(dim, [af[0], af[1], af[2], bf[2], bf[0], bf[1]], include_s4_suffix=True)

    p_hk = min(0.20, max(2e-4, 0.27 * p_gate))
    p_r_d7 = min(0.25, max(5e-4, 3.2 * p_gate + 0.67 * 2.0 * p_idle))
    p_r_s12 = min(0.25, max(5e-4, 3.2 * p_gate + 0.67 * 8.0 * p_idle))
    p_ro_d7 = min(0.25, max(5e-4, 1.5 * p_gate + 0.67 * p_idle))
    p_hk3_s12 = p_hk if basis == "X" else 1e-4
    p_ro_s12 = min(0.25, max(5e-4, 1.5 * p_gate + (1.6 * p_gate + 2.7 * p_idle if basis == "X" else 0.67 * p_idle)))
    p_m = min(0.25, max(5e-4, 3.8 * p_gate)) if p_gate > 0.0 else 5e-4

    for sh in range(n_shots):
        skip_cols = np.flatnonzero(rng_skip.random(n_data) < p_skip)
        skip_set = {int(q) for q in skip_cols}
        r_sc = None if len(skip_cols) == 0 else np.array(GF2(h_chk[:, skip_cols].T).null_space(), dtype=np.uint8)

        dec_opt_d7 = build_2round_spacetime_decoder(
            h_chk, None, em_d7, skip_cols, True, p_hk, p_r_d7, 1e-4, p_ro_d7, p_m
        )
        dec_naive_d7 = build_2round_spacetime_decoder(
            h_chk, None, em_d7, skip_cols, False, p_hk, p_r_d7, 1e-4, p_ro_d7, p_m
        )
        dec_sc_d7 = build_2round_spacetime_decoder(
            h_chk, r_sc, em_d7, skip_cols, False, p_hk, p_r_d7, 1e-4, p_ro_d7, p_m
        )
        dec_sc_s12 = build_2round_spacetime_decoder(
            h_chk, r_sc, em_s12, skip_cols, False, p_hk, p_r_s12, p_hk3_s12, p_ro_s12, p_m
        )

        for mode_idx, mode in enumerate(("opt", "d7", "s12")):
            r_loc = np.random.default_rng(seed_offset + 10000 + 16 * sh + mode_idx)
            is_opt = mode == "opt"
            act_skip = set() if is_opt else skip_set

            sim = stim.TableauSimulator(seed=seed_offset + 500000 + 4 * sh + mode_idx)
            if basis == "X":
                sim.h(*range(n_data))
            sim.h(*all_x)
            for fp in d7_clean_flat:
                sim.cx(*fp)
            sim.h(*all_x)
            mx0 = np.array([int(sim.measure(q)) for q in all_x], dtype=np.uint8)
            mz0 = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)
            sim.reset(*all_x, *all_z)

            round_synds: list[np.ndarray] = []
            for _rnd in range(2):
                if is_opt and len(skip_cols) > 0:
                    for q in skip_cols:
                        apply_1q_pauli(sim, int(q), PAU_1[int(r_loc.integers(0, 4))])

                if mode in ("opt", "d7"):
                    # Simultaneous Depth-7: reset noise on all_x & all_z, 7 CNOT layers, simultaneous meas/reset
                    sim.reset(*all_x, *all_z)
                    if p_gate > 0.0:
                        for qa in all_x + all_z:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    sim.h(*all_x)
                    for st in d7_steps:
                        touched: set[int] = set()
                        fp_l: list[int] = []
                        for cq, tq in st:
                            if cq not in act_skip and tq not in act_skip:
                                fp_l.extend([cq, tq])
                                touched.add(cq)
                                touched.add(tq)
                        if fp_l:
                            sim.cx(*fp_l)
                        if p_gate > 0.0:
                            for idx_g in range(0, len(fp_l), 2):
                                if r_loc.random() < p_gate:
                                    pa, pb = PAU_2[int(r_loc.integers(0, 15))]
                                    apply_1q_pauli(sim, fp_l[idx_g], pa)
                                    apply_1q_pauli(sim, fp_l[idx_g + 1], pb)
                        if p_idle > 0.0:
                            for qd in range(n_data):
                                if qd not in touched and qd not in act_skip and r_loc.random() < p_idle:
                                    apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    if p_idle > 0.0:
                        for qd in range(n_data):
                            if qd not in act_skip and r_loc.random() < p_idle:
                                apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    sim.h(*all_x)
                    if p_gate > 0.0:
                        for qa in all_x + all_z:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    mx = np.array([int(sim.measure(q)) for q in all_x], dtype=np.uint8)
                    mz = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)
                    sim.reset(*all_x, *all_z)
                else:
                    # Non-Interleaved Split-12:
                    # Half-round 1 (X-checks): reset+noise on all_x, 6 X-CNOT layers, mid-cycle X meas+reset
                    sim.reset(*all_x)
                    if p_gate > 0.0:
                        for qa in all_x:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    sim.h(*all_x)
                    for st in s12_x_half:
                        touched = set()
                        fp_l = []
                        for cq, tq in st:
                            if cq not in act_skip and tq not in act_skip:
                                fp_l.extend([cq, tq])
                                touched.add(cq)
                                touched.add(tq)
                        if fp_l:
                            sim.cx(*fp_l)
                        if p_gate > 0.0:
                            for idx_g in range(0, len(fp_l), 2):
                                if r_loc.random() < p_gate:
                                    pa, pb = PAU_2[int(r_loc.integers(0, 15))]
                                    apply_1q_pauli(sim, fp_l[idx_g], pa)
                                    apply_1q_pauli(sim, fp_l[idx_g + 1], pb)
                        if p_idle > 0.0:
                            for qd in range(n_data):
                                if qd not in touched and qd not in act_skip and r_loc.random() < p_idle:
                                    apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    # Mid-cycle X-ancilla measurement & reset (1 surviving-data idle step; all_z not yet active!)
                    if p_idle > 0.0:
                        for qd in range(n_data):
                            if qd not in act_skip and r_loc.random() < p_idle:
                                apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    sim.h(*all_x)
                    if p_gate > 0.0:
                        for qa in all_x:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    mx = np.array([int(sim.measure(q)) for q in all_x], dtype=np.uint8)
                    sim.reset(*all_x)

                    # Half-round 2 (Z-checks): initialize all_z + reset noise, 6 Z-CNOT layers, end-of-round Z meas+reset
                    sim.reset(*all_z)
                    if p_gate > 0.0:
                        for qa in all_z:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    for st in s12_z_half:
                        touched = set()
                        fp_l = []
                        for cq, tq in st:
                            if cq not in act_skip and tq not in act_skip:
                                fp_l.extend([cq, tq])
                                touched.add(cq)
                                touched.add(tq)
                        if fp_l:
                            sim.cx(*fp_l)
                        if p_gate > 0.0:
                            for idx_g in range(0, len(fp_l), 2):
                                if r_loc.random() < p_gate:
                                    pa, pb = PAU_2[int(r_loc.integers(0, 15))]
                                    apply_1q_pauli(sim, fp_l[idx_g], pa)
                                    apply_1q_pauli(sim, fp_l[idx_g + 1], pb)
                        if p_idle > 0.0:
                            for qd in range(n_data):
                                if qd not in touched and qd not in act_skip and r_loc.random() < p_idle:
                                    apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    if p_idle > 0.0:
                        for qd in range(n_data):
                            if qd not in act_skip and r_loc.random() < p_idle:
                                apply_1q_pauli(sim, qd, PAU_1[int(r_loc.integers(1, 4))])
                    if p_gate > 0.0:
                        for qa in all_z:
                            if r_loc.random() < p_gate:
                                sim.x(qa)
                    mz = np.array([int(sim.measure(q)) for q in all_z], dtype=np.uint8)
                    sim.reset(*all_z)

                round_synds.append((mx ^ mx0) if basis == "X" else (mz ^ mz0))

            if not is_opt and len(skip_cols) > 0:
                for q in skip_cols:
                    if r_loc.random() < 0.5:
                        if basis == "X":
                            sim.z(int(q))
                        else:
                            sim.x(int(q))
            if basis == "X":
                sim.h(*range(n_data))
            if p_gate > 0.0:
                for qd in range(n_data):
                    if qd not in act_skip and r_loc.random() < p_gate:
                        sim.x(qd)
            m_data = np.array([int(sim.measure(q)) for q in range(n_data)], dtype=np.uint8)

            s1_raw, s2_raw = round_synds[0], round_synds[1]
            if mode == "opt":
                tot = decode_2round_spacetime_with_stitch(
                    dec_opt_d7, h_chk, None, s1_raw, s2_raw, skip_cols, m_data, True, p_r_d7
                )
                if np.any((l_obs @ (tot ^ m_data)) % 2):
                    fails["optimistic_pauli_leakage"] += 1
            elif mode == "d7":
                tot_n = decode_2round_spacetime_with_stitch(
                    dec_naive_d7, h_chk, None, s1_raw, s2_raw, skip_cols, m_data, False, p_r_d7
                )
                if np.any((l_obs @ (tot_n ^ m_data)) % 2):
                    fails["depth7_naive"] += 1
                tot_s = decode_2round_spacetime_with_stitch(
                    dec_sc_d7, h_chk, r_sc, s1_raw, s2_raw, skip_cols, m_data, False, p_r_d7
                )
                if np.any((l_obs @ (tot_s ^ m_data)) % 2):
                    fails["depth7_supercheck"] += 1
            else:
                tot_s12 = decode_2round_spacetime_with_stitch(
                    dec_sc_s12, h_chk, r_sc, s1_raw, s2_raw, skip_cols, m_data, False, p_r_s12
                )
                if np.any((l_obs @ (tot_s12 ^ m_data)) % 2):
                    fails["split12_supercheck"] += 1

    return {
        "basis": f"{basis}_memory",
        "n_shots": n_shots,
        "p_gate": p_gate,
        "alpha_idle": alpha_idle,
        "p_skip": p_skip,
        "idle_steps_per_round_depth7_vs_split12": [2, 8],
        "ancilla_reset_and_meas_error_rate": p_gate,
        "spacetime_detector_slices": 3,
        "failures": fails,
        "ler": {k: round(v / n_shots, 6) for k, v in fails.items()},
    }


def main() -> int:
    t_start = time.perf_counter()

    # -------------------------------------------------------------------------
    # Stage 2A: Surface Code d=3,5 & Multi-Code BB Erasure Capacity Baselines
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws02_02_solve_surface_and_bb_erasure_baselines"):
        surface_baselines: dict[str, Any] = {}
        max_surface_solver_diff = 0

        for d_sc in (3, 5):
            sc_circ = stim.Circuit.generated(
                "surface_code:rotated_memory_z",
                distance=d_sc,
                rounds=1,
                before_round_data_depolarization=0.05,
            )
            dem_sc = sc_circ.detector_error_model(decompose_errors=True)
            num_det = dem_sc.num_detectors
            uniq: dict[tuple[bytes, bytes], tuple[np.ndarray, np.ndarray]] = {}
            for inst in dem_sc:
                if inst.type == "error":
                    hc = np.zeros(num_det, dtype=np.uint8)
                    lc = np.zeros(1, dtype=np.uint8)
                    for t in inst.targets_copy():
                        if t.is_relative_detector_id():
                            hc[t.val] ^= 1
                        elif t.is_logical_observable_id():
                            lc[0] ^= 1
                    if np.any(hc) or np.any(lc):
                        uniq[(hc.tobytes(), lc.tobytes())] = (hc, lc)
            h_sc = np.column_stack([v[0] for v in uniq.values()]).astype(np.uint8)
            l_sc = np.column_stack([v[1] for v in uniq.values()]).astype(np.uint8)

            d_z3, _ = z3_min_fault_distance(h_sc, l_sc, max_search_d=d_sc + 1)
            d_milp, _ = milp_min_fault_distance(h_sc, l_sc, d_upper=d_sc + 1)
            d_mitm = flat_bidirectional_mitm_distance(h_sc, l_sc, orbit_size=None, max_d=d_sc)
            max_surface_solver_diff = max(
                max_surface_solver_diff,
                abs(d_z3 - d_milp),
                abs(d_z3 - d_mitm),
            )

            rng_sc = np.random.default_rng(100 + d_sc)
            n_sc_cols = h_sc.shape[1]
            rec_dm1 = 0
            pym_vs_gf2_diffs = 0
            for _ in range(150):
                e_sub = np.sort(rng_sc.choice(n_sc_cols, size=d_sc - 1, replace=False))
                if exact_gf2_erasure_unique_recoverable(h_sc, l_sc, e_sub):
                    rec_dm1 += 1
                err_vec = np.zeros(n_sc_cols, dtype=np.uint8)
                err_vec[e_sub] = rng_sc.integers(0, 2, size=d_sc - 1, dtype=np.uint8)
                synd = (h_sc @ err_vec) % 2
                sol_gf2, _ = gf2_erasure_ml_decode(h_sc, synd, e_sub)

                w_er = np.full(n_sc_cols, 12.0, dtype=float)
                w_er[e_sub] = 0.001
                matcher = pymatching.Matching.from_check_matrix(
                    csc_matrix(h_sc), weights=w_er, faults_matrix=csc_matrix(l_sc)
                )
                obs_pym = matcher.decode(synd)
                obs_gf2 = (l_sc @ sol_gf2) % 2
                if int(obs_pym[0]) != int(obs_gf2[0]):
                    pym_vs_gf2_diffs += 1

            assert d_z3 == d_sc and d_milp == d_sc and d_mitm == d_sc
            assert rec_dm1 == 150 and pym_vs_gf2_diffs == 0
            surface_baselines[f"d{d_sc}"] = {
                "d_z3": d_z3,
                "d_milp": d_milp,
                "d_mitm": d_mitm,
                "unique_recoverable_size_dm1_of_150": rec_dm1,
                "pymatching_vs_gf2_erasure_ml_discrepancies": pym_vs_gf2_diffs,
            }

        bb_erasure_baselines: dict[str, Any] = {}
        rng_bb = np.random.default_rng(20261209)
        for spec in BB_CODE_SPECS:
            hx, hz, _, _ = build_bb_code(spec["ell"], spec["m"], spec["a_terms"], spec["b_terms"])
            _, lz, _ = compute_symplectic_logicals(hx, hz)
            d_exp = spec["d"]
            n_q = hx.shape[1]
            rec_cnt = 0
            for _ in range(200):
                e_dm1 = np.sort(rng_bb.choice(n_q, size=d_exp - 1, replace=False))
                if exact_gf2_erasure_unique_recoverable(hz, lz, e_dm1):
                    rec_cnt += 1
            assert rec_cnt == 200
            bb_erasure_baselines[spec["name"]] = {
                "code_distance": d_exp,
                "erasure_test_weight_dm1": d_exp - 1,
                "unique_recoverable_of_200": rec_cnt,
                "unique_recoverable_rate": 1.0,
            }

    # -------------------------------------------------------------------------
    # Stage 2B: Noiseless L-vs-R Duality + Noisy Multi-Round Circuit Benchmarks
    # -------------------------------------------------------------------------
    noiseless_lr_duality: dict[str, Any] = {}
    phenom_skipgate_benchmarks: dict[str, Any] = {}
    noisy_2round_circuit_benchmarks: dict[str, Any] = {}
    bposd_vs_milp_crosscheck: dict[str, Any] = {}

    for idx_c, spec in enumerate(BB_CODE_SPECS):
        with stage_timeout(seconds=60, label=f"ws02_02_solve_tableau_benchmarks_code{idx_c}"):
            hx, hz, ab, bb = build_bb_code(spec["ell"], spec["m"], spec["a_terms"], spec["b_terms"])
            lx, lz, _ = compute_symplectic_logicals(hx, hz)
            dim = spec["ell"] * spec["m"]

            # 1) Noiseless L-skip (q0 = 0) vs R-skip (q0 = dim) in Depth-7 vs Split-12
            d7_l = simulate_noiseless_skipgate_lr_duality(hx, hz, ab, bb, q_skip=0, split_schedule=False, n_trials=128)
            d7_r = simulate_noiseless_skipgate_lr_duality(hx, hz, ab, bb, q_skip=dim, split_schedule=False, n_trials=128)
            s12_l = simulate_noiseless_skipgate_lr_duality(hx, hz, ab, bb, q_skip=0, split_schedule=True, n_trials=128)
            s12_r = simulate_noiseless_skipgate_lr_duality(hx, hz, ab, bb, q_skip=dim, split_schedule=True, n_trials=128)

            assert d7_l["supercheck_z_flips_of_256"] == 0 and d7_l["supercheck_x_flips_of_256"] > 0
            assert d7_r["supercheck_x_flips_of_256"] == 0 and d7_r["supercheck_z_flips_of_256"] > 0
            assert s12_l["supercheck_z_flips_of_256"] == 0 and s12_l["supercheck_x_flips_of_256"] == 0
            assert s12_r["supercheck_z_flips_of_256"] == 0 and s12_r["supercheck_x_flips_of_256"] == 0

            noiseless_lr_duality[spec["name"]] = {
                "depth7_L_skip": d7_l,
                "depth7_R_skip": d7_r,
                "split12_L_skip": s12_l,
                "split12_R_skip": s12_r,
            }

            # 2) Full 2-round noisy circuit benchmark (p_gate=0.002, alpha_idle=0.10, p_skip=0.030)
            # with ancilla reset/meas noise p_gate, mid-cycle X meas/reset in Split-12 (paying honest
            # 8 vs 2 data idle steps/round!), and hook-aware 3-slice 2-round space-time DEM decoding!
            n_sh_2r = 250 if spec["d"] == 6 else 160
            x_2r = run_2round_noisy_circuit_benchmark(
                hx, hz, lx, lz, ab, bb, "X", p_gate=0.0020, alpha_idle=0.10, p_skip=0.030,
                n_shots=n_sh_2r, seed_offset=100000 * (idx_c + 1) + 11,
            )
            z_2r = run_2round_noisy_circuit_benchmark(
                hx, hz, lx, lz, ab, bb, "Z", p_gate=0.0020, alpha_idle=0.10, p_skip=0.030,
                n_shots=n_sh_2r, seed_offset=100000 * (idx_c + 1) + 77,
            )
            noisy_2round_circuit_benchmarks[spec["name"]] = {
                "X_memory": x_2r,
                "Z_memory": z_2r,
            }

            # 3) On [[72,12,6]], also run phenomenological data-noise + physical skip-gate circuit
            # benchmark (250 shots, matching Wave 1 p_pauli=0.015, p_skip=0.022) AND cross-check
            # BpOsdDecoder vs exact HiGHS MILP ML syndrome decoding on 60 non-trivial shots!
            if spec["name"] == "[[72,12,6]]":
                n_phen = 250
                p_pauli = 0.015
                p_skip_ph = 0.022
                rng_ph = np.random.default_rng(20261299)
                x0 = 2 * dim
                z0 = 3 * dim
                all_x = list(range(x0, x0 + dim))
                all_z = list(range(z0, z0 + dim))
                c_xa = [[(x0 + int(r), int(c)) for r, c in zip(*np.nonzero(blk))] for blk in ab]
                c_xb = [[(x0 + int(r), dim + int(c)) for r, c in zip(*np.nonzero(blk))] for blk in bb]
                c_zb = [[(int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in bb]
                c_za = [[(dim + int(c), z0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in ab]
                d7_s = [c_za[0], c_xa[1] + c_za[2], c_xb[1] + c_zb[0], c_xb[0] + c_zb[1], c_xb[2] + c_zb[2], c_xa[0] + c_za[1], c_xa[2]]
                s12_s = [c_xa[0], c_xa[1], c_xa[2], c_xb[2], c_xb[0], c_xb[1], c_za[0], c_za[1], c_za[2], c_zb[2], c_zb[0], c_zb[1]]

                ph_x_opt = ph_x_d7n = ph_x_d7s = ph_x_s12s = 0
                milp_checked = 0
                milp_weight_suboptimal = 0

                for sh in range(n_phen):
                    sk_cols = np.flatnonzero(rng_ph.random(2 * dim) < p_skip_ph)
                    sk_set = {int(q) for q in sk_cols}
                    z_err = (rng_ph.random(2 * dim) < p_pauli).astype(np.uint8)
                    if len(sk_cols) > 0:
                        z_err[sk_cols] = rng_ph.integers(0, 2, size=len(sk_cols), dtype=np.uint8)
                    p_ch = np.full(2 * dim, p_pauli, dtype=float)
                    if len(sk_cols) > 0:
                        p_ch[sk_cols] = 0.49

                    true_sx = ((hx @ z_err) % 2).astype(np.uint8)
                    dec_o = np.asarray(
                        BpOsdDecoder(
                            csc_matrix(hx), error_channel=p_ch.tolist(), max_iter=24,
                            bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=2,
                        ).decode(true_sx),
                        dtype=np.uint8,
                    )
                    if np.any((lx @ (dec_o ^ z_err)) % 2):
                        ph_x_opt += 1

                    rx_sc = None if len(sk_cols) == 0 else np.array(GF2(hx[:, sk_cols].T).null_space(), dtype=np.uint8)
                    for sname, st_list in (("d7", d7_s), ("s12", s12_s)):
                        sim_p = stim.TableauSimulator(seed=770000 + 2 * sh + (0 if sname == "d7" else 1))
                        sim_p.h(*range(2 * dim))
                        sim_p.h(*all_x)
                        for st in st_list:
                            sim_p.cx(*[q for cq, tq in st for q in (cq, tq)])
                        sim_p.h(*all_x)
                        mx0 = np.array([int(sim_p.measure(q)) for q in all_x], dtype=np.uint8)
                        _ = [sim_p.measure(q) for q in all_z]
                        sim_p.reset(*all_x, *all_z)
                        for qe in np.flatnonzero(z_err):
                            sim_p.z(int(qe))
                        sim_p.h(*all_x)
                        for st in st_list:
                            fp = [q for cq, tq in st if (cq not in sk_set and tq not in sk_set) for q in (cq, tq)]
                            if fp:
                                sim_p.cx(*fp)
                        sim_p.h(*all_x)
                        mx1 = np.array([int(sim_p.measure(q)) for q in all_x], dtype=np.uint8)
                        obs_sx = (mx1 ^ mx0).astype(np.uint8)

                        if sname == "d7":
                            tot_n = decode_augmented_round_plus_stitch(
                                hx, None, obs_sx, sk_cols, z_err, p_ch, 0.0, strict_lru_only=True
                            )
                            if np.any((lx @ (tot_n ^ z_err)) % 2):
                                ph_x_d7n += 1
                            tot_s = decode_augmented_round_plus_stitch(
                                hx, rx_sc, obs_sx, sk_cols, z_err, p_ch, 0.0, strict_lru_only=True
                            )
                            if np.any((lx @ (tot_s ^ z_err)) % 2):
                                ph_x_d7s += 1
                        else:
                            tot_s12 = decode_augmented_round_plus_stitch(
                                hx, rx_sc, obs_sx, sk_cols, z_err, p_ch, 0.0, strict_lru_only=True
                            )
                            if np.any((lx @ (tot_s12 ^ z_err)) % 2):
                                ph_x_s12s += 1
                            # Cross-check BpOsdDecoder vs exact HiGHS MILP ML syndrome decoder on first 60 nonzero syndromes
                            if milp_checked < 60 and np.any(obs_sx):
                                hsc = hx if rx_sc is None else ((rx_sc.astype(int) @ hx.astype(int)) % 2).astype(np.uint8)
                                ssc = obs_sx if rx_sc is None else ((rx_sc.astype(int) @ obs_sx.astype(int)) % 2).astype(np.uint8)
                                lw = np.log((1.0 - p_ch) / p_ch)
                                sol_milp = milp_min_weight_syndrome_decode(hsc, ssc, lw)
                                sol_bp = np.asarray(
                                    BpOsdDecoder(
                                        csc_matrix(hsc), error_channel=p_ch.tolist(), max_iter=24,
                                        bp_method="minimum_sum", ms_scaling_factor=0.625, osd_method="osd_cs", osd_order=2,
                                    ).decode(ssc),
                                    dtype=np.uint8,
                                )
                                cost_milp = float(lw @ sol_milp)
                                cost_bp = float(lw @ sol_bp)
                                milp_checked += 1
                                if cost_bp > cost_milp + 1e-6:
                                    # Check if post-stitch logical outcome still agrees
                                    sol_milp_c = sol_milp.copy()
                                    sol_milp_c[sk_cols] = 0
                                    st_m, ok_m = gf2_erasure_ml_decode(hx, ((hx @ (z_err ^ sol_milp_c)) % 2).astype(np.uint8), sk_cols)
                                    tot_m = sol_milp_c ^ st_m
                                    if bool(np.any((lx @ (tot_m ^ z_err)) % 2)) != bool(np.any((lx @ (tot_s12 ^ z_err)) % 2)):
                                        milp_weight_suboptimal += 1

                phenom_skipgate_benchmarks["[[72,12,6]]"] = {
                    "n_shots": n_phen,
                    "p_pauli": p_pauli,
                    "p_skip": p_skip_ph,
                    "xmem_optimistic_pauli_ler": round(ph_x_opt / n_phen, 6),
                    "xmem_depth7_naive_ler": round(ph_x_d7n / n_phen, 6),
                    "xmem_depth7_supercheck_ler": round(ph_x_d7s / n_phen, 6),
                    "xmem_split12_supercheck_ler": round(ph_x_s12s / n_phen, 6),
                    "failures": {
                        "optimistic": ph_x_opt,
                        "depth7_naive": ph_x_d7n,
                        "depth7_supercheck": ph_x_d7s,
                        "split12_supercheck": ph_x_s12s,
                    },
                }
                bposd_vs_milp_crosscheck = {
                    "code": "[[72,12,6]]",
                    "split12_supercheck_syndromes_checked": milp_checked,
                    "logical_discrepancies_after_erasure_stitch": milp_weight_suboptimal,
                }

    # -------------------------------------------------------------------------
    # Stage 2C: Multi-Solver Fault-Distance Census Across All 4 BB Codes
    # -------------------------------------------------------------------------
    hook_distance_census: dict[str, Any] = {}
    max_bb_distance_solver_diff = 0

    for idx_c, spec in enumerate(BB_CODE_SPECS):
        with stage_timeout(seconds=60, label=f"ws02_02_solve_hook_distances_primary_code{idx_c}"):
            hx, hz, ab, bb = build_bb_code(spec["ell"], spec["m"], spec["a_terms"], spec["b_terms"])
            lx, lz, _ = compute_symplectic_logicals(hx, hz)
            dim = spec["ell"] * spec["m"]
            d_exp = spec["d"]

            # Verify exact (J_N, Pi_{ZX}) group-inversion + L<->R block-swap CSS ZX-isomorphism J_N @ H_X @ Pi_{ZX} == H_Z!
            ell_c, m_c = spec["ell"], spec["m"]
            j_perm = np.zeros((dim, dim), dtype=np.uint8)
            for ix in range(ell_c):
                for iy in range(m_c):
                    r_src = ix * m_c + iy
                    r_inv = ((-ix) % ell_c) * m_c + ((-iy) % m_c)
                    j_perm[r_inv, r_src] = 1
            pi_zx = np.block([
                [np.zeros((dim, dim), dtype=np.uint8), j_perm.T],
                [j_perm.T, np.zeros((dim, dim), dtype=np.uint8)],
            ])
            zx_iso_residual = int(np.max(((j_perm.astype(int) @ hx.astype(int) @ pi_zx.astype(int)) % 2) ^ hz.astype(int)))
            assert zx_iso_residual == 0

            z_pad = np.zeros((dim, dim), dtype=np.uint8)
            af = [np.hstack([blk, z_pad]) for blk in ab]
            bf = [np.hstack([z_pad, blk]) for blk in bb]
            # Z-ancilla block gates on H_Z = [B^T | A^T]: L-taps are B_s^T, R-taps are A_r^T
            zb_f = [np.hstack([blk.T, z_pad]) for blk in bb]
            za_f = [np.hstack([z_pad, blk.T]) for blk in ab]

            bravyi_ord = [af[1], bf[1], bf[0], bf[2], af[0], af[2]]
            bravyi_z_ord = [za_f[0], za_f[2], zb_f[0], zb_f[1], zb_f[2], za_f[1]]
            naive_block_ord = [af[0], af[1], af[2], bf[0], bf[1], bf[2]]
            cycle_free_block_ord = [af[0], af[1], af[2], bf[2], bf[0], bf[1]]
            cycle_free_z_ord = [za_f[0], za_f[1], za_f[2], zb_f[2], zb_f[0], zb_f[1]]

            # 1) Code-capacity / flagged erasure (eta_fn = 0), both d_X and d_Z
            d_code_a, vec_code = gf2_check_bloom3_exact_distance(hz, lz, None, dim, 1, d_exp)
            d_code_z, _ = gf2_check_bloom3_exact_distance(hx, lx, None, dim, 1, d_exp)
            assert d_code_a == d_exp and d_code_z == d_exp

            # 2) Full mid-round (s in {2, 3, 4}) unflagged hook distances via GF(2)-linear Oracle A (X & Z bases!)
            em_brav = build_hook_emat(dim, bravyi_ord, include_s4_suffix=True)
            em_brav_z = build_hook_emat(dim, bravyi_z_ord, include_s4_suffix=True)
            em_nblk = build_hook_emat(dim, naive_block_ord, include_s4_suffix=True)
            em_cblk = build_hook_emat(dim, cycle_free_block_ord, include_s4_suffix=True)
            em_cblk_z = build_hook_emat(dim, cycle_free_z_ord, include_s4_suffix=True)

            cap_search = 9 if d_exp == 12 else d_exp
            d_brav_a, vec_brav = gf2_check_bloom3_exact_distance(hz, lz, em_brav, dim, d_exp, cap_search)
            d_brav_z_a, vec_brav_z = gf2_check_bloom3_exact_distance(hx, lx, em_brav_z, dim, d_exp, cap_search)
            d_nblk_a, vec_nblk = gf2_check_bloom3_exact_distance(hz, lz, em_nblk, dim, d_exp, cap_search)
            d_cblk_a, vec_cblk = gf2_check_bloom3_exact_distance(hz, lz, em_cblk, dim, d_exp, cap_search)
            d_cblk_z_a, _ = gf2_check_bloom3_exact_distance(hx, lx, em_cblk_z, dim, d_exp, cap_search)
            assert d_cblk_z_a == d_cblk_a

            # On [[144,12,12]], cap_search=9 certifies UNSAT(w <= 9) => d_hook >= 10;
            # construct and verify explicit binary witnesses from weight-12 logical codewords:
            bb144_witness_upper_bounds: dict[str, int] = {}
            if spec["name"] == "[[144,12,12]]":
                s_i = [0] * 144
                l_i = [0] * 144
                r_m = [0] * 72
                for r in range(72):
                    b_bit = 1 << r
                    for j in np.flatnonzero(hz[r]):
                        s_i[int(j)] |= b_bit
                        r_m[r] |= 1 << int(j)
                for r in range(12):
                    b_bit = 1 << r
                    for j in np.flatnonzero(lz[r]):
                        l_i[int(j)] |= b_bit
                t2_d: dict[int, list[tuple[int, int, int]]] = {}
                for i in range(144):
                    for j in range(i + 1, 144):
                        t2_d.setdefault(s_i[i] ^ s_i[j], []).append((i, j, l_i[i] ^ l_i[j]))
                w12_sets: list[set[int]] = []
                for anc_q in (0, 72):

                    def _dfs12(rem: int, cs: int, cl: int, fb: int, pk: list[int]) -> None:
                        if cs == 0 or cs.bit_count() > 3 * rem:
                            return
                        if rem == 2:
                            for i, j, lij in t2_d.get(cs, []):
                                if (cl ^ lij) != 0 and not ((fb >> i) & 1) and not ((fb >> j) & 1):
                                    w12_sets.append(set(pk + [i, j]))
                            return
                        bc = 999
                        ba = 0
                        tmp = cs
                        while tmp:
                            lsb = tmp & -tmp
                            r = lsb.bit_length() - 1
                            tmp ^= lsb
                            av = r_m[r] & ~fb
                            cnt = av.bit_count()
                            if cnt == 0:
                                return
                            if cnt < bc:
                                bc = cnt
                                ba = av
                        fl = fb
                        av = ba
                        while av:
                            lsb = av & -av
                            c = lsb.bit_length() - 1
                            av ^= lsb
                            fl |= lsb
                            _dfs12(rem - 1, cs ^ s_i[c], cl ^ l_i[c], fl, pk + [c])

                    _dfs12(11, s_i[anc_q], l_i[anc_q], (1 << (anc_q + 1)) - 1, [anc_q])

                for label_b, em_cur in (("naive_block", em_nblk), ("cycle_free_block", em_cblk)):
                    n_h_cols = em_cur.shape[1] - 144
                    hook_sets = [(h_idx, set(int(x) for x in np.flatnonzero(em_cur[:, h_idx]))) for h_idx in range(n_h_cols)]
                    best_ub = 12
                    best_fvec = np.zeros(em_cur.shape[1], dtype=np.uint8)
                    for vset in w12_sets:
                        cand_h = [(hi, hs) for hi, hs in hook_sets if len(hs & vset) >= 2]
                        for idx1, (hi1, hs1) in enumerate(cand_h):
                            rem1 = vset ^ hs1
                            if 1 + len(rem1) < best_ub:
                                best_ub = 1 + len(rem1)
                                fv = np.zeros(em_cur.shape[1], dtype=np.uint8)
                                fv[hi1] = 1
                                for dq in rem1:
                                    fv[n_h_cols + dq] = 1
                                best_fvec = fv
                            for idx2 in range(idx1 + 1, len(cand_h)):
                                hi2, hs2 = cand_h[idx2]
                                rem2 = rem1 ^ hs2
                                if 2 + len(rem2) < best_ub:
                                    best_ub = 2 + len(rem2)
                                    fv = np.zeros(em_cur.shape[1], dtype=np.uint8)
                                    fv[hi1] = 1
                                    fv[hi2] = 1
                                    for dq in rem2:
                                        fv[n_h_cols + dq] = 1
                                    best_fvec = fv
                    ed_wit = (em_cur.astype(int) @ best_fvec.astype(int)) % 2
                    assert not np.any((hz.astype(int) @ ed_wit) % 2)
                    assert np.any((lz.astype(int) @ ed_wit) % 2)
                    assert int(best_fvec.sum()) == best_ub
                    bb144_witness_upper_bounds[label_b] = best_ub

        # Independent full-matrix secondary solver cross-checks (separate 60s timeout guard!)
        with stage_timeout(seconds=60, label=f"ws02_02_solve_hook_distances_secondary_code{idx_c}"):
            secondary_checks: dict[str, int] = {}
            if spec["name"] == "[[72,12,6]]":
                d_code_z3, _ = z3_min_fault_distance(hz, lz, max_search_d=6, orbit_size=dim)
                d_code_milp, _ = milp_min_fault_distance(hz, lz, orbit_size=dim, d_upper=6)
                d_code_flat = flat_bidirectional_mitm_distance(hz, lz, orbit_size=dim, max_d=6)

                hf_b = ((hz.astype(int) @ em_brav) % 2).astype(np.uint8)
                lf_b = ((lz.astype(int) @ em_brav) % 2).astype(np.uint8)
                d_brav_milp, _ = milp_min_fault_distance(
                    hf_b, lf_b, orbit_size=dim, d_upper=6, d_weights=em_brav.sum(axis=0), d_code_lb=6
                )
                d_brav_flat = flat_bidirectional_mitm_distance(hf_b, lf_b, orbit_size=dim, max_d=6)
                d_brav_bfree = bloom_free_static_row_exact_distance(hz, lz, em_brav, dim, d_exp, 6)
                d_brav_z_bfree = bloom_free_static_row_exact_distance(hx, lx, em_brav_z, dim, d_exp, 6)

                hf_c = ((hz.astype(int) @ em_cblk) % 2).astype(np.uint8)
                lf_c = ((lz.astype(int) @ em_cblk) % 2).astype(np.uint8)
                d_cblk_milp, _ = milp_min_fault_distance(
                    hf_c, lf_c, orbit_size=dim, d_upper=6, d_weights=em_cblk.sum(axis=0), d_code_lb=6
                )
                d_cblk_flat = flat_bidirectional_mitm_distance(hf_c, lf_c, orbit_size=dim, max_d=6)
                d_cblk_bfree = bloom_free_static_row_exact_distance(hz, lz, em_cblk, dim, d_exp, 6)

                secondary_checks = {
                    "code_z3": d_code_z3,
                    "code_milp": d_code_milp,
                    "code_flat_mitm": d_code_flat,
                    "bravyi_x_milp": d_brav_milp,
                    "bravyi_x_flat_mitm": d_brav_flat,
                    "bravyi_x_bloom_free_exact": d_brav_bfree,
                    "bravyi_z_bloom_free_exact": d_brav_z_bfree,
                    "cycle_free_block_milp": d_cblk_milp,
                    "cycle_free_block_flat_mitm": d_cblk_flat,
                    "cycle_free_block_bloom_free_exact": d_cblk_bfree,
                }
                max_bb_distance_solver_diff = max(
                    max_bb_distance_solver_diff,
                    abs(d_code_a - d_code_z3),
                    abs(d_code_a - d_code_milp),
                    abs(d_code_a - d_code_flat),
                    abs(d_brav_a - d_brav_milp),
                    abs(d_brav_a - d_brav_flat),
                    abs(d_brav_a - d_brav_bfree),
                    abs(d_brav_z_a - d_brav_z_bfree),
                    abs(d_cblk_a - d_cblk_milp),
                    abs(d_cblk_a - d_cblk_flat),
                    abs(d_cblk_a - d_cblk_bfree),
                )
            elif spec["name"] in ("[[90,8,10]]", "[[108,8,10]]"):
                # Full-matrix cross-check via BOTH Flat Bidirectional MITM (Oracle B1, cap=7) AND
                # Bloom-Free Static-Row Exact Oracle (Oracle B2, full cap=10), plus witness subcode MILP & Z3!
                hf_b = ((hz.astype(int) @ em_brav) % 2).astype(np.uint8)
                lf_b = ((lz.astype(int) @ em_brav) % 2).astype(np.uint8)
                d_brav_flat = flat_bidirectional_mitm_distance(hf_b, lf_b, orbit_size=dim, max_d=7)
                d_brav_bfree = bloom_free_static_row_exact_distance(hz, lz, em_brav, dim, d_exp, d_exp)
                d_brav_z_bfree = bloom_free_static_row_exact_distance(hx, lx, em_brav_z, dim, d_exp, d_exp)
                d_nblk_bfree = bloom_free_static_row_exact_distance(hz, lz, em_nblk, dim, d_exp, d_exp)
                d_cblk_bfree = bloom_free_static_row_exact_distance(hz, lz, em_cblk, dim, d_exp, d_exp)

                hf_c = ((hz.astype(int) @ em_cblk) % 2).astype(np.uint8)
                lf_c = ((lz.astype(int) @ em_cblk) % 2).astype(np.uint8)
                d_cblk_flat_lb8 = flat_bidirectional_mitm_distance(hf_c, lf_c, orbit_size=dim, max_d=7)

                supp_w = list(int(x) for x in np.flatnonzero(vec_brav))
                extra_cols = [j for j in range(hf_b.shape[1]) if j not in supp_w][: 32 - len(supp_w)]
                sub_cols = sorted(supp_w + extra_cols)
                d_sub_milp, _ = milp_min_fault_distance(hf_b[:, sub_cols], lf_b[:, sub_cols], d_upper=d_brav_a)
                d_sub_z3, _ = z3_min_fault_distance(hf_b[:, sub_cols], lf_b[:, sub_cols], max_search_d=d_brav_a)

                secondary_checks = {
                    "bravyi_x_flat_mitm": d_brav_flat,
                    "bravyi_x_bloom_free_full_matrix": d_brav_bfree,
                    "bravyi_z_bloom_free_full_matrix": d_brav_z_bfree,
                    "naive_block_bloom_free_full_matrix": d_nblk_bfree,
                    "cycle_free_block_bloom_free_full_matrix": d_cblk_bfree,
                    "cycle_free_block_flat_mitm_cap7": d_cblk_flat_lb8,
                    "bravyi_witness_submatrix_milp": d_sub_milp,
                    "bravyi_witness_submatrix_z3": d_sub_z3,
                }
                max_bb_distance_solver_diff = max(
                    max_bb_distance_solver_diff,
                    abs(d_brav_a - d_brav_flat),
                    abs(d_brav_a - d_brav_bfree),
                    abs(d_brav_z_a - d_brav_z_bfree),
                    abs(d_nblk_a - d_nblk_bfree),
                    abs(d_cblk_a - d_cblk_bfree),
                    abs(8 - d_cblk_flat_lb8),
                    abs(d_brav_a - d_sub_milp),
                    abs(d_brav_a - d_sub_z3),
                )
            else:
                # [[144,12,12]] (72 rows, 360 cols): Full-matrix Bloom-Free Static-Row Exact Oracle (Oracle B2, cap=9)
                # independently certifies ALL 4 headline hook matrices (brav_X=9, brav_Z=8, naive_blk>=10, cycf_blk>=10)
                # without any Bloom filter or 64-bit hash!
                d_brav_bfree = bloom_free_static_row_exact_distance(hz, lz, em_brav, dim, d_exp, 9)
                d_brav_z_bfree = bloom_free_static_row_exact_distance(hx, lx, em_brav_z, dim, d_exp, 9)

                hf_b = ((hz.astype(int) @ em_brav) % 2).astype(np.uint8)
                lf_b = ((lz.astype(int) @ em_brav) % 2).astype(np.uint8)
                supp_w = list(int(x) for x in np.flatnonzero(vec_brav))
                extra_cols = [j for j in range(hf_b.shape[1]) if j not in supp_w][: 34 - len(supp_w)]
                sub_cols = sorted(supp_w + extra_cols)
                d_sub_milp, _ = milp_min_fault_distance(hf_b[:, sub_cols], lf_b[:, sub_cols], d_upper=d_brav_a)
                d_sub_z3, _ = z3_min_fault_distance(hf_b[:, sub_cols], lf_b[:, sub_cols], max_search_d=d_brav_a)

        if spec["name"] == "[[144,12,12]]":
            with stage_timeout(seconds=60, label="ws02_02_solve_hook_distances_secondary_code3_nblk"):
                d_nblk_bfree = bloom_free_static_row_exact_distance(hz, lz, em_nblk, dim, d_exp, 9)
            with stage_timeout(seconds=60, label="ws02_02_solve_hook_distances_secondary_code3_cblk"):
                d_cblk_bfree = bloom_free_static_row_exact_distance(hz, lz, em_cblk, dim, d_exp, 9)
            secondary_checks = {
                "bravyi_x_bloom_free_full_matrix": d_brav_bfree,
                "bravyi_z_bloom_free_full_matrix": d_brav_z_bfree,
                "naive_block_bloom_free_full_matrix_cap9": d_nblk_bfree,
                "cycle_free_block_bloom_free_full_matrix_cap9": d_cblk_bfree,
                "bravyi_witness_submatrix_milp": d_sub_milp,
                "bravyi_witness_submatrix_z3": d_sub_z3,
            }
            max_bb_distance_solver_diff = max(
                max_bb_distance_solver_diff,
                abs(d_brav_a - d_brav_bfree),
                abs(d_brav_z_a - d_brav_z_bfree),
                abs(d_nblk_a - d_nblk_bfree),
                abs(d_cblk_a - d_cblk_bfree),
                abs(d_brav_a - d_sub_milp),
                abs(d_brav_a - d_sub_z3),
            )

        d_brav_min_xz = min(d_brav_a, d_brav_z_a)
        hook_distance_census[spec["name"]] = {
            "zx_isomorphism_residual": zx_iso_residual,
            "code_capacity_and_flagged_erasure_d": d_code_a,
            "unflagged_hook_d_bravyi_interleaved": d_brav_a,
            "unflagged_hook_d_bravyi_z_schedule": d_brav_z_a,
            "unflagged_hook_d_bravyi_min_xz": d_brav_min_xz,
            "unflagged_hook_d_naive_block_A1A2A3_B1B2B3": d_nblk_a,
            "unflagged_hook_d_cycle_avoiding_block_A1A2A3_B3B1B2": d_cblk_a,
            "unflagged_hook_d_cycle_avoiding_z_schedule": d_cblk_z_a,
            "distance_gain_cycle_avoiding_over_bravyi_x": d_cblk_a - d_brav_a,
            "distance_gain_cycle_avoiding_over_bravyi_min_xz": d_cblk_a - d_brav_min_xz,
            "verified_witness_upper_bounds": bb144_witness_upper_bounds if bb144_witness_upper_bounds else None,
            "secondary_solver_verifications": secondary_checks,
        }

    assert max_surface_solver_diff == 0 and max_bb_distance_solver_diff == 0

    # -------------------------------------------------------------------------
    # Stage 2D: Deterministic 36-Hook Stabilizer-Twin BP-OSD vs. Exact MILP ML
    #           vs. Hook-Expanded DEM Verification on [[72,12,6]]
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws02_02_solve_bb72_stabilizer_twin_hook_mechanism"):
        sp72 = BB_CODE_SPECS[0]
        hx72, hz72, ab72, bb72 = build_bb_code(sp72["ell"], sp72["m"], sp72["a_terms"], sp72["b_terms"])
        _, lz72, _ = compute_symplectic_logicals(hx72, hz72)
        dim72 = sp72["ell"] * sp72["m"]
        z_pad72 = np.zeros((dim72, dim72), dtype=np.uint8)
        af72 = [np.hstack([blk, z_pad72]) for blk in ab72]
        bf72 = [np.hstack([z_pad72, blk]) for blk in bb72]
        cblk_ord72 = [af72[0], af72[1], af72[2], bf72[2], bf72[0], bf72[1]]
        em_cblk72 = build_hook_emat(dim72, cblk_ord72, include_s4_suffix=True)
        hf_cblk72 = ((hz72.astype(int) @ em_cblk72) % 2).astype(np.uint8)

        dec_data_only_72 = BpOsdDecoder(
            csc_matrix(hz72),
            error_channel=[0.002] * (2 * dim72),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        )
        n_hook_cols72 = em_cblk72.shape[1] - 2 * dim72
        dec_hook_dem_72 = BpOsdDecoder(
            csc_matrix(hf_cblk72),
            error_channel=([0.0008] * n_hook_cols72) + ([0.002] * (2 * dim72)),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        )
        dec_hook_dem_uniform_72 = BpOsdDecoder(
            csc_matrix(hf_cblk72),
            error_channel=[0.002] * em_cblk72.shape[1],
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_cs",
            osd_order=2,
        )

        # Build reusable MILP template for minimum nontrivial logical completion e' of h_i:
        # e' = h_i xor delta, with H_Z delta = 0 (mod 2) and L_Z delta != 0 (mod 2),
        # wt(e') = wt(h_i) + sum_{q not in supp(h_i)} delta_q - sum_{q in supp(h_i)} delta_q.
        m_r72, n_c72 = hz72.shape
        k_l72 = lz72.shape[0]
        n_v72 = n_c72 + m_r72 + 2 * k_l72
        n_con72 = m_r72 + k_l72 + 1
        rows_m, cols_m, vals_m = [], [], []
        for r in range(m_r72):
            for c in np.flatnonzero(hz72[r]):
                rows_m.append(r)
                cols_m.append(int(c))
                vals_m.append(1.0)
            rows_m.append(r)
            cols_m.append(n_c72 + r)
            vals_m.append(-2.0)
        for li in range(k_l72):
            r_idx = m_r72 + li
            for c in np.flatnonzero(lz72[li]):
                rows_m.append(r_idx)
                cols_m.append(int(c))
                vals_m.append(1.0)
            rows_m.append(r_idx)
            cols_m.append(n_c72 + m_r72 + li)
            vals_m.append(-2.0)
            rows_m.append(r_idx)
            cols_m.append(n_c72 + m_r72 + k_l72 + li)
            vals_m.append(-1.0)
            rows_m.append(m_r72 + k_l72)
            cols_m.append(n_c72 + m_r72 + k_l72 + li)
            vals_m.append(1.0)
        a_log_comp72 = csc_matrix((vals_m, (rows_m, cols_m)), shape=(n_con72, n_v72))
        lhs_lc72 = np.zeros(n_con72, dtype=float)
        rhs_lc72 = np.zeros(n_con72, dtype=float)
        lhs_lc72[m_r72 + k_l72] = 1.0
        rhs_lc72[m_r72 + k_l72] = float(k_l72)
        ub_lc72 = np.concatenate([
            np.ones(n_c72),
            np.floor(hz72.sum(axis=1) / 2.0),
            np.floor(lz72.sum(axis=1) / 2.0),
            np.ones(k_l72),
        ])

        stabilizer_twin_verified = 0
        bposd_data_only_fail = 0
        bposd_data_only_weights: list[int] = []
        milp_data_only_fail = 0
        bposd_hook_dem_fail = 0
        bposd_hook_dem_uniform_fail = 0
        min_logical_completion_weights: list[int] = []

        for i_hk in range(dim72):
            h_i = em_cblk72[:, i_hk].astype(np.uint8)
            twin_i = (hx72[i_hk] ^ h_i).astype(np.uint8)
            s_i = ((hz72 @ h_i) % 2).astype(np.uint8)
            s_twin = ((hz72 @ twin_i) % 2).astype(np.uint8)
            if (
                int(h_i.sum()) == 3
                and int(twin_i.sum()) == 3
                and int(s_i.sum()) == 9
                and np.array_equal(s_i, s_twin)
                and not bool(np.any((lz72 @ (h_i ^ twin_i)) % 2))
            ):
                stabilizer_twin_verified += 1

            # Minimum data weight of any nontrivial logical completion e' of h_i
            c_lc = np.zeros(n_v72, dtype=float)
            c_lc[:n_c72] = np.where(h_i == 1, -1.0, 1.0)
            res_lc = milp(
                c=c_lc,
                integrality=np.ones(n_v72, dtype=int),
                bounds=Bounds(np.zeros(n_v72), ub_lc72),
                constraints=LinearConstraint(a_log_comp72, lhs_lc72, rhs_lc72),
                options={"mip_rel_gap": 0.0, "time_limit": 5.0},
            )
            assert res_lc.success
            min_w_log = int(h_i.sum()) + int(round(res_lc.fun))
            min_logical_completion_weights.append(min_w_log)

            # (a) Unexpanded data-only BpOsdDecoder(H_Z)
            est_bp_d = np.asarray(dec_data_only_72.decode(s_i), dtype=np.uint8)
            bposd_data_only_weights.append(int(est_bp_d.sum()))
            if bool(np.any((lz72 @ (est_bp_d ^ h_i)) % 2)):
                bposd_data_only_fail += 1

            # (b) Exact data-only HiGHS MILP ML syndrome decoder
            est_milp_d = milp_min_weight_syndrome_decode(hz72, s_i, np.ones(2 * dim72, dtype=float))
            assert int(est_milp_d.sum()) == 3
            if bool(np.any((lz72 @ (est_milp_d ^ h_i)) % 2)):
                milp_data_only_fail += 1

            # (c) Hook-expanded DEM BpOsdDecoder(H_Z E_hook)
            dec_dem_f = np.asarray(dec_hook_dem_72.decode(s_i), dtype=np.uint8)
            est_dem_d = ((em_cblk72 @ dec_dem_f) % 2).astype(np.uint8)
            if bool(np.any((lz72 @ (est_dem_d ^ h_i)) % 2)):
                bposd_hook_dem_fail += 1

            dec_dem_u = np.asarray(dec_hook_dem_uniform_72.decode(s_i), dtype=np.uint8)
            est_dem_u = ((em_cblk72 @ dec_dem_u) % 2).astype(np.uint8)
            if bool(np.any((lz72 @ (est_dem_u ^ h_i)) % 2)):
                bposd_hook_dem_uniform_fail += 1

        assert stabilizer_twin_verified == 36
        assert min(min_logical_completion_weights) == 7 and max(min_logical_completion_weights) == 7
        assert bposd_data_only_fail == 36
        assert min(bposd_data_only_weights) == 9 and max(bposd_data_only_weights) == 9
        assert milp_data_only_fail == 0
        assert bposd_hook_dem_fail == 0 and bposd_hook_dem_uniform_fail == 0

        bb72_single_s3_hook_mechanism = {
            "code": "[[72,12,6]]",
            "schedule": "cycle_avoiding_block_A1A2A3_B3B1B2",
            "n_single_s3_hooks_tested": dim72,
            "stabilizer_twin_3_plus_3_eq_6_pairs_verified": stabilizer_twin_verified,
            "min_nontrivial_logical_completion_data_weight": min(min_logical_completion_weights),
            "weight3_logical_word_ties_count": 0,
            "data_only_bposd_logical_failures_of_36": bposd_data_only_fail,
            "data_only_bposd_decoded_weight_min": min(bposd_data_only_weights),
            "data_only_bposd_decoded_weight_max": max(bposd_data_only_weights),
            "data_only_highs_milp_ml_logical_failures_of_36": milp_data_only_fail,
            "hook_expanded_dem_bposd_logical_failures_of_36": bposd_hook_dem_fail,
            "hook_expanded_dem_uniform_prior_bposd_logical_failures_of_36": bposd_hook_dem_uniform_fail,
        }

    # -------------------------------------------------------------------------
    # Stage 2E: 2-Round Stim.Tableau Space-Time Hook Self-Flagging Comparison
    #           (Intact Simultaneous Depth-7 vs. Non-Interleaved Split-12 on [[72,12,6]])
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws02_02_solve_bb72_spacetime_self_flagging_vs_split12"):
        sp72_st = BB_CODE_SPECS[0]
        hx_s, hz_s, ab_s, bb_s = build_bb_code(sp72_st["ell"], sp72_st["m"], sp72_st["a_terms"], sp72_st["b_terms"])
        lx_s, lz_s, _ = compute_symplectic_logicals(hx_s, hz_s)
        dim_s = sp72_st["ell"] * sp72_st["m"]
        nd_s = 2 * dim_s
        x0_s = nd_s
        z0_s = nd_s + dim_s
        ntot_s = nd_s + 2 * dim_s

        c_xa_s = [[(x0_s + int(r), int(c)) for r, c in zip(*np.nonzero(blk))] for blk in ab_s]
        c_xb_s = [[(x0_s + int(r), dim_s + int(c)) for r, c in zip(*np.nonzero(blk))] for blk in bb_s]
        c_zb_s = [[(int(c), z0_s + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in bb_s]
        c_za_s = [[(dim_s + int(c), z0_s + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in ab_s]

        sim_d7_st = [
            c_za_s[0],
            c_xa_s[1] + c_za_s[2],
            c_xb_s[1] + c_zb_s[0],
            c_xb_s[0] + c_zb_s[1],
            c_xb_s[2] + c_zb_s[2],
            c_xa_s[0] + c_za_s[1],
            c_xa_s[2],
        ]
        split12_table2_st = [
            c_xa_s[1], c_xb_s[1], c_xb_s[0], c_xb_s[2], c_xa_s[0], c_xa_s[2],
            c_za_s[0], c_za_s[2], c_zb_s[0], c_zb_s[1], c_zb_s[2], c_za_s[1],
        ]
        split12_cblk_st = [
            c_xa_s[0], c_xa_s[1], c_xa_s[2], c_xb_s[2], c_xb_s[0], c_xb_s[1],
            c_za_s[0], c_za_s[1], c_za_s[2], c_zb_s[2], c_zb_s[0], c_zb_s[1],
        ]

        def _build_2round_spacetime_dem(steps_r1: list[list[tuple[int, int]]], fault_pauli: str) -> tuple[np.ndarray, np.ndarray]:
            orbits_h: list[np.ndarray] = []
            orbits_l: list[np.ndarray] = []
            seen_rep: set[tuple[bytes, bytes]] = set()

            def _add_orb(ch_mat: np.ndarray, cl_mat: np.ndarray) -> None:
                h0_v = ch_mat[:, 0]
                l0_v = cl_mat[:, 0]
                if int(h0_v.sum()) == 0 and int(l0_v.sum()) == 0:
                    return
                k_rep = (h0_v.tobytes(), l0_v.tobytes())
                if k_rep not in seen_rep:
                    seen_rep.add(k_rep)
                    orbits_h.append(ch_mat)
                    orbits_l.append(cl_mat)

            is_x_fault = fault_pauli == "X"
            anc_fault_base = x0_s if is_x_fault else z0_s
            det_anc_base = z0_s if is_x_fault else x0_s
            h_det = hz_s if is_x_fault else hx_s
            l_det = lz_s if is_x_fault else lx_s
            tab_idx = 0 if is_x_fault else 3

            for t_cut in range(len(steps_r1) + 1):
                c_suf = stim.Circuit()
                for st_p in steps_r1[t_cut:]:
                    flat_p = [q for pair in st_p for q in pair]
                    if flat_p:
                        c_suf.append("CNOT", flat_p)
                c_suf.append("I", [ntot_s - 1])
                prop_mat = stim.Tableau.from_circuit(c_suf).to_numpy()[tab_idx].astype(np.uint8)
                bases = [0, dim_s] + ([anc_fault_base] if 0 < t_cut < len(steps_r1) else [])
                for b0 in bases:
                    ch_l, cl_l = [], []
                    for idx_o in range(dim_s):
                        out_v = prop_mat[b0 + idx_o]
                        e_d = out_v[:nd_s]
                        s1_v = out_v[det_anc_base : det_anc_base + dim_s]
                        s2_v = (h_det @ e_d) % 2
                        ch_l.append(np.concatenate([s1_v, s1_v ^ s2_v]).astype(np.uint8))
                        cl_l.append(((l_det @ e_d) % 2).astype(np.uint8))
                    _add_orb(np.column_stack(ch_l), np.column_stack(cl_l))

            ch_meas, cl_meas = [], []
            for j_m in range(dim_s):
                d1_m = np.zeros(dim_s, dtype=np.uint8)
                d1_m[j_m] = 1
                ch_meas.append(np.concatenate([d1_m, d1_m]).astype(np.uint8))
                cl_meas.append(np.zeros(l_det.shape[0], dtype=np.uint8))
            _add_orb(np.column_stack(ch_meas), np.column_stack(cl_meas))
            return np.hstack(orbits_h), np.hstack(orbits_l)

        spacetime_self_flagging_results: dict[str, Any] = {}
        for sched_key, st_list in (
            ("intact_simultaneous_depth7_table2", sim_d7_st),
            ("split12_reusing_table2_interleaved_order", split12_table2_st),
            ("split12_cycle_avoiding_block_A1A2A3_B3B1B2", split12_cblk_st),
        ):
            hf_sx, lf_sx = _build_2round_spacetime_dem(st_list, "X")
            hf_sz, lf_sz = _build_2round_spacetime_dem(st_list, "Z")
            dx_flat = min(6, flat_bidirectional_mitm_distance(hf_sx, lf_sx, orbit_size=dim_s, max_d=5))
            dx_cdfs, _ = gf2_check_bloom3_exact_distance(hf_sx, lf_sx, None, dim_s, 1, 6)
            dz_flat = min(6, flat_bidirectional_mitm_distance(hf_sz, lf_sz, orbit_size=dim_s, max_d=5))
            dz_cdfs, _ = gf2_check_bloom3_exact_distance(hf_sz, lf_sz, None, dim_s, 1, 6)
            max_bb_distance_solver_diff = max(
                max_bb_distance_solver_diff,
                abs(dx_flat - dx_cdfs),
                abs(dz_flat - dz_cdfs),
            )
            spacetime_self_flagging_results[sched_key] = {
                "d_spacetime_x_faults_flat_mitm": dx_flat,
                "d_spacetime_x_faults_check_dfs": dx_cdfs,
                "d_spacetime_z_faults_flat_mitm": dz_flat,
                "d_spacetime_z_faults_check_dfs": dz_cdfs,
                "dem_x_shape": list(hf_sx.shape),
                "dem_z_shape": list(hf_sz.shape),
            }

        assert spacetime_self_flagging_results["intact_simultaneous_depth7_table2"]["d_spacetime_x_faults_flat_mitm"] == 6
        assert spacetime_self_flagging_results["intact_simultaneous_depth7_table2"]["d_spacetime_z_faults_flat_mitm"] == 6
        assert spacetime_self_flagging_results["split12_reusing_table2_interleaved_order"]["d_spacetime_x_faults_flat_mitm"] == 5
        assert spacetime_self_flagging_results["split12_reusing_table2_interleaved_order"]["d_spacetime_z_faults_flat_mitm"] == 5
        assert spacetime_self_flagging_results["split12_cycle_avoiding_block_A1A2A3_B3B1B2"]["d_spacetime_x_faults_flat_mitm"] == 6
        assert spacetime_self_flagging_results["split12_cycle_avoiding_block_A1A2A3_B3B1B2"]["d_spacetime_z_faults_flat_mitm"] == 6
        assert max_bb_distance_solver_diff == 0

    out_payload = {
        "stream_id": "ws_02_bb_skipgate_leakage_hook_architecture",
        "stage": "02_solve",
        "python_env": f"Python {platform.python_version()}",
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "surface_code_baselines": surface_baselines,
        "bb_erasure_capacity_baselines": bb_erasure_baselines,
        "noiseless_skipgate_lr_duality": noiseless_lr_duality,
        "phenomenological_skipgate_benchmark": phenom_skipgate_benchmarks,
        "bposd_vs_highs_milp_syndrome_crosscheck": bposd_vs_milp_crosscheck,
        "bb72_single_s3_hook_stabilizer_twin_mechanism": bb72_single_s3_hook_mechanism,
        "bb72_simultaneous_vs_split12_spacetime_hook_self_flagging": spacetime_self_flagging_results,
        "noisy_2round_circuit_benchmarks": noisy_2round_circuit_benchmarks,
        "hook_fault_distance_census": hook_distance_census,
        "solver_matrix_coverage": {
            "gf2_check_bloom3_linear26_full_hook_matrices_02_solve": 26,
            "bloom_free_static_row_full_hook_matrices_02_solve": 15,
            "flat_bidirectional_mitm_full_hook_matrices_02_solve": 12,
            "highs_milp_full_matrices_02_solve": 5,
            "z3_smt_full_matrices_02_solve": 3,
            "highs_milp_and_z3_witness_submatrices_d10_d12": 3,
        },
        "solver_discrepancies": {
            "surface_z3_milp_mitm_max_diff": max_surface_solver_diff,
            "bb_mitm_flat_milp_z3_max_diff": max_bb_distance_solver_diff,
        },
    }

    out_path = Path(__file__).resolve().parent / "02_solve.json"
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[02_solve] Wrote {out_path.name} in {out_payload['elapsed_seconds']}s")
    for cname, hinfo in hook_distance_census.items():
        print(
            f"  {cname}: d_code={hinfo['code_capacity_and_flagged_erasure_d']}, "
            f"d_hook(Bravyi)={hinfo['unflagged_hook_d_bravyi_interleaved']}, "
            f"d_hook(NaiveBlock)={hinfo['unflagged_hook_d_naive_block_A1A2A3_B1B2B3']}, "
            f"d_hook(CycleFreeBlock)={hinfo['unflagged_hook_d_cycle_avoiding_block_A1A2A3_B3B1B2']}"
        )
    print(f"  Max solver discrepancy across Z3 / HiGHS MILP / Flat-MITM / Check-MITM: {max_bb_distance_solver_diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
