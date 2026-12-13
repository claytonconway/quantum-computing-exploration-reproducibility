#!/usr/bin/env python3
"""Stage 1 exact symbolic and algebraic derivations for Track IV (WS-01):
Girth-4 vs. Girth-6 BP False-Convergence Thresholds, Self-Stress Nullspace Gating,
and Per-Cluster Space-Time DEM Condensation in Bivariate-Bicycle qLDPC Decoders.

Proves and cross-checks Theorems 1, 2, and 3 using SymPy exact symbolic algebra,
exact GF(2) linear algebra, 50-digit mpmath 2D discrete Fourier transforms,
and SciPy HiGHS MILP factorization checks, emitting 01_derive.json.
"""

from __future__ import annotations

from collections import Counter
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

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import galois  # noqa: E402
from ldpc import BpDecoder  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import csc_matrix  # noqa: E402
import sympy as sp  # noqa: E402

GF2 = galois.GF(2)
STREAM_DIR = Path(__file__).resolve().parent


def build_bb_code(
    ell: int,
    m: int,
    a_terms: list[tuple[int, int]],
    b_terms: list[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Construct two-block Bivariate-Bicycle CSS matrices H_X = [A | B], H_Z = [B^T | A^T]."""
    dim = ell * m
    sx = np.zeros((ell, ell), dtype=np.uint8)
    for i in range(ell):
        sx[i, (i + 1) % ell] = 1
    sy = np.zeros((m, m), dtype=np.uint8)
    for j in range(m):
        sy[j, (j + 1) % m] = 1

    def mono_mat(px: int, py: int) -> np.ndarray:
        mx = np.linalg.matrix_power(sx, px % ell) % 2
        my = np.linalg.matrix_power(sy, py % m) % 2
        return np.kron(mx, my).astype(np.uint8)

    a_blocks = [mono_mat(px, py) for (px, py) in a_terms]
    b_blocks = [mono_mat(px, py) for (px, py) in b_terms]
    mat_a = np.zeros((dim, dim), dtype=np.uint8)
    for blk in a_blocks:
        mat_a ^= blk
    mat_b = np.zeros((dim, dim), dtype=np.uint8)
    for blk in b_blocks:
        mat_b ^= blk

    hx = np.hstack([mat_a, mat_b]).astype(np.uint8)
    hz = np.hstack([mat_b.T, mat_a.T]).astype(np.uint8)
    return hx, hz, a_blocks, b_blocks


def compute_symplectic_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact symplectic CSS logical bases L_X, L_Z satisfying L_X @ L_Z.T % 2 == I_k."""
    n = hx.shape[1]
    hx_gf = GF2(hx)
    hz_gf = GF2(hz)
    rx = int(np.linalg.matrix_rank(hx_gf))
    rz = int(np.linalg.matrix_rank(hz_gf))
    k = n - rx - rz
    if k <= 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8), 0

    ker_hz = hz_gf.null_space()
    ker_hx = hx_gf.null_space()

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


def spectral_trace_bb_mpmath(
    ell: int,
    m: int,
    a_terms: list[tuple[int, int]],
    b_terms: list[tuple[int, int]],
    dps: int = 50,
) -> mp.mpf:
    """50-digit mpmath 2D discrete Fourier evaluation of tr((H_X H_X^T)^2) over Z_ell x Z_m."""
    mp.mp.dps = dps
    two_pi = 2 * mp.pi
    total = mp.mpf(0)
    for u in range(ell):
        wx = mp.exp(1j * two_pi * mp.mpf(u) / mp.mpf(ell))
        for v in range(m):
            wy = mp.exp(1j * two_pi * mp.mpf(v) / mp.mpf(m))
            lam_a = mp.mpc(0)
            for px, py in a_terms:
                lam_a += (wx**px) * (wy**py)
            lam_b = mp.mpc(0)
            for px, py in b_terms:
                lam_b += (wx**px) * (wy**py)
            mag = abs(lam_a) ** 2 + abs(lam_b) ** 2
            total += mag**2
    return mp.re(total)


def difference_multiset_c4(
    ell: int,
    m: int,
    a_terms: list[tuple[int, int]],
    b_terms: list[tuple[int, int]],
) -> tuple[int, dict[str, int]]:
    """Compute C_4^Tanner(H_X) directly from non-identity difference-monomial multiplicities m_g."""
    mult: Counter[tuple[int, int]] = Counter()
    for block in (a_terms, b_terms):
        for i, (x1, y1) in enumerate(block):
            for j, (x2, y2) in enumerate(block):
                if i != j:
                    diff = ((x1 - x2) % ell, (y1 - y2) % m)
                    if diff != (0, 0):
                        mult[diff] += 1
    sum_pairs = sum(cnt * (cnt - 1) for cnt in mult.values())
    c4_val = (ell * m * sum_pairs) // 4
    mult_str = {f"({gx},{gy})": int(cnt) for (gx, gy), cnt in sorted(mult.items()) if cnt > 1}
    return c4_val, mult_str


def milp_support_confined_min_cost(
    h_pcm: np.ndarray,
    syndrome: np.ndarray,
    e_base: np.ndarray,
    active_cols: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Global support-confined minimum-weight syndrome solve via HiGHS MILP (fixing V \\ C to e_base)."""
    n_cols = h_pcm.shape[1]
    mask_ext = np.ones(n_cols, dtype=bool)
    mask_ext[active_cols] = False
    e_ext = np.zeros(n_cols, dtype=np.uint8)
    e_ext[mask_ext] = e_base[mask_ext]
    ext_cost = float(np.dot(weights[mask_ext], e_ext[mask_ext]))
    rhs = ((syndrome ^ ((h_pcm @ e_ext) % 2))).astype(float)

    h_sub = h_pcm[:, active_cols]
    m_rows, k_sub = h_sub.shape
    c_vec = np.concatenate([weights[active_cols], np.zeros(m_rows, dtype=float)])
    a_eq = csc_matrix(np.hstack([h_sub.astype(float), -2.0 * np.eye(m_rows, dtype=float)]))
    ub = np.concatenate([np.ones(k_sub, dtype=float), np.floor(h_sub.sum(axis=1) / 2.0)])
    res = milp(
        c=c_vec,
        integrality=np.ones(k_sub + m_rows, dtype=int),
        bounds=Bounds(np.zeros(k_sub + m_rows, dtype=float), ub),
        constraints=LinearConstraint(a_eq, rhs, rhs),
        options={"mip_rel_gap": 0.0, "time_limit": 5.0},
    )
    if not res.success:
        raise RuntimeError(f"Support-confined MILP failed: {res.message}")
    return ext_cost + float(res.fun)


def gf2_component_exact_min_cost(
    h_comp: np.ndarray,
    rhs_comp: np.ndarray,
    w_comp: np.ndarray,
) -> tuple[float, int]:
    """Exact GF(2) RREF + exhaustive 2^nu nullspace enumeration on a single check-disjoint component."""
    m_c, k_c = h_comp.shape
    aug = GF2(np.hstack([h_comp, rhs_comp.reshape(-1, 1)]))
    rref = np.array(aug.row_reduce(), dtype=np.uint8)
    pivots: list[int] = []
    piv_row: dict[int, int] = {}
    for r in range(m_c):
        nz = np.flatnonzero(rref[r, :k_c])
        if len(nz) == 0:
            if rref[r, k_c] == 1:
                raise RuntimeError("Component linear system inconsistent")
        else:
            pcol = int(nz[0])
            pivots.append(pcol)
            piv_row[pcol] = r
    free_cols = [c for c in range(k_c) if c not in set(pivots)]
    nu = len(free_cols)
    x_part = np.zeros(k_c, dtype=np.uint8)
    for pcol, r in piv_row.items():
        x_part[pcol] = rref[r, k_c]
    null_basis = np.zeros((nu, k_c), dtype=np.uint8)
    for fi, fcol in enumerate(free_cols):
        null_basis[fi, fcol] = 1
        for pcol, r in piv_row.items():
            if rref[r, fcol] == 1:
                null_basis[fi, pcol] = 1
    best_cost = float(np.dot(w_comp, x_part))
    for mask in range(1, 1 << nu):
        cand = x_part.copy()
        tmp = mask
        bi = 0
        while tmp:
            if tmp & 1:
                cand ^= null_basis[bi]
            tmp >>= 1
            bi += 1
        cost = float(np.dot(w_comp, cand))
        if cost < best_cost:
            best_cost = cost
    return best_cost, nu


def main() -> int:
    t_start = time.perf_counter()

    # =========================================================================
    # Stage 1A: Theorem 1(a) Girth-4 Golden-Ratio Single-Fault Over-Flip Proof
    # =========================================================================
    with stage_timeout(seconds=60, label="stage1a_theorem1_girth4_golden_ratio"):
        tau, p_sym, alpha_sym, lam_sym = sp.symbols("tau p alpha Lambda0", positive=True)
        # tanh(2 * atanh(tau^3)) = 2 * tau^3 / (1 + tau^6)
        tanh_2m1 = (2 * tau**3) / (1 + tau**6)
        diff_expr = sp.simplify(tanh_2m1 - tau)
        expected_factored = -tau * (tau**2 - 1) * (tau**4 + tau**2 - 1) / (1 + tau**6)
        sympy_girth4_poly_residual = int(sp.simplify(diff_expr - expected_factored) != 0)

        u_sym = sp.Symbol("u", positive=True)
        pos_roots_u = [r for r in sp.solve(sp.Eq(u_sym**2 + u_sym - 1, 0), u_sym) if sp.N(r) > 0]
        assert len(pos_roots_u) == 1
        u_golden_inv = pos_roots_u[0]  # (sqrt(5) - 1) / 2 = 1 / phi
        phi_golden = (1 + sp.sqrt(5)) / 2
        assert sp.simplify(u_golden_inv - 1 / phi_golden) == 0
        tau_crit_exact = sp.sqrt(u_golden_inv)
        p_crit_exact = sp.simplify((1 - tau_crit_exact) / 2)

        mp.mp.dps = 50
        phi_mp = (mp.mpf(1) + mp.sqrt(5)) / 2
        tau_crit_mp = 1 / mp.sqrt(phi_mp)
        p_crit_mp = (mp.mpf(1) - tau_crit_mp) / 2

        # Attenuated minimum-sum symbolic t=1 posteriors on [[7,1,3]] hub fault q0=6, s=[1,1,1]^T:
        d1_ms_v1 = (1 - alpha_sym) * lam_sym
        d1_ms_v2 = (1 - 2 * alpha_sym) * lam_sym
        d1_ms_v6 = (1 - 3 * alpha_sym) * lam_sym
        ms_true_interval_mid = sp.Rational(5, 12)  # in (1/3, 1/2)
        ms_snap_interval_mid = sp.Rational(5, 8)   # 0.625 in [1/2, 1)
        assert sp.simplify(d1_ms_v1.subs(alpha_sym, ms_true_interval_mid) / lam_sym) > 0
        assert sp.simplify(d1_ms_v2.subs(alpha_sym, ms_true_interval_mid) / lam_sym) > 0
        assert sp.simplify(d1_ms_v6.subs(alpha_sym, ms_true_interval_mid) / lam_sym) < 0
        assert sp.simplify(d1_ms_v1.subs(alpha_sym, ms_snap_interval_mid) / lam_sym) > 0
        assert sp.simplify(d1_ms_v2.subs(alpha_sym, ms_snap_interval_mid) / lam_sym) < 0
        assert sp.simplify(d1_ms_v6.subs(alpha_sym, ms_snap_interval_mid) / lam_sym) < 0

        # Numerical cross-check of 50-digit mpmath closed-form LLRs vs live ldpc.BpDecoder(max_iter=1)
        h_steane = np.array(
            [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]],
            dtype=np.uint8,
        )
        _, lz_steane, _ = compute_symplectic_logicals(h_steane, h_steane)
        e_hub = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)
        s_hub = (h_steane @ e_hub) % 2

        test_priors = [1e-4, 1e-3, 0.01, 0.03, 0.05, 0.08, 0.105, 0.1069, 0.1070, 0.12, 0.15, 0.20]
        max_llr_formula_vs_ldpc_diff = 0.0
        steane_prior_sweep_records = []
        for p_val in test_priors:
            t0_mp = mp.mpf(1) - 2 * mp.mpf(p_val)
            lam0_mp = mp.log((mp.mpf(1) - mp.mpf(p_val)) / mp.mpf(p_val))
            m1_mp = -2 * mp.atanh(t0_mp**3)
            analytic_llr = np.array(
                [
                    float(lam0_mp + m1_mp),
                    float(lam0_mp + m1_mp),
                    float(lam0_mp + 2 * m1_mp),
                    float(lam0_mp + m1_mp),
                    float(lam0_mp + 2 * m1_mp),
                    float(lam0_mp + 2 * m1_mp),
                    float(lam0_mp + 3 * m1_mp),
                ],
                dtype=float,
            )
            bpd1 = BpDecoder(h_steane, error_rate=p_val, max_iter=1, bp_method="product_sum", schedule="parallel")
            dec1 = np.asarray(bpd1.decode(s_hub), dtype=np.uint8)
            llr1 = np.asarray(bpd1.log_prob_ratios, dtype=float)
            diff_llr = float(np.max(np.abs(analytic_llr - llr1)))
            max_llr_formula_vs_ldpc_diff = max(max_llr_formula_vs_ldpc_diff, diff_llr)
            is_false_snap = bool(bpd1.converge) and bool(np.all((h_steane @ dec1) % 2 == s_hub)) and bool(
                np.any((lz_steane @ (dec1 ^ e_hub)) % 2)
            )
            predicted_snap = bool(mp.mpf(p_val) < p_crit_mp)
            assert is_false_snap == predicted_snap, f"Mismatch at p={p_val}"
            steane_prior_sweep_records.append(
                {
                    "p": p_val,
                    "d1_V2_analytic": round(float(lam0_mp + 2 * m1_mp), 8),
                    "converged_iter1": bool(bpd1.converge),
                    "decoded_weight": int(dec1.sum()),
                    "wrong_coset_false_snap": is_false_snap,
                    "llr_max_abs_diff": diff_llr,
                }
            )

        # Verify serial product_sum recovers 7/7 single-qubit faults on Steane [[7,1,3]]
        bpd_serial = BpDecoder(h_steane, error_rate=0.05, max_iter=20, bp_method="product_sum", schedule="serial")
        serial_rescued = 0
        for q_idx in range(7):
            eq = np.zeros(7, dtype=np.uint8)
            eq[q_idx] = 1
            dq = np.asarray(bpd_serial.decode((h_steane @ eq) % 2), dtype=np.uint8)
            if bpd_serial.converge and not np.any((lz_steane @ (dq ^ eq)) % 2):
                serial_rescued += 1

        # Verify girth-4 CSS Hamming [[15,7,3]] (C_4 = 36) single-fault weight-11 MS(0.625) false snap
        h_ham15 = np.array([[(col >> b) & 1 for col in range(1, 16)] for b in range(4)], dtype=np.uint8)
        _, lz_ham15, k_ham15 = compute_symplectic_logicals(h_ham15, h_ham15)
        bpd_ham15_ms = BpDecoder(
            h_ham15, error_rate=0.03, max_iter=20, bp_method="minimum_sum", ms_scaling_factor=0.625
        )
        e_hub15 = np.zeros(15, dtype=np.uint8)
        e_hub15[14] = 1
        s_hub15 = (h_ham15 @ e_hub15) % 2
        d_hub15 = np.asarray(bpd_ham15_ms.decode(s_hub15), dtype=np.uint8)
        ham15_hub_snap = (
            bool(bpd_ham15_ms.converge)
            and bool(np.all((h_ham15 @ d_hub15) % 2 == s_hub15))
            and bool(np.any((lz_ham15 @ (d_hub15 ^ e_hub15)) % 2))
        )

    # =========================================================================
    # Stage 1B: Theorem 1(b) 2D Fourier & Difference-Multiset 4-Cycle Trace Law
    # =========================================================================
    with stage_timeout(seconds=60, label="stage1b_theorem1_2d_fourier_cycle_trace"):
        ell_s, m_s, c4_s, dv_s, dc_s = sp.symbols("ell m C4 dv dc", integer=True, positive=True)
        m_checks_s = ell_s * m_s
        n_data_s = 2 * ell_s * m_s
        # General biregular incidence identity: sum_{i,j} G_{i,j}^2 = M * dc^2 + n * dv * (dv - 1) + 4 * C4
        tr_general = m_checks_s * dc_s**2 + n_data_s * dv_s * (dv_s - 1) + 4 * c4_s
        tr_bb = sp.simplify(tr_general.subs({dv_s: 3, dc_s: 6}))
        sympy_trace_coeff_residual = int(sp.simplify(tr_bb - (24 * n_data_s + 4 * c4_s)) != 0)

        code_specs = [
            ("[[72,12,6]]", 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], True),
            ("[[90,8,10]]", 15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)], True),
            ("[[108,8,10]]", 9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], True),
            ("[[144,12,12]]", 12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], True),
            ("[[288,12,18]]", 12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)], True),
            ("G4_BB72_d8_ctrl", 6, 6, [(2, 0), (3, 5), (3, 3)], [(1, 4), (2, 3), (4, 0)], False),
            ("G4_BB72_d4_ctrl", 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 0), (0, 1), (0, 2)], False),
        ]

        spectral_records: dict[str, Any] = {}
        max_mpmath_fourier_vs_int_diff = 0.0
        max_multiset_vs_matrix_c4_diff = 0
        max_css_comm_residual = 0
        max_symplectic_biorth_residual = 0

        for name, ell_i, m_i, a_t, b_t, expect_girth6 in code_specs:
            hx, hz, _, _ = build_bb_code(ell_i, m_i, a_t, b_t)
            lx, lz, k_code = compute_symplectic_logicals(hx, hz)
            n_code = 2 * ell_i * m_i

            comm_res = int(np.max((hx.astype(int) @ hz.T.astype(int)) % 2))
            biorth_res = int(np.max(np.abs(((lx.astype(int) @ lz.T.astype(int)) % 2) - np.eye(k_code, dtype=int))))
            max_css_comm_residual = max(max_css_comm_residual, comm_res)
            max_symplectic_biorth_residual = max(max_symplectic_biorth_residual, biorth_res)

            hht = hx.astype(int) @ hx.T.astype(int)
            tr_int = int(np.trace(hht @ hht))
            c4_mat = (tr_int - 24 * n_code) // 4
            assert 24 * n_code + 4 * c4_mat == tr_int

            c4_mult, collisions = difference_multiset_c4(ell_i, m_i, a_t, b_t)
            max_multiset_vs_matrix_c4_diff = max(max_multiset_vs_matrix_c4_diff, abs(c4_mult - c4_mat))

            tr_mp = spectral_trace_bb_mpmath(ell_i, m_i, a_t, b_t, dps=50)
            f_diff = float(abs(tr_mp - mp.mpf(tr_int)))
            max_mpmath_fourier_vs_int_diff = max(max_mpmath_fourier_vs_int_diff, f_diff)

            if expect_girth6:
                assert c4_mat == 0 and tr_int == 24 * n_code
            else:
                assert c4_mat > 0 and tr_int == 24 * n_code + 4 * c4_mat

            spectral_records[name] = {
                "n": n_code,
                "k": k_code,
                "ell": ell_i,
                "m": m_i,
                "trace_int": tr_int,
                "baseline_24n": 24 * n_code,
                "c4_tanner_matrix": c4_mat,
                "c4_tanner_multiset": c4_mult,
                "difference_collisions": collisions,
                "mpmath50_vs_int_residual": f_diff,
                "css_comm_residual": comm_res,
                "symplectic_biorth_residual": biorth_res,
            }

    # =========================================================================
    # Stage 1C: Theorem 1(c) Coset Over-Flip Bound & Girth-6 Weight-<=2 Law
    # =========================================================================
    with stage_timeout(seconds=60, label="stage1c_theorem1_girth6_weight2_law"):
        # 1. Exact girth-6 w=1 product_sum 1-iteration threshold: 3 * atanh(tau^5) = atanh(tau)
        # tanh(3 * atanh(z)) = (3 z + z^3) / (1 + 3 z^2) with z = tau^5
        z5 = tau**5
        tanh_3m1 = (3 * z5 + z5**3) / (1 + 3 * z5**2)
        poly_w1 = sp.factor(sp.numer(sp.together(tanh_3m1 - tau)))
        expected_w1_poly = tau * (tau - 1) * (tau + 1) * (
            tau**12 + tau**10 - 2 * tau**8 - 2 * tau**6 - 2 * tau**4 + tau**2 + 1
        )
        sympy_w1_poly_residual = int(sp.simplify(poly_w1 - expected_w1_poly) != 0)
        poly_w1_u = u_sym**6 + u_sym**5 - 2 * u_sym**4 - 2 * u_sym**3 - 2 * u_sym**2 + u_sym + 1
        u_roots_w1 = [float(r) for r in sp.real_roots(poly_w1_u) if 0 < float(r) < 1]
        assert len(u_roots_w1) == 1
        u1_mp = mp.findroot(lambda x: x**6 + x**5 - 2 * x**4 - 2 * x**3 - 2 * x**2 + x + 1, mp.mpf("0.65"))
        p1_bb_mp = (1 - mp.sqrt(u1_mp)) / 2
        assert abs(3 * mp.atanh((1 - 2 * p1_bb_mp) ** 5) - mp.atanh(1 - 2 * p1_bb_mp)) < mp.mpf("1e-45")

        # Cross-check w=1 product_sum 1-iteration sign boundary against live ldpc.BpDecoder
        _, hz72_c, _, _ = build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
        e1_test = np.zeros(72, dtype=np.uint8)
        e1_test[0] = 1
        s1_test = (hz72_c @ e1_test) % 2
        p1_f = float(p1_bb_mp)
        for pv_chk, expect_1iter_conv in [(0.05, True), (p1_f - 1e-4, True), (p1_f + 1e-4, False), (0.15, False)]:
            bpd_w1 = BpDecoder(hz72_c, error_rate=pv_chk, max_iter=1, bp_method="product_sum", schedule="parallel")
            d_w1 = np.asarray(bpd_w1.decode(s1_test), dtype=np.uint8)
            assert bool(bpd_w1.converge) == expect_1iter_conv
            if expect_1iter_conv:
                assert np.array_equal(d_w1, e1_test)
            else:
                assert int(d_w1.sum()) == 0  # non-convergence, never false snap

        # 2. Exact girth-6 w=2 shared-check t=1 extrinsic message-flip threshold: 2 * atanh(tau^5) = atanh(tau)
        # <=> tau^10 - 2 tau^4 + 1 = 0 <=> (u - 1)(u^4 + u^3 + u^2 - u - 1) = 0 with u = tau^2
        poly_w2_u = sp.factor(u_sym**5 - 2 * u_sym**2 + 1)
        expected_w2_u = (u_sym - 1) * (u_sym**4 + u_sym**3 + u_sym**2 - u_sym - 1)
        sympy_w2_poly_residual = int(sp.simplify(poly_w2_u - expected_w2_u) != 0)
        u2_mp = mp.findroot(lambda x: x**4 + x**3 + x**2 - x - 1, mp.mpf("0.84"))
        p2_bb_mp = (1 - mp.sqrt(u2_mp)) / 2
        assert abs(2 * mp.atanh((1 - 2 * p2_bb_mp) ** 5) - mp.atanh(1 - 2 * p2_bb_mp)) < mp.mpf("1e-45")

        # 3. Minimum-sum 2-iteration non-fault positivity & fault flip inequalities across alpha in (1/2, (1+sqrt(17))/8):
        #    - Fault qubits (shared check): (1 - 2*alpha)*(1 + alpha) < 0 iff alpha > 1/2
        #    - Non-fault b=2 bridges (max_bridges_per_sat_check <= 1): (1 - alpha) > 0
        #    - Non-fault b=1 qubits (<=2 bridged sat checks): 1 - alpha - 2*alpha*(2*alpha - 1) = 1 + alpha - 4*alpha^2 > 0
        #    - Non-fault b=0 qubits (<=3 bridged sat checks): 1 - 3*alpha*(2*alpha - 1) = 1 + 3*alpha - 6*alpha^2 > 0
        fault_ms_expr = sp.expand(1 - 2 * alpha_sym - alpha_sym * (2 * alpha_sym - 1))
        assert sp.simplify(fault_ms_expr - (1 - 2 * alpha_sym) * (1 + alpha_sym)) == 0
        quad_ms = sp.expand(1 - alpha_sym - 2 * alpha_sym * (2 * alpha_sym - 1))
        assert sp.simplify(quad_ms - (1 + alpha_sym - 4 * alpha_sym**2)) == 0
        alpha_upper_exact = (1 + sp.sqrt(17)) / 8
        margin_at_0p625 = sp.simplify(quad_ms.subs(alpha_sym, sp.Rational(5, 8)))
        assert margin_at_0p625 == sp.Rational(1, 16)
        assert sp.simplify(fault_ms_expr.subs(alpha_sym, sp.Rational(5, 8))) == sp.Rational(-13, 32)

        # 4. Structural verification across all 5 Bravyi girth-6 BB codes: max_bridges_per_sat_check == 1 (d_cl >= 5 => 6)
        #    AND exhaustive w=2 2-iteration minimum_sum(0.625) recovery check in live ldpc.BpDecoder
        bridge_audit: dict[str, int] = {}
        w2_minsum_2iter_audit: dict[str, dict[str, Any]] = {}
        for name, ell_i, m_i, a_t, b_t, expect_girth6 in code_specs:
            if not expect_girth6:
                continue
            _, hz, _, _ = build_bb_code(ell_i, m_i, a_t, b_t)
            n_c = hz.shape[1]
            max_b = 0
            pairs_checked = 0
            pairs_recovered_2iter = 0
            bpd_ms2 = BpDecoder(hz, error_rate=0.025, max_iter=2, bp_method="minimum_sum", ms_scaling_factor=0.625, schedule="parallel")
            # By Z_ell x Z_m translation symmetry on L and R blocks, anchor q1 in {0, n_c // 2}
            for q1 in (0, n_c // 2):
                for q2 in range(n_c):
                    if q1 == q2:
                        continue
                    e2_vec = np.zeros(n_c, dtype=np.uint8)
                    e2_vec[q1] = 1
                    e2_vec[q2] = 1
                    s2_vec = (hz @ e2_vec) % 2
                    d2_out = np.asarray(bpd_ms2.decode(s2_vec), dtype=np.uint8)
                    pairs_checked += 1
                    if bpd_ms2.converge and np.array_equal(d2_out, e2_vec):
                        pairs_recovered_2iter += 1
                    inter = np.flatnonzero(hz[:, q1] & hz[:, q2])
                    if len(inter) == 1:
                        c0 = int(inter[0])
                        u_mask = (hz[:, q1] ^ hz[:, q2]).astype(bool)
                        deg_u = hz[u_mask, :].sum(axis=0).astype(int)
                        deg_u[q1] = 0
                        deg_u[q2] = 0
                        bridges = np.flatnonzero(deg_u == 2)
                        if len(bridges) > 0:
                            sat_mask = ~u_mask
                            sat_mask[c0] = False
                            cnts = hz[sat_mask][:, bridges].sum(axis=1)
                            if len(cnts) > 0:
                                max_b = max(max_b, int(cnts.max()))
            assert max_b <= 1, f"Unexpected weight-4 classical codeword witness on {name}"
            assert pairs_recovered_2iter == pairs_checked, f"MS(0.625) iter-2 failed on {name}"
            bridge_audit[name] = max_b
            w2_minsum_2iter_audit[name] = {
                "pairs_checked": pairs_checked,
                "pairs_recovered_2iter": pairs_recovered_2iter,
            }

    # =========================================================================
    # Stage 1D: Theorem 2 Self-Stress Nullspace & Stacked Rank-Nullity Audit
    # =========================================================================
    with stage_timeout(seconds=60, label="stage1d_theorem2_nullspace_coset_criterion"):
        rng = np.random.default_rng(20261209)
        _, hz72, _, _ = build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
        lx72, lz72, _ = compute_symplectic_logicals(*build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])[:2])

        n_thm2_trials = 400
        bijection_mismatches = 0
        logical_rank_mismatches = 0
        active_row_kernel_mismatches = 0
        xor_witness_mismatches = 0

        for idx in range(n_thm2_trials):
            e_hat = rng.integers(0, 2, size=72, dtype=np.uint8)
            s_vec = (hz72 @ e_hat) % 2

            if idx < 100:
                # Trivial-stabilizer-containing subsets (nu > 0, no logical flip)
                stab_row = int(rng.integers(36))
                base_supp = set(np.flatnonzero(lx72[0] if idx % 2 == 1 else build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])[0][stab_row]).tolist())
                extra = set(rng.choice(72, size=int(rng.integers(2, 9)), replace=False).tolist())
                c_cols = np.array(sorted(base_supp | extra)[:14], dtype=int)
                if len(c_cols) < len(base_supp):
                    c_cols = np.array(sorted(base_supp), dtype=int)
            else:
                k_sub = int(rng.integers(1, 15))
                c_cols = np.sort(rng.choice(72, size=k_sub, replace=False))

            hc = hz72[:, c_cols]
            lc = lz72[:, c_cols]
            rk_h = int(np.linalg.matrix_rank(GF2(hc)))
            nu = len(c_cols) - rk_h
            rk_hl = int(np.linalg.matrix_rank(GF2(np.vstack([hc, lc]))))

            # Active-row restriction check
            act_rows = np.flatnonzero(np.any(hc == 1, axis=1))
            rk_act = int(np.linalg.matrix_rank(GF2(hc[act_rows, :]))) if len(act_rows) > 0 else 0
            if rk_act != rk_h:
                active_row_kernel_mismatches += 1

            # Brute-force enumerate all 2^|C| assignments in C (|C| <= 14 -> <= 16,384)
            k_c = len(c_cols)
            valid_count = 0
            logical_outcomes: set[bytes] = set()
            base_obs = ((lz72 @ e_hat) % 2).tobytes()
            logical_outcomes.add(base_obs)
            # Vectorized brute force over all 2^k_c binary shifts delta_C
            all_masks = np.arange(1 << k_c, dtype=np.uint32)
            bits = ((all_masks[:, None] >> np.arange(k_c, dtype=np.uint32)) & 1).astype(np.uint8)
            syn_shifts = (bits @ hc.T) % 2
            ker_mask = np.all(syn_shifts == 0, axis=1)
            valid_count = int(np.sum(ker_mask))
            if valid_count != (1 << nu):
                bijection_mismatches += 1

            ker_bits = bits[ker_mask]
            obs_shifts = (ker_bits @ lc.T) % 2
            has_nontrivial_logical_shift = bool(np.any(obs_shifts != 0))
            if has_nontrivial_logical_shift != (rk_h < rk_hl):
                logical_rank_mismatches += 1

            # Conjugate trial pair check: if valid_count >= 2, pick two distinct valid solutions e_plus != e_minus
            if valid_count >= 2:
                delta_c = ker_bits[1]
                e_plus = e_hat.copy()
                e_minus = e_hat.copy()
                e_minus[c_cols] ^= delta_c
                delta_full = e_plus ^ e_minus
                supp_d = np.flatnonzero(delta_full)
                nu_supp = len(supp_d) - int(np.linalg.matrix_rank(GF2(hz72[:, supp_d])))
                if not (np.all((hz72 @ delta_full) % 2 == 0) and len(supp_d) > 0 and nu_supp >= 1):
                    xor_witness_mismatches += 1

    # =========================================================================
    # Stage 1E: Theorem 3 Block-Diagonal Factorization, Monolithic Cap & Cubic Bound
    # =========================================================================
    with stage_timeout(seconds=60, label="stage1e_theorem3_cluster_factorization"):
        # 1. Symbolic signed binary shift cost identity: for b, d in {0, 1}, b XOR d = b + (1 - 2 b) d
        b_bit, d_bit, w_sym = sp.symbols("b d w")
        xor_arith = b_bit + d_bit - 2 * b_bit * d_bit
        signed_shift_form = b_bit + (1 - 2 * b_bit) * d_bit
        sympy_signed_xor_cost_residual = int(sp.simplify(xor_arith - signed_shift_form) != 0)

        # 2. Exact check-disjoint multi-component MILP vs local GF(2) nullspace sum across 200 random systems
        n_thm3_systems = 200
        max_factorization_cost_diff = 0.0
        monolithic_obstruction_verified = 0
        holder_cubic_violations = 0

        for sys_idx in range(n_thm3_systems):
            r_comps = int(rng.integers(2, 7))
            comp_mats = []
            comp_rhs = []
            comp_weights = []
            comp_ebase = []
            comp_c_sizes = []
            min_unsat_cols_needed = 0

            for _ in range(r_comps):
                mc = int(rng.integers(3, 8))
                kc = int(rng.integers(4, 10))
                h_loc = rng.integers(0, 2, size=(mc, kc), dtype=np.uint8)
                # Ensure no empty column
                for jc in range(kc):
                    if not np.any(h_loc[:, jc]):
                        h_loc[int(rng.integers(mc)), jc] = 1
                x_true_loc = rng.integers(0, 2, size=kc, dtype=np.uint8)
                eb_loc = rng.integers(0, 2, size=kc, dtype=np.uint8)
                s_loc = (h_loc @ x_true_loc) % 2
                w_loc = rng.uniform(0.8, 4.5, size=kc)
                s_tilde_loc = s_loc ^ ((h_loc @ eb_loc) % 2)
                if np.any(s_tilde_loc):
                    min_unsat_cols_needed += 1

                comp_mats.append(h_loc)
                comp_rhs.append(s_loc)
                comp_weights.append(w_loc)
                comp_ebase.append(eb_loc)
                comp_c_sizes.append(kc)

            # Assemble global block-diagonal matrix + exterior spectators
            n_ext = 6
            m_tot = sum(mat.shape[0] for mat in comp_mats)
            k_act_tot = sum(comp_c_sizes)
            h_glob = np.zeros((m_tot, k_act_tot + n_ext), dtype=np.uint8)
            h_glob[:, k_act_tot:] = rng.integers(0, 2, size=(m_tot, n_ext), dtype=np.uint8)
            eb_ext = rng.integers(0, 2, size=n_ext, dtype=np.uint8)
            w_ext = rng.uniform(1.0, 3.0, size=n_ext)

            r_off = 0
            c_off = 0
            s_glob = (h_glob[:, k_act_tot:] @ eb_ext) % 2
            for h_loc, s_loc in zip(comp_mats, comp_rhs):
                mc, kc = h_loc.shape
                h_glob[r_off : r_off + mc, c_off : c_off + kc] = h_loc
                s_glob[r_off : r_off + mc] ^= s_loc
                r_off += mc
                c_off += kc

            eb_glob = np.concatenate(comp_ebase + [eb_ext])
            w_glob = np.concatenate(comp_weights + [w_ext])
            active_cols = np.arange(k_act_tot, dtype=int)

            cost_global_milp = milp_support_confined_min_cost(h_glob, s_glob, eb_glob, active_cols, w_glob)
            cost_local_sum = float(np.dot(w_ext, eb_ext))
            for h_loc, s_loc, w_loc in zip(comp_mats, comp_rhs, comp_weights):
                c_opt, _ = gf2_component_exact_min_cost(h_loc, s_loc, w_loc)
                cost_local_sum += c_opt

            max_factorization_cost_diff = max(max_factorization_cost_diff, abs(cost_global_milp - cost_local_sum))

            # Verify cubic Holder inequality: sum c_i^3 <= (max c_i^2) * sum c_i
            cubic_sum = sum(sz**3 for sz in comp_c_sizes)
            holder_rhs = (max(comp_c_sizes) ** 2) * sum(comp_c_sizes)
            if cubic_sum > holder_rhs:
                holder_cubic_violations += 1

            # Verify monolithic cap failure whenever k_cap < r_unsat for C_mono <= C,
            # and whenever k_cap_all < ceil(r_unsat / d_v_max) across all V (including exterior columns)
            if min_unsat_cols_needed >= 2:
                k_cap = min_unsat_cols_needed - 1
                chosen = rng.choice(k_act_tot, size=k_cap, replace=False)
                s_tilde_glob = s_glob ^ ((h_glob @ eb_glob) % 2)
                # At least one nonzero-residual component receives 0 columns in `chosen <= C`, so s_tilde_glob not in Im(H[:, chosen])
                aug_cap = GF2(np.hstack([h_glob[:, chosen], s_tilde_glob.reshape(-1, 1)]))
                rk_lhs = int(np.linalg.matrix_rank(GF2(h_glob[:, chosen])))
                rk_aug = int(np.linalg.matrix_rank(aug_cap))
                assert rk_aug > rk_lhs
                monolithic_obstruction_verified += 1

                dv_max = int(h_glob.sum(axis=0).max())
                k_cap_all = (min_unsat_cols_needed - 1) // dv_max
                if k_cap_all >= 1:
                    chosen_all = rng.choice(k_act_tot + n_ext, size=k_cap_all, replace=False)
                    aug_all = GF2(np.hstack([h_glob[:, chosen_all], s_tilde_glob.reshape(-1, 1)]))
                    rk_all = int(np.linalg.matrix_rank(GF2(h_glob[:, chosen_all])))
                    assert int(np.linalg.matrix_rank(aug_all)) > rk_all

    out_data = {
        "stream_id": "ws_01_bposd_false_snap_and_cluster_nullspace_gate",
        "stage": "01_derive",
        "python_env": f"Python {platform.python_version()}",
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "theorem1_girth4_vs_girth6": {
            "sympy_girth4_golden_ratio_poly_residual": sympy_girth4_poly_residual,
            "tau_crit_exact_expr": str(tau_crit_exact),
            "p_crit_exact_expr": str(p_crit_exact),
            "p_crit_mpmath_50d": mp.nstr(p_crit_mp, 35),
            "p_crit_float": float(p_crit_mp),
            "max_steane_iter1_llr_formula_vs_ldpc_diff": max_llr_formula_vs_ldpc_diff,
            "steane_prior_sweep": steane_prior_sweep_records,
            "steane_serial_schedule_rescued_of_7": serial_rescued,
            "steane_minsum_true_recovery_alpha_interval": "(1/3, 1/2)",
            "steane_minsum_false_snap_alpha_interval": "[1/2, 1)",
            "hamming15_css_k": k_ham15,
            "hamming15_ms0625_hub_false_snap_wt11": ham15_hub_snap,
            "sympy_bb_spectral_trace_coeff_residual": sympy_trace_coeff_residual,
            "bb_spectral_trace_formula": "tr_Z((H_X H_X^T)^2) = 48 * ell * m + 4 * C_4^Tanner = 24 * n + 4 * C_4^Tanner",
            "max_mpmath50_fourier_vs_int_trace_diff": max_mpmath_fourier_vs_int_diff,
            "max_multiset_vs_matrix_c4_diff": max_multiset_vs_matrix_c4_diff,
            "max_css_commutativity_residual": max_css_comm_residual,
            "max_symplectic_biorthogonality_residual": max_symplectic_biorth_residual,
            "spectral_and_cycle_census": spectral_records,
            "girth6_w1_product_sum_threshold_p1_star": float(p1_bb_mp),
            "girth6_w2_shared_check_flip_threshold_p2_star": float(p2_bb_mp),
            "sympy_girth6_w1_poly_residual": sympy_w1_poly_residual,
            "sympy_girth6_w2_poly_residual": sympy_w2_poly_residual,
            "girth6_w2_minsum_2iter_alpha_upper_exact": str(alpha_upper_exact),
            "girth6_w2_minsum_2iter_alpha_upper_float": float(sp.N(alpha_upper_exact)),
            "girth6_w2_minsum_margin_at_0p625": str(margin_at_0p625),
            "girth6_bb_max_bridges_per_sat_check": bridge_audit,
            "girth6_bb_w2_minsum_2iter_recovery": w2_minsum_2iter_audit,
        },
        "theorem2_self_stress_nullspace_criterion": {
            "trials_verified": n_thm2_trials,
            "bijection_cardinality_mismatches": bijection_mismatches,
            "stacked_rank_logical_ambiguity_mismatches": logical_rank_mismatches,
            "active_row_restriction_mismatches": active_row_kernel_mismatches,
            "conjugate_xor_kernel_witness_mismatches": xor_witness_mismatches,
        },
        "theorem3_cluster_decomposition_and_cubic_bound": {
            "sympy_signed_xor_cost_residual": sympy_signed_xor_cost_residual,
            "multi_component_systems_verified": n_thm3_systems,
            "max_milp_vs_per_component_gf2_cost_diff": max_factorization_cost_diff,
            "holder_cubic_inequality_violations": holder_cubic_violations,
            "monolithic_cap_obstructions_verified": monolithic_obstruction_verified,
        },
    }

    out_path = STREAM_DIR / "01_derive.json"
    out_path.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"[01_derive] Wrote {out_path.name} in {out_data['elapsed_seconds']}s")
    print(
        f"  Thm 1: p_crit={float(p_crit_mp):.10f}, LLR diff={max_llr_formula_vs_ldpc_diff:.2e}, "
        f"Fourier diff={max_mpmath_fourier_vs_int_diff:.2e}, C4 multiset diff={max_multiset_vs_matrix_c4_diff}"
    )
    print(
        f"  Thm 2: {n_thm2_trials} trials -> bijection_err={bijection_mismatches}, "
        f"logical_rank_err={logical_rank_mismatches}, xor_err={xor_witness_mismatches}"
    )
    print(
        f"  Thm 3: {n_thm3_systems} multi-cluster systems -> MILP_vs_local_GF2_diff={max_factorization_cost_diff:.2e}, "
        f"monolithic_obstructions={monolithic_obstruction_verified}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
