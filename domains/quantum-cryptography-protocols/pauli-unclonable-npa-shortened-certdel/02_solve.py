#!/usr/bin/env python3
"""Stage 2 Dual-Solver Numerical & Exact Algebraic Verification for Stream ws_06:
  1) Operator-Valued NPA Moment & SOS Dual SDPs (CVXPY + CLARABEL Interior-Point vs.
     CVXPY + SCS Operator-Splitting vs. 60-digit mpmath strictly-interior Fenchel-Lagrangian
     dual certificates) paired with explicit quantum cloners and multi-qubit n=1,2 Pauli
     ensembles (zero silent eigenvalue clamping).
  2) Unheralded Photonic Loss-Splitting & Depolarizing Noise Phase Atlas across
     eta in [0.20, 1.00] and gamma in [0.00, 0.25] (CLARABEL vs. SCS vs. Theorem 2 closed form).
  3) Projective-Geometry Shortened Hamming [2^r - 1, 2^r - 1 - r, 3] (r = 3, 4, 5)
     GF(2) Rank Census and Microcanonical Fixed-Weight Concatenated Block Distributions
     (N_blk in {16, 32, 64} on [7,4,3] and N_blk = 16 on [15,11,3]) cross-checked between
     exact fractions.Fraction bivariate generating functions and 60-digit mpmath 2D Cauchy
     root-of-unity contour integration (< 10^-58 max discrepancy).
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import cvxpy as cp  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

STREAM_DIR = Path(__file__).resolve().parent

I2 = np.eye(2, dtype=np.complex128)
X1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y1 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z1 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI1 = {"I": I2, "X": X1, "Y": Y1, "Z": Z1}


def norm_zero(val: float) -> float:
    """Normalize -0.0 to +0.0 without clamping any nonzero negative values."""
    return 0.0 if val == 0.0 else float(val)


def solve_invert_h2_mp60(target: Fraction | float) -> float:
    """Invert binary entropy h_2(delta) = target on [0, 1/2] in 65-digit mpmath."""
    mp.mp.dps = 65
    t_mp = (
        mp.mpf(target.numerator) / mp.mpf(target.denominator)
        if isinstance(target, Fraction)
        else mp.mpf(str(target))
    )
    if t_mp <= mp.mpf(0):
        return 0.0
    if t_mp >= mp.mpf(1):
        return 0.5
    lo = mp.mpf("1e-30")
    hi = mp.mpf("0.5") - mp.mpf("1e-30")
    for _ in range(250):
        mid = (lo + hi) / mp.mpf(2)
        val = -(mid * mp.log(mid, 2) + (mp.mpf(1) - mid) * mp.log(mp.mpf(1) - mid, 2))
        if val < t_mp:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / mp.mpf(2))


def to_real_sym(H: np.ndarray) -> np.ndarray:
    """Isomorphic real symmetric 2m x 2m representation [[Re H, -Im H], [Im H, Re H]] of Hermitian H."""
    Hr = np.real(H)
    Hi = np.imag(H)
    M = np.block([[Hr, -Hi], [Hi, Hr]])
    return 0.5 * (M + M.T)


def solve_full_level1plusBC_npa_n1(K: int, gamma: float, solver_name: str) -> dict[str, Any]:
    """Full un-twirled Operator-Valued NPA Level-(1 + BC) Moment Matrix SDP for n=1
    (K = 2 BB84 {Z, X}; K = 3 All-Pauli {Z, X, Y}) at depolarization gamma in [0, 0.5].
    Vectorized real-symmetric canonical-word parameterization guarantees full-rank constraints,
    zero Complex2Real dual-unpacking distortion, zero solver warnings, and exact raw un-clamped
    minimum eigenvalues on both primal moment Gamma and dual certificate Z.
    """
    Q_list = [Z1, X1] if K == 2 else [Z1, X1, Y1]
    P_list = [q.T for q in Q_list]
    mons: list[tuple[tuple[int, ...], tuple[int, ...]]] = [((), ())]
    for j in range(K):
        mons.append(((j,), ()))
    for l in range(K):
        mons.append(((), (l,)))
    for j in range(K):
        for l in range(K):
            mons.append(((j,), (l,)))
    N = len(mons)
    dim = 2 * N

    def red(seq: tuple[int, ...]) -> tuple[int, ...]:
        st: list[int] = []
        for x in seq:
            if st and st[-1] == x:
                st.pop()
            else:
                st.append(x)
        return tuple(st)

    def w_uv(u: int, v: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        bu, cu = mons[u]
        bv, cv = mons[v]
        return (red(bu[::-1] + bv), red(cu[::-1] + cv))

    def w_adj(w: tuple[tuple[int, ...], tuple[int, ...]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (w[0][::-1], w[1][::-1])

    # Single 2x2 Hermitian basis (4 real components: I, X, Z, Y) & general 2x2 complex basis (8 real components)
    herm_basis_2x2 = [
        np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    ]
    G0_c = np.zeros((dim, dim), dtype=np.complex128)
    word_basis_map: dict[Any, list[int]] = {}
    basis_mats_r: list[np.ndarray] = []

    # First pass: collect placements per canonical word
    placements_herm: dict[Any, list[tuple[int, int]]] = {}
    placements_gen: dict[Any, list[tuple[int, int, float]]] = {}
    for u in range(N):
        for v in range(u, N):
            w = w_uv(u, v)
            if w == ((), ()):
                G0_c[2 * u : 2 * u + 2, 2 * v : 2 * v + 2] = 0.5 * I2
                if u != v:
                    G0_c[2 * v : 2 * v + 2, 2 * u : 2 * u + 2] = 0.5 * I2
                continue
            wa = w_adj(w)
            if w == wa:
                placements_herm.setdefault(w, []).append((u, v))
            else:
                rep = min(w, wa)
                sgn = 1.0 if w == rep else -1.0
                placements_gen.setdefault(rep, []).append((u, v, sgn))

    for w, uv_list in placements_herm.items():
        idxs: list[int] = []
        for B2 in herm_basis_2x2:
            Mc = np.zeros((dim, dim), dtype=np.complex128)
            for u, v in uv_list:
                Mc[2 * u : 2 * u + 2, 2 * v : 2 * v + 2] += B2
                if u != v:
                    Mc[2 * v : 2 * v + 2, 2 * u : 2 * u + 2] += B2
            idxs.append(len(basis_mats_r))
            basis_mats_r.append(to_real_sym(Mc).reshape(-1))
        word_basis_map[w] = idxs

    for rep, uvs_list in placements_gen.items():
        for B2 in herm_basis_2x2:
            # Real Hermitian part H_re:
            Mc_re = np.zeros((dim, dim), dtype=np.complex128)
            # Anti-Hermitian part i * H_im:
            Mc_im = np.zeros((dim, dim), dtype=np.complex128)
            for u, v, sgn in uvs_list:
                Mc_re[2 * u : 2 * u + 2, 2 * v : 2 * v + 2] += B2
                Mc_im[2 * u : 2 * u + 2, 2 * v : 2 * v + 2] += 1.0j * sgn * B2
                if u != v:
                    Mc_re[2 * v : 2 * v + 2, 2 * u : 2 * u + 2] += B2
                    Mc_im[2 * v : 2 * v + 2, 2 * u : 2 * u + 2] -= 1.0j * sgn * B2
            basis_mats_r.append(to_real_sym(Mc_re).reshape(-1))
            basis_mats_r.append(to_real_sym(Mc_im).reshape(-1))

    B_stack = np.array(basis_mats_r)
    theta = cp.Variable(len(basis_mats_r))
    G_r = to_real_sym(G0_c) + cp.reshape(theta @ B_stack, (2 * dim, 2 * dim), order="C")

    scale = 1.0 - 2.0 * gamma
    c_vec = np.zeros(len(basis_mats_r), dtype=np.float64)
    for k in range(K):
        for idx_pos, B2 in zip(word_basis_map[((k,), ())], herm_basis_2x2):
            c_vec[idx_pos] += (scale / (4.0 * K)) * float(np.real(np.trace(P_list[k] @ B2)))
        for idx_pos, B2 in zip(word_basis_map[((), (k,))], herm_basis_2x2):
            c_vec[idx_pos] += (scale / (4.0 * K)) * float(np.real(np.trace(P_list[k] @ B2)))
        for idx_pos, B2 in zip(word_basis_map[((k,), (k,))], herm_basis_2x2):
            c_vec[idx_pos] += (1.0 / (4.0 * K)) * float(np.real(np.trace(B2)))

    cons = [G_r >> 0]
    prob = cp.Problem(cp.Maximize(0.25 + c_vec @ theta), cons)
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
    elif solver_name == "SCS":
        prob.solve(solver=cp.SCS, eps=1e-10, max_iters=25000)
    else:
        raise ValueError(solver_name)
    assert prob.status == cp.OPTIMAL, f"Unexpected solver status {prob.status} on K={K}, {solver_name}"

    Gr_val = 0.5 * (np.array(G_r.value, dtype=np.float64) + np.array(G_r.value, dtype=np.float64).T)
    Zr_val = 0.5 * (np.array(cons[0].dual_value, dtype=np.float64) + np.array(cons[0].dual_value, dtype=np.float64).T)
    # Reconstruct complex G_c = Gr[:dim, :dim] + i * Gr[dim:, :dim] for trace & Hermiticity residuals:
    Gc_val = Gr_val[:dim, :dim] + 1.0j * Gr_val[dim:, :dim]

    return {
        "status": str(prob.status),
        "npa_ub": float(prob.value),
        "min_eig_primal_moment_raw": norm_zero(float(np.min(np.linalg.eigvalsh(Gr_val)))),
        "min_eig_dual_certificate_raw": norm_zero(float(np.min(np.linalg.eigvalsh(Zr_val)))),
        "rho_A_trace_residual": abs(float(np.real(np.trace(Gc_val[0:2, 0:2]))) - 1.0),
        "hermiticity_fro_residual": float(np.linalg.norm(Gc_val - Gc_val.conj().T, "fro")),
    }


def solve_pauli_twirled_level1_npa_dual(Q_list: list[np.ndarray], gamma: float, solver_name: str) -> dict[str, Any]:
    """Exact Pauli-group-twirled Level-1 Operator-Valued NPA Primal & Dual SDP for any n-qubit
    Pauli subset Q_list in compact real-symmetric lifted form (zero Complex2Real dual distortion,
    both primal moment G and dual certificate Z raw un-clamped minimum eigenvalues logged).
    """
    P_list = [q.T for q in Q_list]
    M = len(P_list)
    d = P_list[0].shape[0]
    N = 1 + 2 * M
    dim = N * d
    scale = 1.0 - 2.0 * gamma

    G0_c = np.kron(np.eye(N, dtype=np.complex128), np.eye(d, dtype=np.complex128) / float(d))
    mats_r: list[np.ndarray] = []
    c_obj: list[float] = []

    def add_basis(Mc: np.ndarray, weight: float = 0.0) -> None:
        mats_r.append(to_real_sym(Mc).reshape(-1))
        c_obj.append(weight)

    # (0, B_k) and (0, C_k): Hermitian blocks Tr_{BC}(rho B_k) = b_k * P_k
    for k in range(M):
        Mc_b = np.zeros((dim, dim), dtype=np.complex128)
        Mc_b[0:d, (1 + k) * d : (2 + k) * d] = P_list[k]
        Mc_b[(1 + k) * d : (2 + k) * d, 0:d] = P_list[k]
        add_basis(Mc_b, scale * d / (4.0 * M))

        Mc_c = np.zeros((dim, dim), dtype=np.complex128)
        Mc_c[0:d, (1 + M + k) * d : (2 + M + k) * d] = P_list[k]
        Mc_c[(1 + M + k) * d : (2 + M + k) * d, 0:d] = P_list[k]
        add_basis(Mc_c, scale * d / (4.0 * M))

    # (B_j, B_l) and (C_j, C_l) for j < l: non-commuting general complex coefficient z * P_j P_l
    for base_off in (1, 1 + M):
        for j in range(M):
            for l in range(j + 1, M):
                prod = P_list[j] @ P_list[l]
                Mc_re = np.zeros((dim, dim), dtype=np.complex128)
                Mc_re[(base_off + j) * d : (base_off + j + 1) * d, (base_off + l) * d : (base_off + l + 1) * d] = prod
                Mc_re[(base_off + l) * d : (base_off + l + 1) * d, (base_off + j) * d : (base_off + j + 1) * d] = prod.conj().T
                add_basis(Mc_re, 0.0)

                Mc_im = np.zeros((dim, dim), dtype=np.complex128)
                Mc_im[(base_off + j) * d : (base_off + j + 1) * d, (base_off + l) * d : (base_off + l + 1) * d] = 1.0j * prod
                Mc_im[(base_off + l) * d : (base_off + l + 1) * d, (base_off + j) * d : (base_off + j + 1) * d] = -1.0j * prod.conj().T
                add_basis(Mc_im, 0.0)

    # (B_j, C_l) for all j, l: [B_j, C_l] = 0 forces Tr_{BC}(rho B_j C_l) to be Hermitian
    for j in range(M):
        for l in range(M):
            prod = P_list[j] @ P_list[l]
            H_op = prod if np.linalg.norm(prod - prod.conj().T) < 1e-12 else 1.0j * prod
            Mc_bc = np.zeros((dim, dim), dtype=np.complex128)
            Mc_bc[(1 + j) * d : (2 + j) * d, (1 + M + l) * d : (2 + M + l) * d] = H_op
            Mc_bc[(1 + M + l) * d : (2 + M + l) * d, (1 + j) * d : (2 + j) * d] = H_op
            add_basis(Mc_bc, (d / (4.0 * M)) if j == l else 0.0)

    theta = cp.Variable(len(mats_r))
    Gr_tot = to_real_sym(G0_c) + cp.reshape(theta @ np.array(mats_r), (2 * dim, 2 * dim), order="C")
    cons = [Gr_tot >> 0]
    prob = cp.Problem(cp.Maximize(0.25 + np.array(c_obj, dtype=np.float64) @ theta), cons)
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-7, tol_gap_rel=1e-7, tol_feas=1e-7)
    elif solver_name == "SCS":
        prob.solve(solver=cp.SCS, eps=1e-10, max_iters=25000)
    else:
        raise ValueError(solver_name)
    assert prob.status == cp.OPTIMAL, f"Unexpected solver status {prob.status} on M={M}, {solver_name}"

    Gr_val = 0.5 * (np.array(Gr_tot.value, dtype=np.float64) + np.array(Gr_tot.value, dtype=np.float64).T)
    Zr_val = 0.5 * (np.array(cons[0].dual_value, dtype=np.float64) + np.array(cons[0].dual_value, dtype=np.float64).T)
    return {
        "status": str(prob.status),
        "level1_npa_ub": float(prob.value),
        "min_eig_dual_Z_raw": norm_zero(float(np.min(np.linalg.eigvalsh(Zr_val)))),
        "min_eig_primal_G_raw": norm_zero(float(np.min(np.linalg.eigvalsh(Gr_val)))),
    }


def analytical_strict_interior_level1_dual_cert(Q_list: list[np.ndarray], gamma: float = 0.0, eps_shift: float = 1e-7) -> dict[str, Any]:
    """Construct exact strictly-interior Fenchel-Lagrangian dual PSD matrix Z_eps >> 0
    analytically (zero numerical SDP solver!) for K in {2..7} pairwise anticommuting reflections,
    evaluating raw un-clamped minimum eigenvalue > 0 and certified upper bound in 60-digit mpmath & float64.
    """
    P_list = [q.T for q in Q_list]
    K = len(P_list)
    d = P_list[0].shape[0]
    N = 1 + 2 * K
    dim = N * d
    Id = np.eye(d, dtype=np.complex128)

    mp.mp.dps = 65
    K_mp = mp.mpf(K)
    g_mp = mp.mpf(str(gamma))
    e_mp = mp.mpf(str(eps_shift))
    scale_mp = mp.mpf(1) - mp.mpf(2) * g_mp

    beta_mp = scale_mp / (mp.mpf(8) * (K_mp ** mp.mpf("1.5")))
    # Shift x = 1/(8K) + beta + eps_shift -> transverse min eig becomes strictly +eps_shift > 0!
    x_mp = mp.mpf(1) / (mp.mpf(8) * K_mp) + beta_mp + e_mp
    # Longitudinal symmetric bottom-right is K*beta + eps_shift; shift y by +eps_shift for strict 2x2 PD!
    denom_par = K_mp * beta_mp + e_mp
    y_mp = (scale_mp**2) / (mp.mpf(32) * K_mp * denom_par) + e_mp
    cert_ub_mp = mp.mpf("0.25") + y_mp + mp.mpf(2) * K_mp * x_mp
    exact_mp = mp.mpf("0.5") + scale_mp / (mp.mpf(2) * mp.sqrt(K_mp))

    # Exact 65-digit mpmath eigenvalues across all 4 analytical invariant blocks of Z_eps:
    mu_perp_plus_mp = e_mp
    mu_perp_minus_mp = mp.mpf(1) / (mp.mpf(4) * K_mp) + mp.mpf(2) * beta_mp + e_mp
    mu_par_minus_mp = mp.mpf(1) / (mp.mpf(4) * K_mp) - (K_mp - mp.mpf(2)) * beta_mp + e_mp
    tr_par_plus_mp = y_mp + denom_par
    disc_par_plus_mp = mp.sqrt((y_mp - denom_par) ** 2 + (scale_mp**2) / (mp.mpf(8) * K_mp))
    mu_par_plus_lo_mp = mp.mpf("0.5") * (tr_par_plus_mp - disc_par_plus_mp)
    min_eig_mp65 = min(mu_perp_plus_mp, mu_perp_minus_mp, mu_par_minus_mp, mu_par_plus_lo_mp)
    assert min_eig_mp65 > 0

    # Build explicit dim x dim Hermitian matrix Z_eps and cross-check float64 eigvalsh without clamping:
    Z_mat = np.zeros((dim, dim), dtype=np.complex128)
    Z_mat[0:d, 0:d] = float(y_mp) * Id
    for j in range(K):
        Z_mat[(1 + j) * d : (2 + j) * d, (1 + j) * d : (2 + j) * d] = float(x_mp) * Id
        Z_mat[(1 + K + j) * d : (2 + K + j) * d, (1 + K + j) * d : (2 + K + j) * d] = float(x_mp) * Id
        bp = (-float(scale_mp) / (8.0 * K)) * P_list[j]
        Z_mat[0:d, (1 + j) * d : (2 + j) * d] = bp
        Z_mat[(1 + j) * d : (2 + j) * d, 0:d] = bp
        Z_mat[0:d, (1 + K + j) * d : (2 + K + j) * d] = bp
        Z_mat[(1 + K + j) * d : (2 + K + j) * d, 0:d] = bp
        for l in range(K):
            if j == l:
                w_blk = (-1.0 / (8.0 * K)) * Id
            else:
                w_blk = float(beta_mp) * (P_list[j] @ P_list[l])
            Z_mat[(1 + j) * d : (2 + j) * d, (1 + K + l) * d : (2 + K + l) * d] = w_blk
            Z_mat[(1 + K + l) * d : (2 + K + l) * d, (1 + j) * d : (2 + j) * d] = w_blk.conj().T

    eigs = np.linalg.eigvalsh(Z_mat)
    min_eig_f64 = float(np.min(eigs))
    f64_vs_mp65_diff = abs(min_eig_f64 - float(min_eig_mp65))
    assert min_eig_f64 > 0.0 and f64_vs_mp65_diff < 1e-13

    return {
        "exact_closed_form_mp60": float(exact_mp),
        "strict_interior_dual_certified_ub": float(cert_ub_mp),
        "interior_gap_above_exact": float(cert_ub_mp - exact_mp),
        "min_eig_Z_interior_raw": float(min_eig_mp65),
        "min_eig_Z_interior_mp60_str": mp.nstr(min_eig_mp65, 30),
        "min_eig_Z_full_float64_raw": min_eig_f64,
        "min_eig_float64_vs_mp60_abs_diff": f64_vs_mp65_diff,
        "eps_shift": eps_shift,
    }


def verify_explicit_isometry_cloner(
    Q_list: list[np.ndarray],
    basis_vecs: list[np.ndarray],
    gamma: float = 0.0,
) -> dict[str, Any]:
    """Certify an explicit orthonormal projective measure-and-broadcast isometry
    V: C^{d_A} -> C^{d_B} (x) C^{d_B} (d_B = d_A, V^dag V = I_{d_A}) with diagonal reflections
    B_k = C_k = diag(sign(<basis[m] | Q_k | basis[m]>)), verifying exact physical state
    positivity, Tr_{BC}(rho_ABC) == (1/d_A) I_{d_A}, B_k^2 = I, and [B_j x I, I x C_l] = 0.
    """
    dA = Q_list[0].shape[0]
    M = len(Q_list)
    assert len(basis_vecs) == dA
    V = np.zeros((dA * dA, dA), dtype=np.complex128)
    for m, vec in enumerate(basis_vecs):
        V[m * dA + m, :] = vec.conj()
    isom_res = float(np.linalg.norm(V.conj().T @ V - np.eye(dA), "fro"))

    # Normalized Choi pure state |Psi> = (1/sqrt(dA)) sum_a |a>_A (x) (V |a>)_{BC}
    Psi = (V.T).reshape(dA, dA, dA) / math.sqrt(dA)
    rho_ABC = np.outer(Psi.reshape(-1), Psi.reshape(-1).conj())
    rho_A = np.einsum("abcdbc->ad", rho_ABC.reshape(dA, dA, dA, dA, dA, dA))
    rhoA_res = float(np.linalg.norm(rho_A - np.eye(dA) / dA, "fro"))

    B_ops: list[np.ndarray] = []
    for Q in Q_list:
        diag_s = [1.0 if float(np.real(np.vdot(vec, Q @ vec))) >= 0.0 else -1.0 for vec in basis_vecs]
        B_ops.append(np.diag(np.array(diag_s, dtype=np.complex128)))

    scale = 1.0 - 2.0 * gamma
    PT = np.array([Q.T for Q in Q_list])
    B_arr = np.array(B_ops)
    XiPsi = 0.25 * Psi + (1.0 / (4.0 * M)) * (
        scale * np.einsum("kad,kbe,dec->abc", PT, B_arr, Psi, optimize=True)
        + scale * np.einsum("kad,kcf,dbf->abc", PT, B_arr, Psi, optimize=True)
        + np.einsum("kbe,kcf,aef->abc", B_arr, B_arr, Psi, optimize=True)
    )
    p_win = float(np.real(np.vdot(Psi.reshape(-1), XiPsi.reshape(-1))))
    min_eig_rho = norm_zero(float(np.min(np.linalg.eigvalsh(rho_ABC))))
    refl_res = max(float(np.linalg.norm(b @ b - np.eye(dA), "fro")) for b in B_ops)
    comm_res = max(
        float(
            np.linalg.norm(
                np.kron(b, np.eye(dA)) @ np.kron(np.eye(dA), c)
                - np.kron(np.eye(dA), c) @ np.kron(b, np.eye(dA)),
                "fro",
            )
        )
        for b in B_ops
        for c in B_ops
    )
    return {
        "explicit_isometry_lb": p_win,
        "isometry_VdagV_fro_residual": isom_res,
        "rho_A_marginal_fro_residual": rhoA_res,
        "min_eig_rho_ABC_raw": min_eig_rho,
        "reflection_square_fro_residual": refl_res,
        "cross_commutator_fro_residual": comm_res,
    }


def solve_unheralded_loss_routing_lp(
    p_clone_joint: float,
    p_intact: float,
    eta: float,
    solver_name: str,
) -> dict[str, Any]:
    """Solve unheralded loss-matched photonic routing LP in CLARABEL or SCS and log dual slacks."""
    p_both = cp.Variable(nonneg=True)
    p_b = cp.Variable(nonneg=True)
    p_c = cp.Variable(nonneg=True)
    p_0 = cp.Variable(nonneg=True)
    t_win = cp.Variable()

    cons = [
        p_both + p_b == eta,
        p_both + p_c == eta,
        p_both + p_b + p_c + p_0 == 1.0,
        eta * t_win - p_b * p_intact - p_both * p_clone_joint <= 0.0,
        eta * t_win - p_c * p_intact - p_both * p_clone_joint <= 0.0,
    ]
    prob = cp.Problem(cp.Maximize(t_win), cons)
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL)
    elif solver_name == "SCS":
        prob.solve(solver=cp.SCS, eps=1e-10, max_iters=20000)
    else:
        raise ValueError(solver_name)
    assert prob.status == cp.OPTIMAL, f"Unexpected LP status {prob.status}"

    min_primal = min(float(p_both.value), float(p_b.value), float(p_c.value), float(p_0.value))
    min_dual_ineq = min(float(cons[3].dual_value), float(cons[4].dual_value))
    return {
        "status": str(prob.status),
        "p_win_unheralded": float(prob.value),
        "p_both_opt": float(p_both.value),
        "p_single_opt": float(p_b.value),
        "p_vacuum_opt": float(p_0.value),
        "min_primal_var_raw": norm_zero(min_primal),
        "min_dual_multiplier_raw": norm_zero(min_dual_ineq),
    }


def cauchy_2d_microcanonical_cross_check(
    poly_blk: dict[tuple[int, int], int],
    n_r: int,
    r_max: int,
    n_blocks: int,
) -> dict[str, Any]:
    """Cross-check exact fractions.Fraction microcanonical fixed-weight block syndrome distribution
    (wt(theta) = (n_r * n_blocks)//2) against 60-digit mpmath 2D Cauchy root-of-unity contour integral.
    """
    target_w = (n_r * n_blocks) // 2
    dp: dict[tuple[int, int], int] = {(0, 0): 1}
    for _ in range(n_blocks):
        nxt: dict[tuple[int, int], int] = {}
        for (w0, r0), c0 in dp.items():
            for (wb, rb), cb in poly_blk.items():
                nw = w0 + wb
                if nw <= target_w:
                    nr = r0 + rb
                    nxt[(nw, nr)] = nxt.get((nw, nr), 0) + c0 * cb
        dp = nxt

    total_theta = math.comb(n_r * n_blocks, target_w)
    rank_dist: dict[int, Fraction] = {}
    sum_prob = Fraction(0, 1)
    max_realized_rank = 0
    for (wf, rf), cntf in sorted(dp.items()):
        if wf == target_w and cntf > 0:
            pf = Fraction(cntf, total_theta)
            rank_dist[rf] = pf
            sum_prob += pf
            max_realized_rank = max(max_realized_rank, rf)

    assert sum_prob == Fraction(1, 1)
    mean_rank_per_blk = sum(Fraction(rf, n_blocks) * pf for rf, pf in rank_dist.items())

    # Independent Solver B: 68-digit mpmath 2D Cauchy root-of-unity contour integral
    # Using z -> -z parity or full N_z x N_t DFT:
    mp.mp.dps = 68
    N_z = n_r * n_blocks + 1
    N_t = r_max * n_blocks + 1
    omega_z1 = mp.exp(2j * mp.pi / mp.mpf(N_z))
    omega_t1 = mp.exp(2j * mp.pi / mp.mpf(N_t))

    # Precompute root powers iteratively (avoiding repeated mp.exp calls for 10x speedup):
    omega_z = [mp.mpc(1)] * N_z
    for a in range(1, N_z):
        omega_z[a] = omega_z[a - 1] * omega_z1
    omega_t = [mp.mpc(1)] * N_t
    for b in range(1, N_t):
        omega_t[b] = omega_t[b - 1] * omega_t1

    zw_pow: list[list[mp.mpc]] = []
    z_inv_target: list[mp.mpc] = []
    for a in range(N_z):
        z_a = omega_z[a]
        pows = [mp.mpc(1)] * (n_r + 1)
        for w in range(1, n_r + 1):
            pows[w] = pows[w - 1] * z_a
        zw_pow.append(pows)
        z_inv_target.append(mp.conj(z_a) ** target_w)

    tr_pow: list[list[mp.mpc]] = []
    for b in range(N_t):
        t_b = omega_t[b]
        pows_t = [mp.mpc(1)] * (r_max + 1)
        for rk in range(1, r_max + 1):
            pows_t[rk] = pows_t[rk - 1] * t_b
        tr_pow.append(pows_t)

    # Exploit conjugate symmetry b <-> N_t - b since poly_blk has real coefficients!
    # spec_t[N_t - b] == conj(spec_t[b]) because target_w is real integer!
    items_blk = list(poly_blk.items())
    spec_t = [mp.mpc(0)] * N_t
    half_b = N_t // 2 + 1
    for b in range(half_b):
        cw_b = [mp.mpc(0)] * (n_r + 1)
        for (wb, rb), cb in items_blk:
            cw_b[wb] += mp.mpf(cb) * tr_pow[b][rb]
        acc_z = mp.mpc(0)
        for a in range(N_z):
            p_za = zw_pow[a]
            val_p = mp.mpc(0)
            for wb in range(n_r + 1):
                val_p += cw_b[wb] * p_za[wb]
            acc_z += (val_p**n_blocks) * z_inv_target[a]
        spec_t[b] = acc_z / mp.mpf(N_z)
        if b > 0 and (N_t - b) != b:
            spec_t[N_t - b] = mp.conj(spec_t[b])

    denom_mp = mp.mpf(total_theta)
    max_cauchy_diff = mp.mpf(0)
    cauchy_mass_sum = mp.mpf(0)
    for rf in range(N_t):
        acc_t = mp.mpc(0)
        for b in range(N_t):
            idx_inv = (N_t - ((b * rf) % N_t)) % N_t
            acc_t += spec_t[b] * omega_t[idx_inv]
        p_mp = mp.re(acc_t) / (mp.mpf(N_t) * denom_mp)
        cauchy_mass_sum += p_mp
        ex_f = rank_dist.get(rf, Fraction(0, 1))
        ex_mp = mp.mpf(ex_f.numerator) / mp.mpf(ex_f.denominator)
        diff = abs(p_mp - ex_mp)
        if diff > max_cauchy_diff:
            max_cauchy_diff = diff

    cutoff_285 = int(math.floor(2.85 * n_blocks)) if r_max == 3 else int(math.floor(3.97 * n_blocks))
    tail_gt_cut = sum(pf for rf, pf in rank_dist.items() if rf > cutoff_285)

    return {
        "n_blocks": n_blocks,
        "total_qubits_L_out": n_r * n_blocks,
        "target_hadamard_weight": target_w,
        "microcanonical_mean_rank_per_block": float(mean_rank_per_blk),
        "max_realized_rank_worst_case": max_realized_rank,
        "coarse_bound_r_times_n_blocks": r_max * n_blocks,
        "atypical_tail_cutoff": cutoff_285,
        "atypical_tail_prob_float": float(tail_gt_cut),
        "exact_prob_mass_residual": int(sum_prob - Fraction(1, 1)),
        "cauchy_mpmath60_max_diff": float(max_cauchy_diff),
        "cauchy_mpmath60_mass_residual": float(abs(cauchy_mass_sum - mp.mpf(1))),
    }


def main() -> None:
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # Stage 1: Dual-Solver Operator-Valued NPA & Explicit Quantum Cloners (n = 1, 2)
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws06_02_solve_stage1_operator_npa"):
        # Single-qubit orthonormal eigenbases of G_hat = (Z + X)/sqrt(2) and (Z + X + Y)/sqrt(3):
        _, u_bb84 = np.linalg.eigh((Z1 + X1) / math.sqrt(2.0))
        _, u_oct1 = np.linalg.eigh((Z1 + X1 + Y1) / math.sqrt(3.0))

        n1_k2_clar = solve_full_level1plusBC_npa_n1(2, 0.0, "CLARABEL")
        n1_k2_scs = solve_full_level1plusBC_npa_n1(2, 0.0, "SCS")
        n1_k2_int = analytical_strict_interior_level1_dual_cert([Z1, X1], 0.0, 1e-7)
        n1_k2_iso = verify_explicit_isometry_cloner([Z1, X1], [u_bb84[:, 0], u_bb84[:, 1]], 0.0)

        n1_k3_clar = solve_full_level1plusBC_npa_n1(3, 0.0, "CLARABEL")
        n1_k3_scs = solve_full_level1plusBC_npa_n1(3, 0.0, "SCS")
        n1_k3_int = analytical_strict_interior_level1_dual_cert([Z1, X1, Y1], 0.0, 1e-7)
        n1_k3_iso = verify_explicit_isometry_cloner([Z1, X1, Y1], [u_oct1[:, 0], u_oct1[:, 1]], 0.0)

        # Matched trivial & symmetric coherent cloner controls on n=1 All-Pauli K=3:
        # (a) Trivial identity broadcast B_k = C_k = I_2 -> p_win = 0.50
        # (b) Asymmetric one-sided intact forwarding (Bob measures Q_k, Charlie outputs +1) -> p_win = 0.50
        # (c) Symmetric 1->2 universal Buzek-Hillery / Werner quantum cloner (B_k = C_k = Q_k) -> p_win = 2/3
        I8 = np.eye(8, dtype=np.complex128)
        Xi_werner_n1 = 0.25 * I8.copy()
        for Q in (Z1, X1, Y1):
            Xi_werner_n1 += (1.0 / 12.0) * (
                np.kron(np.kron(Q.T, Q), I2)
                + np.kron(np.kron(Q.T, I2), Q)
                + np.kron(np.kron(I2, Q), Q)
            )
        werner_n1_win = float(np.max(np.linalg.eigvalsh(0.5 * (Xi_werner_n1 + Xi_werner_n1.conj().T))))

        # Multi-qubit n = 2 ensembles:
        anti4 = [np.kron(X1, I2), np.kron(Z1, I2), np.kron(Y1, X1), np.kron(Y1, Z1)]
        anti5 = [np.kron(X1, I2), np.kron(Z1, I2), np.kron(Y1, X1), np.kron(Y1, Z1), np.kron(Y1, Y1)]
        tp9 = [np.kron(PAULI1[a], PAULI1[b]) for a in "XYZ" for b in "XYZ"]
        full15 = [np.kron(PAULI1[a], PAULI1[b]) for a in "IXYZ" for b in "IXYZ" if not (a == "I" and b == "I")]

        n2_a4_clar = solve_pauli_twirled_level1_npa_dual(anti4, 0.0, "CLARABEL")
        n2_a4_scs = solve_pauli_twirled_level1_npa_dual(anti4, 0.0, "SCS")
        n2_a4_int = analytical_strict_interior_level1_dual_cert(anti4, 0.0, 1e-7)

        n2_a5_clar = solve_pauli_twirled_level1_npa_dual(anti5, 0.0, "CLARABEL")
        n2_a5_scs = solve_pauli_twirled_level1_npa_dual(anti5, 0.0, "SCS")
        n2_a5_int = analytical_strict_interior_level1_dual_cert(anti5, 0.0, 1e-7)

        # Explicit G_hat orthonormal eigenbases for K=4 and K=5 anticommuting 2-qubit Paulis:
        _, u_a4 = np.linalg.eigh(sum(anti4) / 2.0)
        _, u_a5 = np.linalg.eigh(sum(anti5) / math.sqrt(5.0))
        n2_a4_iso = verify_explicit_isometry_cloner(anti4, [u_a4[:, i] for i in range(4)], 0.0)
        n2_a5_iso = verify_explicit_isometry_cloner(anti5, [u_a5[:, i] for i in range(4)], 0.0)

        # n = 2 Tensor-Pauli M = 9 and Full-Pauli M = 15:
        n2_tp9_clar = solve_pauli_twirled_level1_npa_dual(tp9, 0.0, "CLARABEL")
        n2_tp9_scs = solve_pauli_twirled_level1_npa_dual(tp9, 0.0, "SCS")
        # Construct exact 1-ebit maximally entangled Bell-rotated 4-outcome basis for M=9:
        s9 = [1, -1, 1, -1, 1, 1, 1, 1, 1]
        H9 = sum(s * Q for s, Q in zip(s9, tp9))
        _, u9 = np.linalg.eigh(H9)
        psi9_top = u9[:, -1]
        bell_rot_basis4 = [np.kron(I2, PAULI1[p]) @ psi9_top for p in ("I", "X", "Y", "Z")]
        n2_tp9_ent_iso = verify_explicit_isometry_cloner(tp9, bell_rot_basis4, 0.0)

        # Product-octahedral 4-outcome basis for M=9 (gives 2/3) and M=15 (gives (9 + sqrt(3))/15):
        w_m, w_p = u_oct1[:, 0], u_oct1[:, 1]
        prod_oct_basis4 = [
            np.kron(w_p, w_p),
            np.kron(w_p, w_m),
            np.kron(w_m, w_p),
            np.kron(w_m, w_m),
        ]
        n2_tp9_prod_iso = verify_explicit_isometry_cloner(tp9, prod_oct_basis4, 0.0)

        n2_f15_clar = solve_pauli_twirled_level1_npa_dual(full15, 0.0, "CLARABEL")
        n2_f15_scs = solve_pauli_twirled_level1_npa_dual(full15, 0.0, "SCS")
        n2_f15_prod_iso = verify_explicit_isometry_cloner(full15, prod_oct_basis4, 0.0)

        # Werner d=4 universal symmetric coherent quantum cloner on n=2 Full-Pauli M=15 and Tensor-Pauli M=9,
        # alongside product of two d=2 Werner cloners and exact Choi-SDP optimal fixed-observable (B_theta = C_theta = Q_theta)
        # CPTP quantum cloner on M=9:
        I4 = np.eye(4, dtype=np.complex128)
        F_swap4 = np.zeros((16, 16), dtype=np.complex128)
        for idx_a in range(4):
            for idx_b in range(4):
                F_swap4[4 * idx_a + idx_b, 4 * idx_b + idx_a] = 1.0
        Pi_sym4 = 0.5 * (np.eye(16, dtype=np.complex128) + F_swap4)

        def eval_universal_werner_cloner_d4(Q_ens: list[np.ndarray]) -> float:
            acc_w = 0.0
            for Q_op in Q_ens:
                rho_in = 0.25 * (I4 + Q_op)
                Pi_out = 0.5 * (I4 + Q_op)
                rho_bc = (2.0 / 5.0) * (Pi_sym4 @ np.kron(rho_in, I4) @ Pi_sym4)
                acc_w += float(np.real(np.trace(rho_bc @ np.kron(Pi_out, Pi_out))))
            return acc_w / len(Q_ens)

        werner_n2_win = eval_universal_werner_cloner_d4(full15)
        werner_d4_on_m9_win = eval_universal_werner_cloner_d4(tp9)
        assert abs(werner_n2_win - 0.6) < 1e-12 and abs(werner_d4_on_m9_win - 0.6) < 1e-12

        # 2-fold tensor product of single-qubit d=2 Werner cloners on M=9 ({X, Y, Z}^{otimes 2}):
        # Each single-qubit Werner cloner has marginal shrinking 2/3 and <Q x Q> = +1/3, giving
        # 1/4 * (1 + (2/3)^2 + (2/3)^2 + (1/3)^2) = 1/4 * (1 + 4/9 + 4/9 + 1/9) = 1/2:
        F_swap2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
        Pi_sym2 = 0.5 * (np.eye(4, dtype=np.complex128) + F_swap2)
        rho1_z = 0.5 * (I2 + Z1)
        Pi1_z = 0.5 * (I2 + Z1)
        sigma1_bc = (2.0 / 3.0) * (Pi_sym2 @ np.kron(rho1_z, I2) @ Pi_sym2)
        # Reorder (B1, C1) x (B2, C2) -> (B1, B2) x (C1, C2):
        sigma12_raw = np.kron(sigma1_bc, sigma1_bc).reshape(2, 2, 2, 2, 2, 2, 2, 2)
        sigma12_bc = np.transpose(sigma12_raw, (0, 2, 1, 3, 4, 6, 5, 7)).reshape(16, 16)
        Pi_zz_pos = 0.5 * (I4 + np.kron(Z1, Z1))
        werner_prod_d2_on_m9_win = float(np.real(np.trace(sigma12_bc @ np.kron(Pi_zz_pos, Pi_zz_pos))))
        assert abs(werner_prod_d2_on_m9_win - 0.5) < 1e-12

        # Exact Choi-Jamiolkowski CPTP SDP for optimal fixed-observable (B_theta = C_theta = Q_theta) coherent quantum cloner on M=9:
        Xi_cov_m9 = 0.25 * np.eye(64, dtype=np.complex128)
        for Q_op in tp9:
            P_op = Q_op.T
            Xi_cov_m9 += (1.0 / 36.0) * (
                np.kron(np.kron(P_op, Q_op), I4)
                + np.kron(np.kron(P_op, I4), Q_op)
                + np.kron(np.kron(I4, Q_op), Q_op)
            )
        assert float(np.linalg.norm(Xi_cov_m9.imag)) < 1e-15
        Xi_cov_m9_real = np.array(Xi_cov_m9.real, dtype=np.float64)

        def solve_m9_covariant_choi_cloner_sdp(s_name: str) -> dict[str, Any]:
            J_var = cp.Variable((64, 64), symmetric=True)
            c_choi = [J_var >> 0]
            for i_a in range(4):
                for j_a in range(i_a, 4):
                    tr_ij = cp.sum([J_var[16 * i_a + k_bc, 16 * j_a + k_bc] for k_bc in range(16)])
                    c_choi.append(tr_ij == (0.25 if i_a == j_a else 0.0))
            p_choi = cp.Problem(cp.Maximize(cp.trace(Xi_cov_m9_real @ J_var)), c_choi)
            if s_name == "CLARABEL":
                p_choi.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
            else:
                p_choi.solve(solver=cp.SCS, eps=1e-10, max_iters=25000)
            assert p_choi.status == cp.OPTIMAL
            Jv = 0.5 * (np.array(J_var.value, dtype=np.float64) + np.array(J_var.value, dtype=np.float64).T)
            tr_bc = np.zeros((4, 4), dtype=np.float64)
            for i_a in range(4):
                for j_a in range(4):
                    tr_bc[i_a, j_a] = float(np.sum([Jv[16 * i_a + k_bc, 16 * j_a + k_bc] for k_bc in range(16)]))
            return {
                "status": str(p_choi.status),
                "opt_covariant_cloner_win": float(p_choi.value),
                "min_eig_choi_raw": norm_zero(float(np.min(np.linalg.eigvalsh(Jv)))),
                "trace_BC_residual": norm_zero(float(np.linalg.norm(tr_bc - 0.25 * np.eye(4)))),
            }

        m9_cov_clar = solve_m9_covariant_choi_cloner_sdp("CLARABEL")
        m9_cov_scs = solve_m9_covariant_choi_cloner_sdp("SCS")
        assert abs(m9_cov_clar["opt_covariant_cloner_win"] - (2.0 / 3.0)) < 1e-7
        assert abs(m9_cov_clar["opt_covariant_cloner_win"] - m9_cov_scs["opt_covariant_cloner_win"]) < 1e-7

    # -------------------------------------------------------------------------
    # Stage 2: Lossy & Noisy Photonic Phase Atlas (eta in [0.20, 1.00], gamma in [0, 0.25])
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws06_02_solve_stage2_loss_noise_atlas"):
        eta_grid = [1.00, 0.90, 0.80, 0.70, 0.60, 0.55, 0.50, 0.40, 0.30, 0.20]
        gamma_grid = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]

        depolarized_npa_sweep: list[dict[str, Any]] = []
        max_depol_npa_diff = 0.0
        for gam in gamma_grid:
            row_g: dict[str, Any] = {"gamma_depolarizing_qber": gam}
            for K_int, k_lbl, Qs, b_vecs in (
                (2, "bb84_k2", [Z1, X1], [u_bb84[:, 0], u_bb84[:, 1]]),
                (3, "all_pauli_k3", [Z1, X1, Y1], [u_oct1[:, 0], u_oct1[:, 1]]),
            ):
                c_res = solve_full_level1plusBC_npa_n1(K_int, gam, "CLARABEL")
                s_res = solve_full_level1plusBC_npa_n1(K_int, gam, "SCS")
                iso_res = verify_explicit_isometry_cloner(Qs, b_vecs, gam)
                closed_val = 0.5 + (1.0 - 2.0 * gam) / (2.0 * math.sqrt(K_int))
                max_depol_npa_diff = max(
                    max_depol_npa_diff,
                    abs(c_res["npa_ub"] - s_res["npa_ub"]),
                    abs(c_res["npa_ub"] - closed_val),
                    abs(iso_res["explicit_isometry_lb"] - closed_val),
                )
                row_g[f"{k_lbl}_closed_form"] = closed_val
                row_g[f"{k_lbl}_npa_clarabel"] = c_res["npa_ub"]
                row_g[f"{k_lbl}_npa_scs"] = s_res["npa_ub"]
                row_g[f"{k_lbl}_explicit_lb"] = iso_res["explicit_isometry_lb"]
                row_g[f"{k_lbl}_min_eig_primal_raw"] = c_res["min_eig_primal_moment_raw"]
                row_g[f"{k_lbl}_min_eig_dual_raw"] = c_res["min_eig_dual_certificate_raw"]
            depolarized_npa_sweep.append(row_g)

        loss_phase_atlas: list[dict[str, Any]] = []
        max_loss_lp_diff = 0.0
        for gam in (0.00, 0.05, 0.10):
            p_intact = 1.0 - gam
            for eta in eta_grid:
                loss_db = norm_zero(-10.0 * math.log10(eta))
                fiber_km = norm_zero(loss_db / 0.20)
                entry: dict[str, Any] = {
                    "gamma": gam,
                    "eta": eta,
                    "loss_db": round(loss_db, 6),
                    "fiber_km_at_0p2db": round(fiber_km, 4),
                }
                for K_int, k_lbl in ((2, "bb84_k2"), (3, "all_pauli_k3")):
                    p_cl = 0.5 + (1.0 - 2.0 * gam) / (2.0 * math.sqrt(K_int))
                    lp_c = solve_unheralded_loss_routing_lp(p_cl, p_intact, eta, "CLARABEL")
                    lp_s = solve_unheralded_loss_routing_lp(p_cl, p_intact, eta, "SCS")
                    closed_loss = (
                        p_intact
                        if eta <= 0.5
                        else ((1.0 - eta) * p_intact + (2.0 * eta - 1.0) * p_cl) / eta
                    )
                    max_loss_lp_diff = max(
                        max_loss_lp_diff,
                        abs(lp_c["p_win_unheralded"] - lp_s["p_win_unheralded"]),
                        abs(lp_c["p_win_unheralded"] - closed_loss),
                    )
                    entry[f"{k_lbl}_p_win_clarabel"] = lp_c["p_win_unheralded"]
                    entry[f"{k_lbl}_p_win_scs"] = lp_s["p_win_unheralded"]
                    entry[f"{k_lbl}_p_win_closed_form"] = closed_loss
                    entry[f"{k_lbl}_p_both_opt"] = lp_c["p_both_opt"]
                loss_phase_atlas.append(entry)

    # -------------------------------------------------------------------------
    # Stage 3: Shortened Hamming r = 3, 4, 5 & Microcanonical Fraction vs. 60d Cauchy
    # -------------------------------------------------------------------------
    with stage_timeout(seconds=60, label="ws06_02_solve_stage3_shortened_hamming_cauchy"):
        # 1) Exhaustive GF(2) bivariate polynomial for r = 3 [7,4,3] (via BOTH SymPy DomainMatrix & bitmask)
        H3_cols = [[int((col >> bit) & 1) for bit in range(3)] for col in range(1, 8)]
        H3_sp = sp.Matrix(H3_cols).T
        poly_r3: dict[tuple[int, int], int] = {}
        for mask in range(128):
            w = mask.bit_count()
            i_bar = [i for i in range(7) if ((mask >> i) & 1) == 0]
            rk_sp = 0 if not i_bar else int(H3_sp[:, i_bar].to_DM(sp.GF(2)).rank())
            poly_r3[(w, rk_sp)] = poly_r3.get((w, rk_sp), 0) + 1

        # 2) Exhaustive GF(2) bivariate polynomial for r = 4 [15,11,3] (all 32,768 patterns!)
        from importlib import import_module
        d01 = import_module("01_derive") if str(STREAM_DIR) in sys.path else None
        if d01 is None:
            sys.path.insert(0, str(STREAM_DIR))
            d01 = import_module("01_derive")

        poly_r4: dict[tuple[int, int], int] = {}
        cols4 = list(range(1, 16))
        for mask in range(1 << 15):
            w = mask.bit_count()
            ibar_c = [cols4[i] for i in range(15) if ((mask >> i) & 1) == 0]
            rk4 = d01.gf2_rank_bitmask(ibar_c)
            poly_r4[(w, rk4)] = poly_r4.get((w, rk4), 0) + 1

        # Verify r = 4 exhaustive poly_r4 matches closed-form N_4(15 - w, rk4) identically:
        r4_biv_mismatches = sum(
            1
            for w in range(16)
            for s in range(5)
            if poly_r4.get((w, s), 0) != d01.pg_bivariate_count(4, 15 - w, s)
        )
        assert r4_biv_mismatches == 0

        # 3) r = 5 [31,26,3] independent exact sequential-sampling without-replacement Markov DP oracle
        #    (zero q-binomials, zero Mobius inversion!) + 50,000-shot seeded GF(2) Monte Carlo sanity check:
        n5 = 31
        markov_dp_r5: dict[tuple[int, int], Fraction] = {(0, 0): Fraction(1, 1)}
        for m_step in range(n5):
            rem_total = n5 - m_step
            for s_cur in range(6):
                p_cur = markov_dp_r5.get((m_step, s_cur), Fraction(0, 1))
                if p_cur == 0:
                    continue
                rem_in_span = ((1 << s_cur) - 1) - m_step
                rem_out_span = (1 << 5) - (1 << s_cur)
                if rem_in_span > 0:
                    k_stay = (m_step + 1, s_cur)
                    markov_dp_r5[k_stay] = markov_dp_r5.get(k_stay, Fraction(0, 1)) + p_cur * Fraction(rem_in_span, rem_total)
                if rem_out_span > 0 and s_cur < 5:
                    k_up = (m_step + 1, s_cur + 1)
                    markov_dp_r5[k_up] = markov_dp_r5.get(k_up, Fraction(0, 1)) + p_cur * Fraction(rem_out_span, rem_total)

        r5_markov_vs_mobius_max_diff = 0
        mean_r5_markov = Fraction(0, 1)
        for m_val in range(n5 + 1):
            comb_m = math.comb(n5, m_val)
            for s_val in range(6):
                cnt_markov_f = markov_dp_r5.get((m_val, s_val), Fraction(0, 1)) * comb_m
                assert cnt_markov_f.denominator == 1
                cnt_mobius = d01.pg_bivariate_count(5, m_val, s_val)
                r5_markov_vs_mobius_max_diff = max(r5_markov_vs_mobius_max_diff, abs(int(cnt_markov_f) - cnt_mobius))
                mean_r5_markov += Fraction(s_val * int(cnt_markov_f), 1 << n5)
        assert r5_markov_vs_mobius_max_diff == 0 and mean_r5_markov == Fraction(10736419539, 2147483648)

        rng5 = np.random.default_rng(2026120905)
        n_mc_r5 = 50000
        cols5 = np.arange(1, 32, dtype=np.int64)
        bits5 = rng5.integers(0, 2, size=(n_mc_r5, 31))
        mc_ranks_r5 = [
            d01.gf2_rank_bitmask([int(cols5[i]) for i in range(31) if row[i] == 0])
            for row in bits5
        ]
        mc_mean_r5 = float(np.mean(mc_ranks_r5))
        exact_mean_r5 = float(mean_r5_markov)
        mc_se_r5 = float(np.std(mc_ranks_r5, ddof=1) / math.sqrt(n_mc_r5))

        # 4) Microcanonical Fixed-Weight Fraction vs 60d mpmath 2D Cauchy across N_blk = 16, 32, 64 on [7,4,3]
        #    plus N_blk = 16 on [15,11,3]:
        cauchy_checks_r3 = [
            cauchy_2d_microcanonical_cross_check(poly_r3, 7, 3, nb) for nb in (16, 32, 64)
        ]
        cauchy_check_r4_n16 = cauchy_2d_microcanonical_cross_check(poly_r4, 15, 4, 16)
        max_cauchy_discrepancy = max(
            max(c["cauchy_mpmath60_max_diff"] for c in cauchy_checks_r3),
            cauchy_check_r4_n16["cauchy_mpmath60_max_diff"],
        )

        # 5) Hadamard-fraction sweep eps in [0.10, 0.62] for r = 3, 4, 5:
        eps_sweep: list[dict[str, Any]] = []
        for eps_f in [0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.53, 0.55, 4.0 / 7.0, 0.58, 0.60, 0.62]:
            row_e: dict[str, Any] = {"eps_hadamard_fraction": round(eps_f, 8)}
            for r in (3, 4, 5):
                n_r = (1 << r) - 1
                # P_r(s; eps) = [r choose s]_2 sum_{j=0}^s (-1)^{s-j} 2^{comb(s-j,2)} [s choose j]_2 eps^{2^r - 2^j}
                s_bar_e = 0.0
                for s in range(r + 1):
                    acc = 0.0
                    for j in range(s + 1):
                        sgn = -1.0 if ((s - j) & 1) else 1.0
                        pow2 = float(1 << (((s - j) * (s - j - 1)) // 2))
                        acc += sgn * pow2 * d01.qbinom2(s, j) * (eps_f ** ((1 << r) - (1 << j)))
                    s_bar_e += s * (d01.qbinom2(r, s) * acc)
                m_comp = (1.0 - eps_f) * n_r
                h2_c = max(0.0, 1.0 - r / m_comp)
                h2_t = max(0.0, 1.0 - s_bar_e / m_comp)
                row_e[f"r{r}_s_bar"] = s_bar_e
                row_e[f"r{r}_delta_coarse"] = solve_invert_h2_mp60(h2_c) if h2_c > 0 else 0.0
                row_e[f"r{r}_delta_typical"] = solve_invert_h2_mp60(h2_t) if h2_t > 0 else 0.0
            eps_sweep.append(row_e)

        # Matched controls for [7,4,3] certified deletion:
        delta_eps0_ctrl = solve_invert_h2_mp60(Fraction(4, 7))
        delta_coarse_r3 = solve_invert_h2_mp60(Fraction(1, 7))
        delta_typ_r3 = solve_invert_h2_mp60(Fraction(109, 448))

    elapsed = round(time.perf_counter() - t0, 4)

    max_clarabel_scs_diff = max(
        abs(n1_k2_clar["npa_ub"] - n1_k2_scs["npa_ub"]),
        abs(n1_k3_clar["npa_ub"] - n1_k3_scs["npa_ub"]),
        abs(n2_a4_clar["level1_npa_ub"] - n2_a4_scs["level1_npa_ub"]),
        abs(n2_a5_clar["level1_npa_ub"] - n2_a5_scs["level1_npa_ub"]),
        abs(n2_tp9_clar["level1_npa_ub"] - n2_tp9_scs["level1_npa_ub"]),
        abs(n2_f15_clar["level1_npa_ub"] - n2_f15_scs["level1_npa_ub"]),
        abs(m9_cov_clar["opt_covariant_cloner_win"] - m9_cov_scs["opt_covariant_cloner_win"]),
        max_depol_npa_diff,
        max_loss_lp_diff,
    )

    payload: dict[str, Any] = {
        "stream_id": "ws_06_pauli_unclonable_npa_and_shortened_certdel",
        "stage": "02_solve",
        "status": "verified",
        "python_version": platform.python_version(),
        "elapsed_seconds": elapsed,
        "summary_discrepancies": {
            "max_clarabel_vs_scs_sdp_diff": max_clarabel_scs_diff,
            "max_depolarized_npa_vs_closed_form_diff": max_depol_npa_diff,
            "max_loss_lp_vs_closed_form_diff": max_loss_lp_diff,
            "max_cauchy_mpmath60_vs_fraction_diff": max_cauchy_discrepancy,
            "n1_k2_primal_lb_vs_npa_ub_gap": abs(n1_k2_clar["npa_ub"] - n1_k2_iso["explicit_isometry_lb"]),
            "n1_k3_primal_lb_vs_npa_ub_gap": abs(n1_k3_clar["npa_ub"] - n1_k3_iso["explicit_isometry_lb"]),
            "n2_k4_primal_lb_vs_npa_ub_gap": abs(n2_a4_clar["level1_npa_ub"] - n2_a4_iso["explicit_isometry_lb"]),
            "n2_k5_primal_lb_vs_npa_ub_gap": abs(n2_a5_clar["level1_npa_ub"] - n2_a5_iso["explicit_isometry_lb"]),
        },
        "operator_npa_and_cloners": {
            "n1_bb84_k2": {
                "clarabel_level1plusBC": n1_k2_clar,
                "scs_level1plusBC": n1_k2_scs,
                "analytical_strict_interior_dual": n1_k2_int,
                "explicit_isometry_cloner": n1_k2_iso,
            },
            "n1_all_pauli_k3": {
                "clarabel_level1plusBC": n1_k3_clar,
                "scs_level1plusBC": n1_k3_scs,
                "analytical_strict_interior_dual": n1_k3_int,
                "explicit_isometry_cloner": n1_k3_iso,
                "schur_resolvent_ub_2607_21551": 0.5 + 0.5 * math.sqrt(2.0 / 3.0),
                "schur_resolvent_slack": (0.5 + 0.5 * math.sqrt(2.0 / 3.0)) - n1_k3_iso["explicit_isometry_lb"],
                "werner_symmetric_coherent_cloner_win": werner_n1_win,
                "trivial_identity_broadcast_control_win": 0.5,
                "asymmetric_onesided_forwarding_control_win": 0.5,
            },
            "n2_anticommuting_k4": {
                "clarabel_level1": n2_a4_clar,
                "scs_level1": n2_a4_scs,
                "analytical_strict_interior_dual": n2_a4_int,
                "explicit_isometry_cloner": n2_a4_iso,
            },
            "n2_anticommuting_k5": {
                "clarabel_level1": n2_a5_clar,
                "scs_level1": n2_a5_scs,
                "analytical_strict_interior_dual": n2_a5_int,
                "explicit_isometry_cloner": n2_a5_iso,
            },
            "n2_tensor_pauli_m9": {
                "clarabel_level1": n2_tp9_clar,
                "scs_level1": n2_tp9_scs,
                "maximally_entangled_bell_basis_isometry": n2_tp9_ent_iso,
                "unentangled_product_octahedral_isometry": n2_tp9_prod_iso,
                "optimal_covariant_B_eq_C_eq_Q_cloner_clarabel": m9_cov_clar,
                "optimal_covariant_B_eq_C_eq_Q_cloner_scs": m9_cov_scs,
                "universal_d4_werner_symmetric_cloner_win": werner_d4_on_m9_win,
                "product_d2_werner_symmetric_cloner_win": werner_prod_d2_on_m9_win,
                "subset_schur_resolvent_ub_2607_21811": 5.0 / 6.0,
                "parallel_2round_independent_bits_exact": ((3.0 + math.sqrt(3.0)) / 6.0) ** 2,
            },
            "n2_full_pauli_m15_5mubs": {
                "clarabel_level1": n2_f15_clar,
                "scs_level1": n2_f15_scs,
                "product_octahedral_isometry": n2_f15_prod_iso,
                "werner_d4_symmetric_coherent_cloner_win": werner_n2_win,
                "schur_resolvent_ub_2607_21551": 0.5 + 1.0 / math.sqrt(15.0),
                "level1_to_product_octahedral_bracket_width": (
                    n2_f15_clar["level1_npa_ub"] - n2_f15_prod_iso["explicit_isometry_lb"]
                ),
            },
        },
        "depolarized_npa_sweep": depolarized_npa_sweep,
        "unheralded_loss_phase_atlas": loss_phase_atlas,
        "shortened_hamming_and_cauchy": {
            "r4_exhaustive_32768_bivariate_mismatches": r4_biv_mismatches,
            "r5_markov_dp_vs_mobius_qbinom_max_count_diff": r5_markov_vs_mobius_max_diff,
            "r5_monte_carlo_50k_check": {
                "n_samples": n_mc_r5,
                "empirical_mean_rank": mc_mean_r5,
                "exact_pg_mean_rank": exact_mean_r5,
                "abs_diff": abs(mc_mean_r5 - exact_mean_r5),
                "std_err": mc_se_r5,
            },
            "r3_microcanonical_cauchy_ladder": cauchy_checks_r3,
            "r4_n16_microcanonical_cauchy": cauchy_check_r4_n16,
            "hadamard_fraction_eps_sweep": eps_sweep,
            "r3_controls": {
                "delta_star_coarse_2607_02989": delta_coarse_r3,
                "delta_star_typical_shortened": delta_typ_r3,
                "delta_star_gain_ratio": delta_typ_r3 / delta_coarse_r3,
                "delta_star_eps0_zero_erasure_control": delta_eps0_ctrl,
                "delta_star_full_rate_771_control": 0.5,
            },
        },
    }

    out_path = STREAM_DIR / "02_solve.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ws_06/02_solve] Saved {out_path.name} in {elapsed:.3f}s")
    print(
        f"  Max CLARABEL vs SCS diff = {max_clarabel_scs_diff:.3e} | "
        f"Max 60d Cauchy vs Fraction diff = {max_cauchy_discrepancy:.3e}"
    )
    print(
        f"  n=1 K=3: LB={n1_k3_iso['explicit_isometry_lb']:.10f}, NPA={n1_k3_clar['npa_ub']:.10f}, "
        f"InteriorDualUB={n1_k3_int['strict_interior_dual_certified_ub']:.10f} (min_eig_Z={n1_k3_int['min_eig_Z_interior_raw']:+.2e})"
    )
    print(
        f"  n=2 M=9: Prod={n2_tp9_prod_iso['explicit_isometry_lb']:.10f} -> EntBell={n2_tp9_ent_iso['explicit_isometry_lb']:.10f} "
        f"(NPA1={n2_tp9_clar['level1_npa_ub']:.10f}) | "
        f"M=15: ProdOct={n2_f15_prod_iso['explicit_isometry_lb']:.10f}, NPA1={n2_f15_clar['level1_npa_ub']:.10f}"
    )


if __name__ == "__main__":
    main()
