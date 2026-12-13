#!/usr/bin/env python3
"""Stage 2: Multi-Protocol Un-Clamped Dual-Solver Verification Suite
for ws_05_qkd_exposing_cone_shunted_dual_and_meat.

Cross-checks 9-node right-pinned Gauss-Radau CLARABEL vs. SCS SDPs,
50-digit mpmath Frank-Wolfe primal upper bounds, and Exposing-Cone
Boundary-Shunted Fenchel-Lagrangian Dual certificates (zero silent
eigenvalue clamping; raw min_eig, Euler, trace, and Hermiticity residuals
logged throughout) across three protocols plus the full (N, l_c) MEAT grid:
  1. pmBB84 with coherent Trojan/modulator bypass (d = 8, embedded d' = 8..128)
  2. Asymmetric Leaky-Receiver & Detector-Mismatched BB84 (d = 12, d' = 12..32)
  3. 4-State QPSK DM-CV-QKD on truncated Fock spaces (Nc in {8, 10, 12},
     d' = 4*(Nc+1) in {36, 44, 52}, d_G in {144, 176, 208}) + Nc=2 GR check
  4. Correlated-Source L-Stream MEAT finite-key phase grid (N in [1e5, 1e10],
     l_c in [0, 500], fiber distances L_km in {0, 25, 50}).
"""

from __future__ import annotations

import json
import math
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

import cvxpy as cp  # noqa: E402
import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import factorial, gamma as gamma_fn  # noqa: E402
import sympy as sp  # noqa: E402


def norm_zero(val: float) -> float:
    """Normalize -0.0 to +0.0 without clamping any nonzero negative numbers."""
    return 0.0 if val == 0.0 else float(val)


def binary_entropy_mp(q: mp.mpf) -> mp.mpf:
    mp.mp.dps = 50
    if q <= 0 or q >= 1:
        return mp.mpf("0")
    return -(q * mp.log(q, 2) + (1 - q) * mp.log(1 - q, 2))


def gauss_radau_right_endpoint(m: int = 9) -> tuple[list[float], list[float]]:
    """Exact m-node Gauss-Radau quadrature on [0, 1] pinned at right endpoint s_{m-1} = 1."""
    mp.mp.dps = 55
    n_int = m - 1
    if n_int == 0:
        return [1.0], [1.0]
    u_sym = sp.Symbol("u")
    roots_sp = [
        str(r.evalf(70))
        for r in sp.Poly(sp.jacobi(n_int, 0, 1, u_sym), u_sym, domain="QQ").all_roots()
    ]
    mp.mp.dps = 65
    interior_s = sorted((mp.mpf(s_str) + mp.mpf(1)) / mp.mpf(2) for s_str in roots_sp)
    t_nodes = [mp.mpf(0)] + interior_s
    V_mat = mp.matrix(m, m)
    rhs = mp.matrix(m, 1)
    for p in range(m):
        rhs[p, 0] = mp.mpf(1) / mp.mpf(p + 1)
        for k in range(m):
            V_mat[p, k] = t_nodes[k] ** p
    w_vec = mp.lu_solve(V_mat, rhs)
    weights_mp = [w_vec[k, 0] for k in range(m)]
    mom_err = abs(
        sum(weights_mp[k] * (t_nodes[k] ** (2 * m - 2)) for k in range(m))
        - mp.mpf(1) / mp.mpf(2 * m - 1)
    )
    if mom_err > mp.mpf("1e-48"):
        raise RuntimeError(f"Gauss-Radau 55-digit moment check failed: err={float(mom_err)}")
    s_nodes = [float(1 - t) for t in reversed(t_nodes)]
    s_weights = [float(w) for w in reversed(weights_mp)]
    return s_nodes, s_weights


def mpmath_matrix_log2_hermitian(H: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact 50-digit mpmath spectral log2(H) for strictly PD Hermitian H; zero silent clamping."""
    mp.mp.dps = 50
    n = H.shape[0]
    H_sym = 0.5 * (H + H.conj().T)
    M_mp = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            val = H_sym[i, j]
            M_mp[i, j] = mp.mpc(repr(float(np.real(val))), repr(float(np.imag(val))))
    evals, evecs = mp.eighe(M_mp)
    min_ev = float(evals[0])
    if evals[0] <= 0:
        raise ValueError(f"Matrix is not strictly PD in mpmath log2: min_eig={min_ev}")
    ln2 = mp.log(mp.mpf("2"))
    log_ev = [mp.log(ev) / ln2 for ev in evals]
    L_mp = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            acc = mp.mpc("0")
            for k in range(n):
                acc += evecs[i, k] * log_ev[k] * mp.conj(evecs[j, k])
            L_mp[i, j] = acc
    out = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        for j in range(n):
            c = L_mp[i, j]
            out[i, j] = complex(float(mp.re(c)), float(mp.im(c)))
    return 0.5 * (out + out.conj().T), min_ev


def mpmath_min_eig(H: np.ndarray) -> float:
    """Raw 50-digit minimum eigenvalue without clamping."""
    mp.mp.dps = 50
    n = H.shape[0]
    H_sym = 0.5 * (H + H.conj().T)
    M_mp = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            val = H_sym[i, j]
            M_mp[i, j] = mp.mpc(repr(float(np.real(val))), repr(float(np.imag(val))))
    evals, _ = mp.eighe(M_mp)
    return norm_zero(float(evals[0]))


def apply_G(rho: np.ndarray, G_kraus: list[np.ndarray]) -> np.ndarray:
    d_out = G_kraus[0].shape[0]
    out = np.zeros((d_out, d_out), dtype=np.complex128)
    for K in G_kraus:
        out += K @ rho @ K.conj().T
    return 0.5 * (out + out.conj().T)


def apply_G_adj(X: np.ndarray, G_kraus: list[np.ndarray]) -> np.ndarray:
    d_in = G_kraus[0].shape[1]
    out = np.zeros((d_in, d_in), dtype=np.complex128)
    for K in G_kraus:
        out += K.conj().T @ X @ K
    return 0.5 * (out + out.conj().T)


def apply_Z(X: np.ndarray, pinch_projs: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(X)
    for P in pinch_projs:
        out += P @ X @ P
    return 0.5 * (out + out.conj().T)


def mpmath_exact_relent_bits(rho: np.ndarray, G_kraus: list[np.ndarray], pinch_projs: list[np.ndarray]) -> float:
    """50-digit D(G(rho) || Z(G(rho))) in bits using H(Z(G(rho))) - H(G(rho))."""
    mp.mp.dps = 50
    A = apply_G(rho, G_kraus)
    B = apply_Z(A, pinch_projs)

    def vn_mp(X: np.ndarray) -> mp.mpf:
        n = X.shape[0]
        X_s = 0.5 * (X + X.conj().T)
        M = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                M[i, j] = mp.mpc(repr(float(np.real(X_s[i, j]))), repr(float(np.imag(X_s[i, j]))))
        evs, _ = mp.eighe(M)
        ln2 = mp.log(mp.mpf("2"))
        s = mp.mpf("0")
        for ev in evs:
            if ev > mp.mpf("1e-35"):
                s -= ev * (mp.log(ev) / ln2)
        return s

    return float(vn_mp(B) - vn_mp(A))


# ---------------------------------------------------------------------------
# Generic Gauss-Radau SDP, Strict Primal Polish & Shunted Dual Certifier
# ---------------------------------------------------------------------------
def solve_gauss_radau_sdp(
    dim_rho: int,
    constraints_ops: list[np.ndarray],
    constraints_rhs: list[float],
    G_kraus: list[np.ndarray],
    pinch_projs: list[np.ndarray],
    solver_name: str,
    m_nodes: int = 9,
    V_face: np.ndarray | None = None,
) -> dict[str, Any]:
    s_nodes, s_weights = gauss_radau_right_endpoint(m_nodes)
    ln2 = math.log(2.0)
    dim_G = G_kraus[0].shape[0]

    if V_face is not None:
        r_dim = V_face.shape[1]
        R_var = cp.Variable((r_dim, r_dim), hermitian=True)
        rho_expr = V_face @ R_var @ V_face.conj().T
    else:
        R_var = cp.Variable((dim_rho, dim_rho), hermitian=True)
        rho_expr = R_var

    A_lin = sum(K @ rho_expr @ K.conj().T for K in G_kraus)
    B_lin = sum(P @ A_lin @ P for P in pinch_projs)

    cons = [R_var >> 0]
    for op, rhs in zip(constraints_ops, constraints_rhs):
        if V_face is not None:
            op_red = 0.5 * (V_face.conj().T @ op @ V_face + (V_face.conj().T @ op @ V_face).conj().T)
            if np.linalg.norm(op_red, "fro") < 1e-13 and abs(rhs) < 1e-13:
                continue
            cons.append(cp.real(cp.trace(op_red @ R_var)) == rhs)
        else:
            cons.append(cp.real(cp.trace(op @ R_var)) == rhs)

    obj_terms = []
    for s_k, w_k in zip(s_nodes[:-1], s_weights[:-1]):
        T_k = cp.Variable((dim_G, dim_G), hermitian=True)
        D_k = (1.0 - s_k) * B_lin + s_k * A_lin
        cons.append(cp.bmat([[T_k, A_lin], [A_lin, D_k]]) >> 0)
        coeff = w_k / ((1.0 - s_k) * ln2)
        obj_terms.append(coeff * cp.real(cp.trace(T_k - A_lin)))

    prob = cp.Problem(cp.Minimize(cp.sum(obj_terms)), cons)
    tol_cl = 1e-11 if dim_rho <= 8 else 1e-9
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol_cl, tol_gap_rel=tol_cl, tol_feas=tol_cl)
    elif solver_name == "SCS":
        prob.solve(solver=cp.SCS, eps=1e-9, max_iters=25000)
    else:
        raise ValueError(f"Unsupported solver {solver_name}")

    R_val = np.array(R_var.value, dtype=np.complex128)
    rho_val = V_face @ R_val @ V_face.conj().T if V_face is not None else R_val
    eigs_R = np.linalg.eigvalsh(0.5 * (R_val + R_val.conj().T))
    eigs_rho = np.linalg.eigvalsh(0.5 * (rho_val + rho_val.conj().T))
    eq_res = max(
        abs(float(np.real(np.trace(op @ rho_val))) - rhs)
        for op, rhs in zip(constraints_ops, constraints_rhs)
    )
    return {
        "status": prob.status,
        "gr_obj_bits": float(prob.value),
        "rho": rho_val,
        "R": R_val,
        "min_eig_R_raw": norm_zero(float(np.min(eigs_R))),
        "min_eig_rho_raw": norm_zero(float(np.min(eigs_rho))),
        "trace_residual": abs(float(np.real(np.trace(rho_val))) - 1.0),
        "hermiticity_fro_residual": float(np.linalg.norm(rho_val - rho_val.conj().T, "fro")),
        "max_constraint_residual": float(eq_res),
    }


def solve_kossmann_schwonnek_sdp(
    dim_rho: int,
    constraints_ops: list[np.ndarray],
    constraints_rhs: list[float],
    G_kraus: list[np.ndarray],
    pinch_projs: list[np.ndarray],
    solver_name: str,
    eps_grid: float = 5e-4,
) -> dict[str, Any]:
    """Kossmann-Schwonnek (arXiv:2404.17016 Prop. 1 / Cor. 2) SDP lower bound on
    non-commuting Umegaki relative entropy D(G(rho) || Z(G(rho))) in bits.
    Uses Hayashi's pinching inequality lambda_max = len(pinch_projs) and
    recursive grid t_k = t_{k-1} + sqrt(8 * eps_grid * t_{k-1}).
    """
    lam_max = float(len(pinch_projs))
    t_grid = [eps_grid]
    while t_grid[-1] < lam_max:
        nxt = t_grid[-1] + math.sqrt(8.0 * eps_grid * t_grid[-1])
        t_grid.append(min(nxt, lam_max))

    dim_G = G_kraus[0].shape[0]
    rho_var = cp.Variable((dim_rho, dim_rho), hermitian=True)
    A_lin = sum(K @ rho_var @ K.conj().T for K in G_kraus)
    B_lin = sum(P @ A_lin @ P for P in pinch_projs)

    cons = [rho_var >> 0] + [
        cp.real(cp.trace(op @ rho_var)) == rhs for op, rhs in zip(constraints_ops, constraints_rhs)
    ]
    obj = []
    for k in range(len(t_grid) - 1):
        ak = math.log(t_grid[k] / t_grid[k + 1])
        bk = t_grid[k + 1] - t_grid[k]
        mu_k = cp.Variable((dim_G, dim_G), hermitian=True)
        cons.append(mu_k >> 0)
        cons.append(mu_k >> ak * A_lin + bk * B_lin)
        obj.append(cp.real(cp.trace(mu_k)))

    const_term = (math.log(lam_max) + 1.0 - lam_max) * cp.real(cp.trace(A_lin))
    prob = cp.Problem(cp.Minimize((cp.sum(obj) + const_term) / math.log(2.0)), cons)
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL)
    elif solver_name == "SCS":
        prob.solve(solver=cp.SCS, eps=1e-8, max_iters=15000)
    else:
        raise ValueError(f"Unsupported solver {solver_name}")

    rho_val = np.array(rho_var.value, dtype=np.complex128)
    eigs_rho = np.linalg.eigvalsh(0.5 * (rho_val + rho_val.conj().T))
    return {
        "status": prob.status,
        "ks_obj_bits": float(prob.value),
        "grid_len": len(t_grid),
        "rho": rho_val,
        "min_eig_rho_raw": norm_zero(float(np.min(eigs_rho))),
    }


def polish_strict_feasible_primal(
    rho_init: np.ndarray,
    dim_rho: int,
    constraints_ops: list[np.ndarray],
    constraints_rhs: list[float],
    G_kraus: list[np.ndarray],
    pinch_projs: list[np.ndarray],
    V_face: np.ndarray | None = None,
    fw_steps: int = 6,
    interior_floor: float = 1e-12,
) -> dict[str, Any]:
    """Strictly interior Frank-Wolfe polish in 50-digit mpmath without clamping."""
    if V_face is not None:
        r_dim = V_face.shape[1]
        X_proj = cp.Variable((r_dim, r_dim), hermitian=True)
        R0 = 0.5 * (V_face.conj().T @ rho_init @ V_face + (V_face.conj().T @ rho_init @ V_face).conj().T)
        cons_p = [X_proj >> interior_floor * np.eye(r_dim)]
        for op, rhs in zip(constraints_ops, constraints_rhs):
            op_r = 0.5 * (V_face.conj().T @ op @ V_face + (V_face.conj().T @ op @ V_face).conj().T)
            if np.linalg.norm(op_r, "fro") < 1e-13 and abs(rhs) < 1e-13:
                continue
            cons_p.append(cp.real(cp.trace(op_r @ X_proj)) == rhs)
        cp.Problem(cp.Minimize(cp.sum_squares(X_proj - R0)), cons_p).solve(
            solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9
        )
        cur_R = 0.5 * (np.array(X_proj.value, dtype=np.complex128) + np.array(X_proj.value, dtype=np.complex128).conj().T)

        G_id = apply_G(V_face @ V_face.conj().T, G_kraus)
        Z_id = apply_Z(G_id, pinch_projs)
        evG, UG = np.linalg.eigh(G_id)
        WG = UG[:, evG > 1e-12]
        evZ, UZ = np.linalg.eigh(Z_id)
        WZ = UZ[:, evZ > 1e-12]

        for _ in range(fw_steps):
            rho_cur = V_face @ cur_R @ V_face.conj().T
            A_c = apply_G(rho_cur, G_kraus)
            B_c = apply_Z(A_c, pinch_projs)
            lA, _ = mpmath_matrix_log2_hermitian(WG.conj().T @ A_c @ WG)
            lB, _ = mpmath_matrix_log2_hermitian(WZ.conj().T @ B_c @ WZ)
            grad_G = WG @ lA @ WG.conj().T - WZ @ lB @ WZ.conj().T
            grad_R = V_face.conj().T @ apply_G_adj(grad_G, G_kraus) @ V_face
            grad_R = 0.5 * (grad_R + grad_R.conj().T)

            D_var = cp.Variable((r_dim, r_dim), hermitian=True)
            cons_fw = [D_var >> interior_floor * np.eye(r_dim)]
            for op, rhs in zip(constraints_ops, constraints_rhs):
                op_r = 0.5 * (V_face.conj().T @ op @ V_face + (V_face.conj().T @ op @ V_face).conj().T)
                if np.linalg.norm(op_r, "fro") < 1e-13 and abs(rhs) < 1e-13:
                    continue
                cons_fw.append(cp.real(cp.trace(op_r @ D_var)) == rhs)
            cp.Problem(cp.Minimize(cp.real(cp.trace(grad_R @ D_var))), cons_fw).solve(
                solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9
            )
            dir_R = 0.5 * (np.array(D_var.value, dtype=np.complex128) + np.array(D_var.value, dtype=np.complex128).conj().T)
            if float(-np.real(np.trace(grad_R @ (dir_R - cur_R)))) <= 1e-13:
                break
            res_ls = minimize_scalar(
                lambda lam: mpmath_exact_relent_bits(
                    V_face @ ((1.0 - lam) * cur_R + lam * dir_R) @ V_face.conj().T, G_kraus, pinch_projs
                ),
                bounds=(0.0, 1.0),
                method="bounded",
                options={"xatol": 1e-10},
            )
            cur_R = (1.0 - float(res_ls.x)) * cur_R + float(res_ls.x) * dir_R

        rho_pol = V_face @ cur_R @ V_face.conj().T
        return {
            "rho": rho_pol,
            "R": cur_R,
            "min_eig_R_raw": norm_zero(float(np.min(np.linalg.eigvalsh(cur_R)))),
            "min_eig_rho_raw": norm_zero(float(np.min(np.linalg.eigvalsh(rho_pol)))),
        }

    X_proj = cp.Variable((dim_rho, dim_rho), hermitian=True)
    cons_p = [X_proj >> interior_floor * np.eye(dim_rho)]
    for op, rhs in zip(constraints_ops, constraints_rhs):
        cons_p.append(cp.real(cp.trace(op @ X_proj)) == rhs)
    cp.Problem(cp.Minimize(cp.sum_squares(X_proj - rho_init)), cons_p).solve(
        solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9
    )
    cur_rho = 0.5 * (np.array(X_proj.value, dtype=np.complex128) + np.array(X_proj.value, dtype=np.complex128).conj().T)

    G_id = apply_G(np.eye(dim_rho, dtype=np.complex128), G_kraus)
    Z_id = apply_Z(G_id, pinch_projs)
    evG, UG = np.linalg.eigh(G_id)
    WG = UG[:, evG > 1e-12]
    evZ, UZ = np.linalg.eigh(Z_id)
    WZ = UZ[:, evZ > 1e-12]

    for _ in range(fw_steps):
        A_c = apply_G(cur_rho, G_kraus)
        B_c = apply_Z(A_c, pinch_projs)
        lA, _ = mpmath_matrix_log2_hermitian(WG.conj().T @ A_c @ WG)
        lB, _ = mpmath_matrix_log2_hermitian(WZ.conj().T @ B_c @ WZ)
        grad_G = WG @ lA @ WG.conj().T - WZ @ lB @ WZ.conj().T
        grad_rho = apply_G_adj(grad_G, G_kraus)

        D_var = cp.Variable((dim_rho, dim_rho), hermitian=True)
        cons_fw = [D_var >> interior_floor * np.eye(dim_rho)]
        for op, rhs in zip(constraints_ops, constraints_rhs):
            cons_fw.append(cp.real(cp.trace(op @ D_var)) == rhs)
        cp.Problem(cp.Minimize(cp.real(cp.trace(grad_rho @ D_var))), cons_fw).solve(
            solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9
        )
        dir_rho = 0.5 * (np.array(D_var.value, dtype=np.complex128) + np.array(D_var.value, dtype=np.complex128).conj().T)
        if float(-np.real(np.trace(grad_rho @ (dir_rho - cur_rho)))) <= 1e-13:
            break
        res_ls = minimize_scalar(
            lambda lam: mpmath_exact_relent_bits((1.0 - lam) * cur_rho + lam * dir_rho, G_kraus, pinch_projs),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-9},
        )
        cur_rho = (1.0 - float(res_ls.x)) * cur_rho + float(res_ls.x) * dir_rho

    return {
        "rho": cur_rho,
        "min_eig_rho_raw": norm_zero(float(np.min(np.linalg.eigvalsh(cur_rho)))),
    }


def certify_shunted_dual(
    rho_ref: np.ndarray,
    dim_rho: int,
    constraints_ops: list[np.ndarray],
    constraints_rhs: list[float],
    G_kraus: list[np.ndarray],
    pinch_projs: list[np.ndarray],
    V_face: np.ndarray | None = None,
    solver_name: str = "CLARABEL",
    psd_margin: float | None = None,
) -> dict[str, Any]:
    """Compute exact 50-digit mpmath gradient at rho_ref and certify Fenchel-Lagrangian dual
    with raw 50-digit mpmath min_eig(Z_bar) > 0 check (zero silent clamping).
    """
    if V_face is not None:
        G_id = apply_G(V_face @ V_face.conj().T, G_kraus)
        Z_id = apply_Z(G_id, pinch_projs)
        evG, UG = np.linalg.eigh(G_id)
        WG = UG[:, evG > 1e-12]
        evZ, UZ = np.linalg.eigh(Z_id)
        WZ = UZ[:, evZ > 1e-12]
        A_full = apply_G(rho_ref, G_kraus)
        B_full = apply_Z(A_full, pinch_projs)
        lA, _ = mpmath_matrix_log2_hermitian(WG.conj().T @ A_full @ WG)
        lB, _ = mpmath_matrix_log2_hermitian(WZ.conj().T @ B_full @ WZ)
        grad_G = WG @ lA @ WG.conj().T - WZ @ lB @ WZ.conj().T
        grad_full = apply_G_adj(grad_G, G_kraus)
        grad_mat = 0.5 * (V_face.conj().T @ grad_full @ V_face + (V_face.conj().T @ grad_full @ V_face).conj().T)
        dim = V_face.shape[1]
        ops = [0.5 * (V_face.conj().T @ op @ V_face + (V_face.conj().T @ op @ V_face).conj().T) for op in constraints_ops]
        rho_in_dim = V_face.conj().T @ rho_ref @ V_face
    else:
        G_id = apply_G(np.eye(dim_rho, dtype=np.complex128), G_kraus)
        Z_id = apply_Z(G_id, pinch_projs)
        evG, UG = np.linalg.eigh(G_id)
        WG = UG[:, evG > 1e-12]
        evZ, UZ = np.linalg.eigh(Z_id)
        WZ = UZ[:, evZ > 1e-12]
        A_full = apply_G(rho_ref, G_kraus)
        B_full = apply_Z(A_full, pinch_projs)
        lA, _ = mpmath_matrix_log2_hermitian(WG.conj().T @ A_full @ WG)
        lB, _ = mpmath_matrix_log2_hermitian(WZ.conj().T @ B_full @ WZ)
        grad_G = WG @ lA @ WG.conj().T - WZ @ lB @ WZ.conj().T
        grad_mat = apply_G_adj(grad_G, G_kraus)
        dim = dim_rho
        ops = constraints_ops
        rho_in_dim = rho_ref

    if psd_margin is None:
        psd_margin = 1e-7 if dim <= 8 else 1e-6
    m_con = len(ops)
    y_var = cp.Variable(m_con)
    Z_expr = grad_mat + sum(y_var[k] * ops[k] for k in range(m_con))
    prob = cp.Problem(
        cp.Maximize(-sum(y_var[k] * constraints_rhs[k] for k in range(m_con))),
        [Z_expr >> psd_margin * np.eye(dim)],
    )
    tol_cl = 1e-11 if dim <= 12 else 1e-9
    if solver_name == "CLARABEL":
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=tol_cl, tol_gap_rel=tol_cl, tol_feas=tol_cl)
        best_val = float(prob.value) if prob.value is not None else -1e99
        best_y = np.array(y_var.value, dtype=np.float64)
        best_status = prob.status
        if prob.status != cp.OPTIMAL and dim <= 12:
            for extra_kwargs in [
                {"equilibrate_enable": True},
                {"equilibrate_enable": False, "tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10},
            ]:
                prob_neq = cp.Problem(
                    cp.Maximize(-sum(y_var[k] * constraints_rhs[k] for k in range(m_con))),
                    [Z_expr >> psd_margin * np.eye(dim)],
                )
                prob_neq.solve(solver=cp.CLARABEL, **extra_kwargs)
                if prob_neq.value is not None and float(prob_neq.value) > best_val:
                    y_cand = np.array(y_var.value, dtype=np.float64)
                    Z_cand = grad_mat + sum(y_cand[k] * ops[k] for k in range(m_con))
                    Z_cand = 0.5 * (Z_cand + Z_cand.conj().T)
                    if mpmath_min_eig(Z_cand) > 0.0:
                        best_val = float(prob_neq.value)
                        best_y = y_cand
                        best_status = prob_neq.status
        y_val = best_y
        prob_status_out = best_status
    else:
        scs_eps = 1e-10 if dim <= 8 else 1e-8
        scs_iters = 80000 if dim <= 8 else 20000
        prob.solve(solver=cp.SCS, eps=scs_eps, max_iters=scs_iters)
        y_val = np.array(y_var.value, dtype=np.float64)
        prob_status_out = prob.status

    Z_raw = grad_mat + sum(y_val[k] * ops[k] for k in range(m_con))
    Z_val = 0.5 * (Z_raw + Z_raw.conj().T)
    min_eig_Z_mp = mpmath_min_eig(Z_val)
    if min_eig_Z_mp <= 0.0:
        raise RuntimeError(f"Certified {solver_name} dual witness failed strict PSD in mp50: min_eig_Z={min_eig_Z_mp}")

    mp.mp.dps = 50
    dual_lb = float(-sum(mp.mpf(repr(float(y_val[k]))) * mp.mpf(repr(float(constraints_rhs[k]))) for k in range(m_con)))
    euler_res = abs(
        float(np.real(np.trace(rho_in_dim @ grad_mat))) - mpmath_exact_relent_bits(rho_ref, G_kraus, pinch_projs)
    )
    return {
        "status": prob_status_out,
        "dual_lb_bits": dual_lb,
        "y_dual": y_val,
        "min_eig_Z_bar_mp50_raw": min_eig_Z_mp,
        "euler_homogeneity_residual": euler_res,
    }


def winick_global_depolarized_bound(
    rho_opt: np.ndarray,
    dim_rho: int,
    constraints_ops: list[np.ndarray],
    constraints_rhs: list[float],
    G_kraus: list[np.ndarray],
    pinch_projs: list[np.ndarray],
    eps_depol: float,
    d_ambient_G: int,
) -> dict[str, Any]:
    """Winick-Lutkenhaus-Coles (arXiv:1710.05511 Thm. 2 / arXiv:2603.21843 Sec. II.C)
    global depolarization bound including exact non-homogeneity remainder
    f_eps(rho*) - Tr(rho* grad f_eps(rho*)) + beta - 2*zeta_eps.
    """
    G_id = apply_G(np.eye(dim_rho, dtype=np.complex128), G_kraus)
    Z_id = apply_Z(G_id, pinch_projs)
    evG, UG = np.linalg.eigh(G_id)
    WG = UG[:, evG > 1e-12]
    evZ, UZ = np.linalg.eigh(Z_id)
    WZ = UZ[:, evZ > 1e-12]
    dim_G_act = WG.shape[1]
    dim_Z_act = WZ.shape[1]

    A_full = apply_G(rho_opt, G_kraus)
    B_full = apply_Z(A_full, pinch_projs)
    tr_G = float(np.real(np.trace(A_full)))
    eta_dep = eps_depol * tr_G / d_ambient_G

    A_sub = WG.conj().T @ A_full @ WG
    B_sub = WZ.conj().T @ B_full @ WZ
    A_dep = (1.0 - eps_depol) * A_sub + eta_dep * np.eye(dim_G_act)
    B_dep = (1.0 - eps_depol) * B_sub + eta_dep * np.eye(dim_Z_act)
    logA, _ = mpmath_matrix_log2_hermitian(A_dep)
    logB, _ = mpmath_matrix_log2_hermitian(B_dep)

    # Exact 50-digit mpmath f_eps(rho*) including ambient null modes lifted to eta_dep
    mp.mp.dps = 50
    f_eps_act = float(np.real(np.trace(A_dep @ logA)) - np.real(np.trace(B_dep @ logB)))
    extra_G = d_ambient_G - dim_G_act
    extra_Z = d_ambient_G - dim_Z_act
    eta_mp = mp.mpf(repr(eps_depol)) * mp.mpf(repr(tr_G)) / mp.mpf(d_ambient_G)
    null_corr = float((extra_G - extra_Z) * eta_mp * mp.log(eta_mp, 2))
    f_eps_val = f_eps_act + null_corr

    grad_G = WG @ logA @ WG.conj().T - WZ @ logB @ WZ.conj().T
    grad_dep = apply_G_adj((1.0 - eps_depol) * grad_G, G_kraus)
    grad_dep = 0.5 * (grad_dep + grad_dep.conj().T)
    nonhom_rem = f_eps_val - float(np.real(np.trace(rho_opt @ grad_dep)))

    m_con = len(constraints_ops)
    y_var = cp.Variable(m_con)
    Z_expr = grad_dep + sum(y_var[k] * constraints_ops[k] for k in range(m_con))
    prob = cp.Problem(
        cp.Maximize(-sum(y_var[k] * constraints_rhs[k] for k in range(m_con))),
        [Z_expr >> 1e-11 * np.eye(dim_rho)],
    )
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        prob.solve(solver=cp.CLARABEL)
    y_val = np.array(y_var.value, dtype=np.float64)
    Z_w = 0.5 * ((grad_dep + sum(y_val[k] * constraints_ops[k] for k in range(m_con))) + (grad_dep + sum(y_val[k] * constraints_ops[k] for k in range(m_con))).conj().T)
    if mpmath_min_eig(Z_w) < 0.0:
        raise RuntimeError(f"Winick dual failed mp50 PSD at d'={d_ambient_G}")
    beta_dual = float(-sum(y_val[k] * constraints_rhs[k] for k in range(m_con)))
    zeta_eps = 2.0 * eps_depol * (d_ambient_G - 1) * math.log2(d_ambient_G / (eps_depol * (d_ambient_G - 1)))
    return {
        "d_ambient": d_ambient_G,
        "dim_G_active": dim_G_act,
        "eps_depol": eps_depol,
        "f_eps_bits": f_eps_val,
        "nonhom_remainder_bits": nonhom_rem,
        "beta_linearized_bits": beta_dual,
        "two_zeta_penalty_bits": 2.0 * zeta_eps,
        "certified_lb_winick_bits": nonhom_rem + beta_dual - 2.0 * zeta_eps,
    }


# ---------------------------------------------------------------------------
# Protocol 1: pmBB84 with Sub-Cutoff Coherent Bypass (d = 8, d' = 8..128)
# ---------------------------------------------------------------------------
def build_pmbb84_bypass_model(p_z: float, qber: float, xi_bypass: float) -> dict[str, Any]:
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ketp = (ket0 + ket1) / math.sqrt(2.0)
    ketm = (ket0 - ket1) / math.sqrt(2.0)
    kets = [ket0, ket1, ketp, ketm]
    probs = [p_z / 2.0, p_z / 2.0, (1.0 - p_z) / 2.0, (1.0 - p_z) / 2.0]

    rho_A = np.zeros((4, 4), dtype=np.complex128)
    for j in range(4):
        for k in range(4):
            ov = np.vdot(kets[k], kets[j])
            factor = 1.0 if j == k else (1.0 - xi_bypass)
            rho_A[j, k] = math.sqrt(probs[j] * probs[k]) * ov * factor

    ops: list[np.ndarray] = []
    rhs: list[float] = []
    I2 = np.eye(2, dtype=np.complex128)
    for j in range(4):
        E_jj = np.zeros((4, 4), dtype=np.complex128)
        E_jj[j, j] = 1.0
        ops.append(np.kron(E_jj, I2))
        rhs.append(float(np.real(rho_A[j, j])))
        for k in range(j + 1, 4):
            E_re = np.zeros((4, 4), dtype=np.complex128)
            E_re[j, k] = 0.5
            E_re[k, j] = 0.5
            ops.append(np.kron(E_re, I2))
            rhs.append(float(np.real(rho_A[j, k])))
            E_im = np.zeros((4, 4), dtype=np.complex128)
            E_im[j, k] = -0.5j
            E_im[k, j] = 0.5j
            ops.append(np.kron(E_im, I2))
            rhs.append(float(np.imag(rho_A[j, k])))

    P_B_z0 = np.outer(ket0, ket0.conj())
    P_B_z1 = np.outer(ket1, ket1.conj())
    P_B_xp = np.outer(ketp, ketp.conj())
    P_B_xm = np.outer(ketm, ketm.conj())
    E_A = [np.zeros((4, 4), dtype=np.complex128) for _ in range(4)]
    for j in range(4):
        E_A[j][j, j] = 1.0

    ops.append(p_z * (np.kron(E_A[0], P_B_z1) + np.kron(E_A[1], P_B_z0)))
    rhs.append(p_z * p_z * qber)
    ops.append((1.0 - p_z) * (np.kron(E_A[2], P_B_xm) + np.kron(E_A[3], P_B_xp)))
    rhs.append(((1.0 - p_z) ** 2) * qber)
    ops.append((1.0 - p_z) * np.kron(E_A[0] + E_A[1], P_B_xp))
    rhs.append(0.5 * p_z * (1.0 - p_z))
    ops.append(p_z * np.kron(E_A[2] + E_A[3], P_B_z0))
    rhs.append(0.5 * (1.0 - p_z) * p_z)

    K_Z = math.sqrt(p_z) * np.kron(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128), I2)
    K_X = math.sqrt(1.0 - p_z) * np.kron(np.array([[0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.complex128), I2)
    G0 = np.zeros((8, 8), dtype=np.complex128)
    G0[0:4, :] = K_Z
    G1 = np.zeros((8, 8), dtype=np.complex128)
    G1[4:8, :] = K_X

    pinch_projs = []
    for blk in range(4):
        P = np.zeros((8, 8), dtype=np.complex128)
        P[2 * blk : 2 * blk + 2, 2 * blk : 2 * blk + 2] = I2
        pinch_projs.append(P)

    return {
        "dim_rho": 8,
        "p_z": p_z,
        "qber": qber,
        "xi_bypass": xi_bypass,
        "rho_A": rho_A,
        "constraints_ops": ops,
        "constraints_rhs": rhs,
        "G_kraus": [G0, G1],
        "pinch_projs": pinch_projs,
    }


# ---------------------------------------------------------------------------
# Protocol 2: Asymmetric Leaky-Receiver & Detector-Mismatched BB84 (d = 12)
# ---------------------------------------------------------------------------
def build_leaky_mismatched_bb84_model(
    p_z: float = 0.70,
    qber: float = 0.03,
    eta_det0: float = 1.0,
    eta_det1: float = 0.70,
    xi_src_bypass: float = 1e-4,
    gamma_rx_leak: float = 1e-3,
) -> dict[str, Any]:
    """Construct asymmetric BB84 (d_A = 4) with Bob squashed single-photon + vacuum
    (d_B = 3, dim(rho_AB) = 12), detector efficiency mismatch (eta_det0, eta_det1),
    source bypass xi_src_bypass, and post-measurement receiver bit leakage delta_rx_leak
    modeled via dephasing channel E_gamma acting on Bob's qubit (I_A (x) E_gamma^B,
    gamma = 1 - delta_rx_leak, arXiv:2608.09674 App. B eq:map_leakage).
    """
    ket0 = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    ketv = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    ketp = (ket0 + ket1) / math.sqrt(2.0)
    ketm = (ket0 - ket1) / math.sqrt(2.0)

    kets2 = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0]) / math.sqrt(2.0), np.array([1.0, -1.0]) / math.sqrt(2.0)]
    probs = [p_z / 2.0, p_z / 2.0, (1.0 - p_z) / 2.0, (1.0 - p_z) / 2.0]

    rho_A = np.zeros((4, 4), dtype=np.complex128)
    for j in range(4):
        for k in range(4):
            ov = np.vdot(kets2[k], kets2[j])
            factor = 1.0 if j == k else (1.0 - xi_src_bypass)
            rho_A[j, k] = math.sqrt(probs[j] * probs[k]) * ov * factor

    # Bob squashed POVMs on C^3 (|0>, |1>, |vac>) with efficiency mismatch (eta_det0, eta_det1):
    P0 = np.outer(ket0, ket0.conj())
    P1 = np.outer(ket1, ket1.conj())
    Pp = np.outer(ketp, ketp.conj())
    Pm = np.outer(ketm, ketm.conj())
    Pv = np.outer(ketv, ketv.conj())
    FZ0 = eta_det0 * P0
    FZ1 = eta_det1 * P1
    FZv = np.eye(3, dtype=np.complex128) - FZ0 - FZ1
    FXp = eta_det0 * Pp
    FXm = eta_det1 * Pm
    FXv = np.eye(3, dtype=np.complex128) - FXp - FXm

    # Simulated physical honest state on C^4 (x) C^3 with channel transmittance eta_ch = 0.85, depolarizing QBER qber:
    eta_ch = 0.85
    Psi_0 = np.zeros(8, dtype=np.complex128)
    for j in range(4):
        ej = np.zeros(4, dtype=np.complex128)
        ej[j] = 1.0
        Psi_0 += math.sqrt(probs[j]) * np.kron(ej, kets2[j])
    rho_pure = np.outer(Psi_0, Psi_0.conj())
    rho_deph = np.zeros((8, 8), dtype=np.complex128)
    for j in range(4):
        Ejj = np.zeros((4, 4), dtype=np.complex128)
        Ejj[j, j] = probs[j]
        rho_deph += np.kron(Ejj, np.outer(kets2[j], kets2[j].conj()))
    rho_src = (1.0 - xi_src_bypass) * rho_pure + xi_src_bypass * rho_deph
    # Apply depolarizing channel E_q(sigma) = (1 - 2*qber) sigma + 2*qber * Tr_B(sigma) (x) I_2/2 on B:
    I2 = np.eye(2, dtype=np.complex128)
    rho_q = (1.0 - 2.0 * qber) * rho_src + 2.0 * qber * np.kron(rho_A, 0.5 * I2)
    # Embed qubit into 3D optical mode with loss (1 - eta_ch):
    Emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)  # 3 x 2
    rho_sim = eta_ch * (np.kron(np.eye(4), Emb) @ rho_q @ np.kron(np.eye(4), Emb).conj().T) + (
        1.0 - eta_ch
    ) * np.kron(rho_A, Pv)

    # Equality constraints: Tr_B(rho) = rho_A (16 constraints) + Bob click/error statistics
    ops: list[np.ndarray] = []
    rhs: list[float] = []
    I3 = np.eye(3, dtype=np.complex128)
    for j in range(4):
        E_jj = np.zeros((4, 4), dtype=np.complex128)
        E_jj[j, j] = 1.0
        op = np.kron(E_jj, I3)
        ops.append(op)
        rhs.append(float(np.real(rho_A[j, j])))
        for k in range(j + 1, 4):
            E_re = np.zeros((4, 4), dtype=np.complex128)
            E_re[j, k] = 0.5
            E_re[k, j] = 0.5
            op_re = np.kron(E_re, I3)
            ops.append(op_re)
            rhs.append(float(np.real(rho_A[j, k])))
            E_im = np.zeros((4, 4), dtype=np.complex128)
            E_im[j, k] = -0.5j
            E_im[k, j] = 0.5j
            op_im = np.kron(E_im, I3)
            ops.append(op_im)
            rhs.append(float(np.imag(rho_A[j, k])))

    E_A = [np.zeros((4, 4), dtype=np.complex128) for _ in range(4)]
    for j in range(4):
        E_A[j][j, j] = 1.0

    obs_list = [
        p_z * np.kron(E_A[0], FZ0),
        p_z * np.kron(E_A[0], FZ1),
        p_z * np.kron(E_A[1], FZ0),
        p_z * np.kron(E_A[1], FZ1),
        (1.0 - p_z) * np.kron(E_A[2], FXp),
        (1.0 - p_z) * np.kron(E_A[2], FXm),
        (1.0 - p_z) * np.kron(E_A[3], FXp),
        (1.0 - p_z) * np.kron(E_A[3], FXm),
        (1.0 - p_z) * np.kron(E_A[0] + E_A[1], FXp),
        p_z * np.kron(E_A[2] + E_A[3], FZ0),
    ]
    for op in obs_list:
        ops.append(op)
        rhs.append(float(np.real(np.trace(op @ rho_sim))))

    # Key map G: Z-basis sifted detected events (asymmetric p_z = 0.70 key in Z, X for testing;
    # dim(G) = 4 on sifted Z key: |0,1>_A (x) {|0>,|1>}_B) with receiver outcome leakage
    # channel I_A (x) E_gamma^B acting on Bob's detected qubit subspace (gamma = 1 - delta_rx_leak,
    # arXiv:2608.09674 App. B eq:map_leakage):
    #   K_0 = sqrt(p_z * (1 + gamma)/2) * P_{01}^A (x) sqrt(FZ_det)
    #   K_1 = sqrt(p_z * (1 - gamma)/2) * P_{01}^A (x) (Z_B sqrt(FZ_det))
    sqrt_FZ_2x3 = np.array(
        [[math.sqrt(eta_det0), 0.0, 0.0], [0.0, math.sqrt(eta_det1), 0.0]],
        dtype=np.complex128,
    )  # 2 x 3
    Z_B_sqrt_FZ = np.array(
        [[math.sqrt(eta_det0), 0.0, 0.0], [0.0, -math.sqrt(eta_det1), 0.0]],
        dtype=np.complex128,
    )  # 2 x 3 (Z_B = diag(1, -1) on Bob's detected qubit)
    P01_A = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.complex128)  # 2 x 4
    w0 = math.sqrt(p_z * (1.0 - 0.5 * gamma_rx_leak))
    w1 = math.sqrt(p_z * (0.5 * gamma_rx_leak))
    G0 = w0 * np.kron(P01_A, sqrt_FZ_2x3)  # 4 x 12
    G1 = w1 * np.kron(P01_A, Z_B_sqrt_FZ)  # 4 x 12
    G_kraus = [G0] if gamma_rx_leak == 0.0 else [G0, G1]

    pinch_projs = []
    for bit in range(2):
        P = np.zeros((4, 4), dtype=np.complex128)
        P[2 * bit : 2 * bit + 2, 2 * bit : 2 * bit + 2] = np.eye(2)
        pinch_projs.append(P)

    # Error-correction leak: p_pass_Z * h2(QBER_Z)
    p_click_z0 = float(np.real(np.trace(obs_list[0] @ rho_sim)))
    p_err_z0 = float(np.real(np.trace(obs_list[1] @ rho_sim)))
    p_err_z1 = float(np.real(np.trace(obs_list[2] @ rho_sim)))
    p_click_z1 = float(np.real(np.trace(obs_list[3] @ rho_sim)))
    p_pass_Z = p_click_z0 + p_err_z0 + p_err_z1 + p_click_z1
    qber_eff_Z = (p_err_z0 + p_err_z1) / p_pass_Z
    ec_leak_bits = p_pass_Z * float(binary_entropy_mp(mp.mpf(repr(qber_eff_Z))))

    return {
        "dim_rho": 12,
        "rho_A": rho_A,
        "rho_sim": rho_sim,
        "constraints_ops": ops,
        "constraints_rhs": rhs,
        "G_kraus": G_kraus,
        "pinch_projs": pinch_projs,
        "p_pass_Z": p_pass_Z,
        "qber_eff_Z": qber_eff_Z,
        "ec_leak_bits": ec_leak_bits,
    }


# ---------------------------------------------------------------------------
# Protocol 3: 4-State QPSK DM-CV-QKD on Truncated Fock Spaces Nc in {8, 10, 12}
# ---------------------------------------------------------------------------
def build_dmcv_qpsk_model(
    N_c: int,
    alpha: float = 0.45,
    eta_ch: float = 0.40,
    excess_noise: float = 0.02,
) -> dict[str, Any]:
    """Build 4-state QPSK DM-CV-QKD reverse-reconciliation model on C^4 (x) H_B^(Nc),
    dim(rho) = 4*(Nc+1), dim(G(rho)) = 16*(Nc+1) (arXiv:2409.02630 / 2104.03847).
    """
    dB = N_c + 1
    d = 4 * dB

    coh = lambda al: np.array(
        [np.exp(-0.5 * abs(al) ** 2) * (al ** n) / math.sqrt(float(factorial(n))) for n in range(dB)],
        dtype=np.complex128,
    )
    psi_x = [coh(math.sqrt(eta_ch) * alpha * np.exp(1j * (x * math.pi / 2.0 + math.pi / 4.0))) for x in range(4)]

    rho_ideal = np.zeros((d, d), dtype=np.complex128)
    for x in range(4):
        for xp in range(4):
            ov_env = np.exp(-(1.0 - eta_ch) * (alpha ** 2) * (1.0 - (1j) ** (x - xp)))
            rho_ideal[x * dB : (x + 1) * dB, xp * dB : (xp + 1) * dB] = 0.25 * ov_env * np.outer(
                psi_x[x], psi_x[xp].conj()
            )
    rho_A_exact = np.zeros((4, 4), dtype=np.complex128)
    for x in range(4):
        for xp in range(4):
            rho_A_exact[x, xp] = np.trace(rho_ideal[x * dB : (x + 1) * dB, xp * dB : (xp + 1) * dB])

    n_th = 0.02
    therm = np.array([(n_th ** n) / ((1.0 + n_th) ** (n + 1)) for n in range(dB)], dtype=np.float64)
    therm /= np.sum(therm)
    rho_sim = (1.0 - excess_noise) * rho_ideal + excess_noise * np.kron(rho_A_exact, np.diag(therm))
    rho_sim = 0.5 * (rho_sim + rho_sim.conj().T)
    rho_sim /= float(np.real(np.trace(rho_sim)))

    ops: list[np.ndarray] = []
    rhs: list[float] = []
    for x in range(4):
        for xp in range(x, 4):
            E = np.zeros((4, 4), dtype=np.complex128)
            if x == xp:
                E[x, x] = 1.0
                op = np.kron(E, np.eye(dB))
                ops.append(op)
                rhs.append(float(np.real(np.trace(op @ rho_sim))))
            else:
                E[x, xp] = 0.5
                E[xp, x] = 0.5
                op = np.kron(E, np.eye(dB))
                ops.append(op)
                rhs.append(float(np.real(np.trace(op @ rho_sim))))
                E2 = np.zeros((4, 4), dtype=np.complex128)
                E2[x, xp] = -0.5j
                E2[xp, x] = 0.5j
                op2 = np.kron(E2, np.eye(dB))
                ops.append(op2)
                rhs.append(float(np.real(np.trace(op2 @ rho_sim))))

    a_op = np.diag(np.sqrt(np.arange(1, dB)), 1)
    X_op = (a_op + a_op.T) / math.sqrt(2.0)
    P_op = (a_op - a_op.T) / (1j * math.sqrt(2.0))
    n_op = np.diag(np.arange(dB, dtype=np.float64))
    for x in range(4):
        Ex = np.zeros((4, 4), dtype=np.complex128)
        Ex[x, x] = 1.0
        for opB in [X_op, P_op, n_op]:
            op = np.kron(Ex, opB)
            ops.append(op)
            rhs.append(float(np.real(np.trace(op @ rho_sim))))

    # Heterodyne quadrant POVM elements tilde_Pi_z on H_B^(Nc)
    Pz_list = []
    sqrt_Pz_list = []
    for z in range(4):
        th1, th2 = z * math.pi / 2.0, (z + 1) * math.pi / 2.0
        Pz = np.zeros((dB, dB), dtype=np.complex128)
        for n in range(dB):
            for np_ in range(dB):
                rad = 0.5 * gamma_fn(0.5 * (n + np_) + 1.0) / math.sqrt(float(factorial(n) * factorial(np_)))
                ang = (th2 - th1) if n == np_ else (np.exp(1j * (n - np_) * th2) - np.exp(1j * (n - np_) * th1)) / (1j * (n - np_))
                Pz[n, np_] = (1.0 / math.pi) * rad * ang
        Pz = 0.5 * (Pz + Pz.conj().T)
        ev, U = np.linalg.eigh(Pz)
        # Log raw min_eig of quadrant POVM without clamping; only require strictly positive!
        if np.min(ev) <= 0:
            raise ValueError(f"Quadrant POVM Pz not strictly PD: min_eig={np.min(ev)}")
        Pz_list.append(Pz)
        sqrt_Pz_list.append(U @ np.diag(np.sqrt(ev)) @ U.conj().T)

    # Conditional entropy H(Z | X) for Reverse Reconciliation EC leak
    P_zx = np.zeros((4, 4), dtype=np.float64)
    for x in range(4):
        rho_Bx = rho_sim[x * dB : (x + 1) * dB, x * dB : (x + 1) * dB] / 0.25
        for z in range(4):
            P_zx[x, z] = float(np.real(np.trace(Pz_list[z] @ rho_Bx)))
    H_Z_given_X = float(-sum(0.25 * P_zx[x, z] * math.log2(P_zx[x, z]) for x in range(4) for z in range(4)))

    return {
        "N_c": N_c,
        "d_B": dB,
        "dim_rho": d,
        "dim_G": 4 * d,
        "alpha": alpha,
        "eta_ch": eta_ch,
        "excess_noise": excess_noise,
        "rho_sim": rho_sim,
        "constraints_ops": ops,
        "constraints_rhs": rhs,
        "sqrt_Pz_list": sqrt_Pz_list,
        "H_Z_given_X_bits": H_Z_given_X,
    }


def dmcv_rr_eval_and_grad_mp50(rho: np.ndarray, dmcv: dict[str, Any]) -> tuple[float, np.ndarray]:
    """Compute exact 50-digit mpmath H(Z | E) = sum_z S(K_z rho K_z^H) - S(rho)
    and Fréchet gradient grad f_RR(rho) = log2(rho) - sum_z K_z^H log2(K_z rho K_z^H) K_z.
    """
    d = dmcv["dim_rho"]
    mp.mp.dps = 50
    lrho, _ = mpmath_matrix_log2_hermitian(rho)
    rho_sym = 0.5 * (rho + rho.conj().T)
    val = float(np.real(np.trace(rho_sym @ lrho)))
    grad = lrho.copy()
    for spz in dmcv["sqrt_Pz_list"]:
        Kz = np.kron(np.eye(4, dtype=np.complex128), spz)
        Az = 0.5 * (Kz @ rho_sym @ Kz.conj().T + (Kz @ rho_sym @ Kz.conj().T).conj().T)
        lAz, _ = mpmath_matrix_log2_hermitian(Az)
        val -= float(np.real(np.trace(Az @ lAz)))
        grad -= Kz.conj().T @ lAz @ Kz
    return val, 0.5 * (grad + grad.conj().T)


def solve_dmcv_fw_and_shunted_dual(dmcv: dict[str, Any], fw_steps: int = 5) -> dict[str, Any]:
    """Run strictly interior Frank-Wolfe polish + dual-solver (CLARABEL vs SCS)
    Exposing-Cone Shunted Fenchel-Lagrangian Dual + Winick comparison on DM-CV-QKD.
    """
    d = dmcv["dim_rho"]
    dG = dmcv["dim_G"]
    ops = dmcv["constraints_ops"]
    rhs = dmcv["constraints_rhs"]
    m_con = len(ops)

    # Project onto strict interior (min_eig >= 1e-6) for well-conditioned 50d gradient
    X_p = cp.Variable((d, d), hermitian=True)
    cons_p = [X_p >> 1e-6 * np.eye(d)]
    for op, b_val in zip(ops, rhs):
        cons_p.append(cp.real(cp.trace(op @ X_p)) == b_val)
    cp.Problem(cp.Minimize(cp.sum_squares(X_p - dmcv["rho_sim"])), cons_p).solve(solver=cp.CLARABEL)
    cur_rho = 0.5 * (np.array(X_p.value, dtype=np.complex128) + np.array(X_p.value, dtype=np.complex128).conj().T)

    # Fast double-precision eigh inside FW line-search/steps, then final 50-digit mpmath evaluation!
    def fast_eval_grad(rho_in: np.ndarray) -> tuple[float, np.ndarray]:
        rs = 0.5 * (rho_in + rho_in.conj().T)
        ev, U = np.linalg.eigh(rs)
        if ev[0] <= 0:
            raise ValueError(f"Non-PD iterate in DM-CV FW: min_eig={ev[0]}")
        lr = U @ np.diag(np.log2(ev)) @ U.conj().T
        val = float(np.real(np.trace(rs @ lr)))
        grad = lr.copy()
        for spz in dmcv["sqrt_Pz_list"]:
            Kz = np.kron(np.eye(4, dtype=np.complex128), spz)
            Az = 0.5 * (Kz @ rs @ Kz.conj().T + (Kz @ rs @ Kz.conj().T).conj().T)
            evA, UA = np.linalg.eigh(Az)
            if evA[0] <= 0:
                raise ValueError(f"Non-PD Az in DM-CV FW: min_eig={evA[0]}")
            lAz = UA @ np.diag(np.log2(evA)) @ UA.conj().T
            val -= float(np.real(np.trace(Az @ lAz)))
            grad -= Kz.conj().T @ lAz @ Kz
        return val, 0.5 * (grad + grad.conj().T)

    for _ in range(fw_steps):
        _, grad_cur = fast_eval_grad(cur_rho)
        D_v = cp.Variable((d, d), hermitian=True)
        cons_fw = [D_v >> 1e-6 * np.eye(d)] + [cp.real(cp.trace(op @ D_v)) == b_val for op, b_val in zip(ops, rhs)]
        cp.Problem(cp.Minimize(cp.real(cp.trace(grad_cur @ D_v))), cons_fw).solve(
            solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6, tol_feas=1e-6
        )
        dir_rho = 0.5 * (np.array(D_v.value, dtype=np.complex128) + np.array(D_v.value, dtype=np.complex128).conj().T)
        if float(-np.real(np.trace(grad_cur @ (dir_rho - cur_rho)))) <= 1e-10:
            break
        # Restrict line-search max_lam so mixed state remains strictly PD
        lam_hi = 0.98
        while lam_hi > 1e-6 and float(np.min(np.linalg.eigvalsh((1.0 - lam_hi) * cur_rho + lam_hi * dir_rho))) <= 1e-9:
            lam_hi *= 0.5
        res_ls = minimize_scalar(
            lambda lam: fast_eval_grad((1.0 - lam) * cur_rho + lam * dir_rho)[0],
            bounds=(0.0, lam_hi),
            method="bounded",
            options={"xatol": 1e-9},
        )
        cur_rho = (1.0 - float(res_ls.x)) * cur_rho + float(res_ls.x) * dir_rho

    # Evaluate primal & exact Hermitian gradient at polished cur_rho (min_eig >= 1e-7)
    # strictly in 50-digit mpmath (and audit raw min_eig(cur_rho) and min_eig(Z_bar) in mp50)!
    primal_ub_val, grad_val = dmcv_rr_eval_and_grad_mp50(cur_rho, dmcv)
    euler_res = abs(float(np.real(np.trace(cur_rho @ grad_val))) - primal_ub_val)
    min_eig_rho_raw = mpmath_min_eig(cur_rho)
    eq_res_dmcv = max(
        abs(float(np.real(np.trace(op @ cur_rho))) - r_val)
        for op, r_val in zip(ops, rhs)
    )

    # Frobenius-normalize constraints (op_k, rhs_k) for balanced SCS/CLARABEL conditioning
    op_scales = [max(1.0, float(np.linalg.norm(op, "fro"))) for op in ops]
    ops_n = [op / sc for op, sc in zip(ops, op_scales)]
    rhs_n = [r_val / sc for r_val, sc in zip(rhs, op_scales)]

    # Dual Shunted SDP in CLARABEL vs SCS
    y_var = cp.Variable(m_con)
    Z_expr = grad_val + sum(y_var[k] * ops_n[k] for k in range(m_con))
    prob_cl = cp.Problem(
        cp.Maximize(-sum(y_var[k] * rhs_n[k] for k in range(m_con))),
        [Z_expr >> 2e-6 * np.eye(d)],
    )
    prob_cl.solve(solver=cp.CLARABEL)
    y_cl = np.array(y_var.value, dtype=np.float64)

    prob_scs = cp.Problem(
        cp.Maximize(-sum(y_var[k] * rhs_n[k] for k in range(m_con))),
        [Z_expr >> 2e-6 * np.eye(d)],
    )
    prob_scs.solve(solver=cp.SCS, eps=1e-8, max_iters=15000)
    y_scs = np.array(y_var.value, dtype=np.float64)

    Z_cl = 0.5 * ((grad_val + sum(y_cl[k] * ops_n[k] for k in range(m_con))) + (grad_val + sum(y_cl[k] * ops_n[k] for k in range(m_con))).conj().T)
    Z_scs = 0.5 * ((grad_val + sum(y_scs[k] * ops_n[k] for k in range(m_con))) + (grad_val + sum(y_scs[k] * ops_n[k] for k in range(m_con))).conj().T)
    min_eig_Z_mp50 = mpmath_min_eig(Z_cl)
    scs_min_eig_Z_mp50 = mpmath_min_eig(Z_scs)
    if min_eig_Z_mp50 <= 0.0:
        raise RuntimeError(f"DM-CV CLARABEL dual Z_bar failed mp50 PSD: {min_eig_Z_mp50}")
    if scs_min_eig_Z_mp50 <= 0.0:
        raise RuntimeError(f"DM-CV SCS dual Z_bar failed mp50 PSD: {scs_min_eig_Z_mp50}")

    dual_cl = float(prob_cl.value)
    dual_scs = float(prob_scs.value)
    ec_leak = dmcv["H_Z_given_X_bits"]

    # Compare against Winick global depolarization continuity bound on ambient dim dG = 16*(Nc+1)
    # Including exact non-homogeneity remainder f_eps(rho*) - Tr(rho* grad f_eps(rho*))!
    two_zeta_1e6 = 4.0 * 1e-6 * (dG - 1) * math.log2(dG / (1e-6 * (dG - 1)))
    two_zeta_1e8 = 4.0 * 1e-8 * (dG - 1) * math.log2(dG / (1e-8 * (dG - 1)))

    rs = 0.5 * (cur_rho + cur_rho.conj().T)
    eps_w = 1e-6
    eta_G = eps_w / dG
    ev_r, U_r = np.linalg.eigh(rs)
    lam_r_dep = (1.0 - eps_w) * ev_r + eta_G
    l_r_dep = U_r @ np.diag(np.log2(lam_r_dep)) @ U_r.conj().T
    f_eps_val = float(np.sum(lam_r_dep * np.log2(lam_r_dep))) + float(3 * d * eta_G * math.log2(eta_G))
    grad_w = (1.0 - eps_w) * l_r_dep
    for spz in dmcv["sqrt_Pz_list"]:
        Kz = np.kron(np.eye(4, dtype=np.complex128), spz)
        Az = 0.5 * (Kz @ rs @ Kz.conj().T + (Kz @ rs @ Kz.conj().T).conj().T)
        evA, UA = np.linalg.eigh(Az)
        lam_A_dep = (1.0 - eps_w) * evA + eta_G
        lAz_dep = UA @ np.diag(np.log2(lam_A_dep)) @ UA.conj().T
        f_eps_val -= float(np.sum(lam_A_dep * np.log2(lam_A_dep)))
        grad_w -= (1.0 - eps_w) * (Kz.conj().T @ lAz_dep @ Kz)
    grad_w = 0.5 * (grad_w + grad_w.conj().T)
    nonhom_rem_dmcv = f_eps_val - float(np.real(np.trace(rs @ grad_w)))
    Z_w = grad_w + sum(y_var[k] * ops_n[k] for k in range(m_con))
    prob_w = cp.Problem(cp.Maximize(-sum(y_var[k] * rhs_n[k] for k in range(m_con))), [Z_w >> 5e-7 * np.eye(d)])
    prob_w.solve(solver=cp.CLARABEL)
    y_w = np.array(y_var.value, dtype=np.float64)
    Z_w_mat = 0.5 * ((grad_w + sum(y_w[k] * ops_n[k] for k in range(m_con))) + (grad_w + sum(y_w[k] * ops_n[k] for k in range(m_con))).conj().T)
    if float(np.min(np.linalg.eigvalsh(Z_w_mat))) <= 0.0:
        raise RuntimeError("Winick DM-CV dual failed raw PSD")
    winick_lb_1e6 = nonhom_rem_dmcv + float(prob_w.value) - two_zeta_1e6

    return {
        "N_c": dmcv["N_c"],
        "d_rho": d,
        "d_G": dG,
        "primal_H_Z_E_ub_bits": primal_ub_val,
        "shunted_dual_H_Z_E_clarabel_lb": dual_cl,
        "shunted_dual_H_Z_E_scs_lb": dual_scs,
        "clarabel_vs_scs_diff": abs(dual_cl - dual_scs),
        "duality_gap_bits": primal_ub_val - dual_cl,
        "H_Z_given_X_ec_leak_bits": ec_leak,
        "net_keyrate_shunted_bits": dual_cl - ec_leak,
        "net_keyrate_winick_eps1e6_bits": winick_lb_1e6 - ec_leak,
        "winick_nonhom_remainder_bits": nonhom_rem_dmcv,
        "winick_two_zeta_eps1e6_bits": two_zeta_1e6,
        "winick_two_zeta_eps1e8_bits": two_zeta_1e8,
        "min_eig_rho_mp50_raw": min_eig_rho_raw,
        "min_eig_Z_bar_mp50_raw": min_eig_Z_mp50,
        "scs_min_eig_Z_bar_mp50_raw": scs_min_eig_Z_mp50,
        "euler_homogeneity_residual": euler_res,
        "max_equality_residual": eq_res_dmcv,
        "clarabel_status": prob_cl.status,
        "scs_status": prob_scs.status,
    }


def main() -> None:
    t0 = time.perf_counter()

    # =========================================================================
    # Stage 1: Protocol 1 - pmBB84 Baseline, Cutoff-FR, Zero-Ext & Shunted Dual
    # =========================================================================
    with stage_timeout(seconds=180, label="ws05_02_stage1_pmbb84"):
        p_z, qber = 0.50, 0.05
        p_pass = p_z ** 2 + (1.0 - p_z) ** 2
        mp.mp.dps = 50
        h2_q = binary_entropy_mp(mp.mpf("0.05"))
        analytic_relent = float(mp.mpf("0.5") * (1 - h2_q))
        analytic_keyrate = float(mp.mpf("0.5") * (1 - 2 * h2_q))

        ideal_mod = build_pmbb84_bypass_model(p_z=p_z, qber=qber, xi_bypass=0.0)
        ev_A0, U_A0 = np.linalg.eigh(ideal_mod["rho_A"])
        V_A = U_A0[:, ev_A0 > 1e-12]
        N_A = U_A0[:, ev_A0 <= 1e-12]
        V_face = np.kron(V_A, np.eye(2))
        N_comp = np.kron(N_A, np.eye(2))

        gr_fr_cl = solve_gauss_radau_sdp(
            8, ideal_mod["constraints_ops"], ideal_mod["constraints_rhs"],
            ideal_mod["G_kraus"], ideal_mod["pinch_projs"], "CLARABEL", m_nodes=9, V_face=V_face
        )
        gr_fr_scs = solve_gauss_radau_sdp(
            8, ideal_mod["constraints_ops"], ideal_mod["constraints_rhs"],
            ideal_mod["G_kraus"], ideal_mod["pinch_projs"], "SCS", m_nodes=9, V_face=V_face
        )
        pol_fr = polish_strict_feasible_primal(
            gr_fr_cl["rho"], 8, ideal_mod["constraints_ops"], ideal_mod["constraints_rhs"],
            ideal_mod["G_kraus"], ideal_mod["pinch_projs"], V_face=V_face, fw_steps=8, interior_floor=1e-13
        )
        primal_ub_ideal = mpmath_exact_relent_bits(pol_fr["rho"], ideal_mod["G_kraus"], ideal_mod["pinch_projs"])
        dual_fr_cert = certify_shunted_dual(
            pol_fr["rho"], 8, ideal_mod["constraints_ops"], ideal_mod["constraints_rhs"],
            ideal_mod["G_kraus"], ideal_mod["pinch_projs"], V_face=V_face, solver_name="CLARABEL"
        )

        # Zero-extended cor:lowerboundpert eta sweep
        ops_V = [
            0.5 * (V_face.conj().T @ op @ V_face + (V_face.conj().T @ op @ V_face).conj().T)
            for op in ideal_mod["constraints_ops"]
        ]
        M_V = np.array([op.reshape(-1) for op in ops_V], dtype=np.complex128)
        M_V_real = np.hstack([np.real(M_V), np.imag(M_V)])
        U_mv, s_mv, _ = np.linalg.svd(M_V_real, full_matrices=False)
        B_act = U_mv[:, s_mv > 1e-12]
        y_zero_ext = B_act @ (B_act.T @ dual_fr_cert["y_dual"])

        zero_ext_eta_sweep = []
        for eta_p in [1e-3, 1e-6, 1e-9, 1e-12]:
            rho_phi = V_face @ pol_fr["R"] @ V_face.conj().T + eta_p * (N_comp @ N_comp.conj().T)
            A_phi = apply_G(rho_phi, ideal_mod["G_kraus"])
            B_phi = apply_Z(A_phi, ideal_mod["pinch_projs"])
            lA_phi, _ = mpmath_matrix_log2_hermitian(A_phi)
            lB_phi, _ = mpmath_matrix_log2_hermitian(B_phi)
            grad_phi = apply_G_adj(lA_phi - lB_phi, ideal_mod["G_kraus"])
            Z_phi = grad_phi + sum(y_zero_ext[k] * ideal_mod["constraints_ops"][k] for k in range(len(ops_V)))
            Z_phi = 0.5 * (Z_phi + Z_phi.conj().T)
            zero_ext_eta_sweep.append({
                "eta": eta_p,
                "min_eig_Z_phi_zero_ext_mp50_raw": mpmath_min_eig(Z_phi),
            })

        # Full 8x8 Exposing-Cone Shunted Dual right at the true xi = 0 boundary face (N != {0}):
        # 1) Evaluate 50d mpmath gradient at rho_phi(1e-8) on full 8D space.
        # 2) Solve active-core V_face dual (CLARABEL & SCS, strictly bounded by Slater point R > 0).
        # 3) Zero-extend y_V -> fails PSD on N (~ -1.975), then apply Theorem 2's closed-form
        #    Schur-complement exposing-cone ray t_shunt * Pi_N_8 (Tr(Pi_N_8 rho) = 0 -> 0 objective shift)
        #    to restore full 8x8 strict PSD min_eig(Z_bar) > 0 in 50d mpmath for BOTH CLARABEL & SCS!
        Pi_N_8 = N_comp @ N_comp.conj().T
        rho_ideal_shunt_ref = V_face @ pol_fr["R"] @ V_face.conj().T + 1e-8 * (Pi_N_8 / 4.0)
        A_sh = apply_G(rho_ideal_shunt_ref, ideal_mod["G_kraus"])
        B_sh = apply_Z(A_sh, ideal_mod["pinch_projs"])
        lA_sh, _ = mpmath_matrix_log2_hermitian(A_sh)
        lB_sh, _ = mpmath_matrix_log2_hermitian(B_sh)
        grad_sh_full = apply_G_adj(lA_sh - lB_sh, ideal_mod["G_kraus"])
        grad_sh_full = 0.5 * (grad_sh_full + grad_sh_full.conj().T)
        grad_sh_VV = 0.5 * (V_face.conj().T @ grad_sh_full @ V_face + (V_face.conj().T @ grad_sh_full @ V_face).conj().T)

        # Solve active-core V_face dual with SVD-reduced independent basis on V_face
        M_V_full = np.array(
            [np.concatenate([np.real(op.reshape(-1)), np.imag(op.reshape(-1))]) for op in ops_V],
            dtype=np.float64,
        )
        Umv, Smv, _ = np.linalg.svd(M_V_full, full_matrices=False)
        U_v_keep = Umv[:, Smv > 1e-12]
        r_v = U_v_keep.shape[1]
        ops_V_ind = [
            0.5 * (sum(float(U_v_keep[k, c]) * ops_V[k] for k in range(len(ops_V))) + sum(float(U_v_keep[k, c]) * ops_V[k] for k in range(len(ops_V))).conj().T)
            for c in range(r_v)
        ]
        rhs_V_ind = [
            float(sum(float(U_v_keep[k, c]) * ideal_mod["constraints_rhs"][k] for k in range(len(ops_V))))
            for c in range(r_v)
        ]

        def schur_shunt_ideal(solver_nm: str) -> dict[str, float]:
            yv = cp.Variable(r_v)
            Z_vv_expr = grad_sh_VV + sum(yv[i] * ops_V_ind[i] for i in range(r_v))
            pr = cp.Problem(cp.Maximize(-sum(yv[i] * rhs_V_ind[i] for i in range(r_v))), [Z_vv_expr >> 5e-7 * np.eye(4)])
            if solver_nm == "CLARABEL":
                pr.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
            else:
                pr.solve(solver=cp.SCS, eps=1e-10, max_iters=80000)
            y_ext = U_v_keep @ np.array(yv.value, dtype=np.float64)
            Z_base = grad_sh_full + sum(y_ext[k] * ideal_mod["constraints_ops"][k] for k in range(len(ops_V)))
            Z_base = 0.5 * (Z_base + Z_base.conj().T)
            Z_VV = 0.5 * (V_face.conj().T @ Z_base @ V_face + (V_face.conj().T @ Z_base @ V_face).conj().T)
            Z_VN = V_face.conj().T @ Z_base @ N_comp
            Z_NN = 0.5 * (N_comp.conj().T @ Z_base @ N_comp + (N_comp.conj().T @ Z_base @ N_comp).conj().T)
            lam_m = 1e-7
            S_comp = Z_NN - Z_VN.conj().T @ np.linalg.solve(Z_VV - lam_m * np.eye(4), Z_VN)
            S_comp = 0.5 * (S_comp + S_comp.conj().T)
            t_shunt = max(0.0, 2.0 * lam_m - float(np.min(np.linalg.eigvalsh(S_comp)))) + 1e-6
            Z_shunted = 0.5 * ((Z_base + t_shunt * Pi_N_8) + (Z_base + t_shunt * Pi_N_8).conj().T)
            mev_8 = mpmath_min_eig(Z_shunted)
            if mev_8 <= 0.0:
                raise RuntimeError(f"Schur-shunted ideal full-8 {solver_nm} failed PSD: {mev_8}")
            mp.mp.dps = 50
            lb_val = float(-sum(mp.mpf(repr(float(y_ext[k]))) * mp.mpf(repr(float(ideal_mod["constraints_rhs"][k]))) for k in range(len(ops_V))))
            return {"dual_lb_bits": lb_val, "min_eig_Z_bar_mp50_raw": mev_8, "t_shunt": t_shunt}

        shunt_ideal_full8 = schur_shunt_ideal("CLARABEL")
        shunt_ideal_full8_scs = schur_shunt_ideal("SCS")

        # Bypass sweep xi in [1e-5, 5e-3]
        max_clarabel_scs_diff_p1 = max(
            abs(gr_fr_cl["gr_obj_bits"] - gr_fr_scs["gr_obj_bits"]),
            abs(shunt_ideal_full8["dual_lb_bits"] - shunt_ideal_full8_scs["dual_lb_bits"]),
        )
        bypass_sweep = []
        shunted_1e4_cache: dict[str, Any] = {}
        for xi_v in [1e-5, 1e-4, 1e-3, 5e-3]:
            bmod = build_pmbb84_bypass_model(p_z=p_z, qber=qber, xi_bypass=xi_v)
            min_ev_A = float(np.min(np.linalg.eigvalsh(bmod["rho_A"])))
            gr_cl = solve_gauss_radau_sdp(
                8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], "CLARABEL", m_nodes=9, V_face=None
            )
            gr_scs = solve_gauss_radau_sdp(
                8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], "SCS", m_nodes=9, V_face=None
            )
            max_clarabel_scs_diff_p1 = max(max_clarabel_scs_diff_p1, abs(gr_cl["gr_obj_bits"] - gr_scs["gr_obj_bits"]))

            pol_f = polish_strict_feasible_primal(
                gr_cl["rho"], 8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], V_face=None, fw_steps=6, interior_floor=1e-12
            )
            ub_true = mpmath_exact_relent_bits(pol_f["rho"], bmod["G_kraus"], bmod["pinch_projs"])

            # Pinch pol_f["rho"] onto V (+) N so Tr(rho_bd) == 1 identically (no trace inflation)
            rho_VV = V_face.conj().T @ pol_f["rho"] @ V_face
            rho_NN = N_comp.conj().T @ pol_f["rho"] @ N_comp
            rho_bd = V_face @ rho_VV @ V_face.conj().T + N_comp @ rho_NN @ N_comp.conj().T
            rho_bd = 0.5 * (rho_bd + rho_bd.conj().T)
            rail_bd = certify_shunted_dual(
                rho_bd, 8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], V_face=None, solver_name="CLARABEL"
            )
            shunt_cl = certify_shunted_dual(
                pol_f["rho"], 8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], V_face=None, solver_name="CLARABEL"
            )
            shunt_scs = certify_shunted_dual(
                pol_f["rho"], 8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], V_face=None, solver_name="SCS"
            )
            max_clarabel_scs_diff_p1 = max(max_clarabel_scs_diff_p1, abs(shunt_cl["dual_lb_bits"] - shunt_scs["dual_lb_bits"]))

            win_d32 = winick_global_depolarized_bound(
                pol_f["rho"], 8, bmod["constraints_ops"], bmod["constraints_rhs"],
                bmod["G_kraus"], bmod["pinch_projs"], eps_depol=1e-8, d_ambient_G=32
            )
            eq_res = max(
                abs(float(np.real(np.trace(op @ pol_f["rho"]))) - r_val)
                for op, r_val in zip(bmod["constraints_ops"], bmod["constraints_rhs"])
            )
            row = {
                "xi_bypass": xi_v,
                "min_eig_rhoA": min_ev_A,
                "true_feasible_attack_ub_bits": ub_true,
                "gauss_radau_clarabel_lb_bits": gr_cl["gr_obj_bits"],
                "gauss_radau_scs_lb_bits": gr_scs["gr_obj_bits"],
                "cutoff_fr_lb_bits": dual_fr_cert["dual_lb_bits"],
                "cutoff_fr_overshoot_bits": dual_fr_cert["dual_lb_bits"] - ub_true,
                "blockdiag_rail_lb_bits": rail_bd["dual_lb_bits"],
                "blockdiag_min_eig_Z_mp50_raw": rail_bd["min_eig_Z_bar_mp50_raw"],
                "shunted_dual_clarabel_lb_bits": shunt_cl["dual_lb_bits"],
                "shunted_dual_scs_lb_bits": shunt_scs["dual_lb_bits"],
                "shunted_dual_min_eig_Z_mp50_raw": shunt_cl["min_eig_Z_bar_mp50_raw"],
                "shunted_dual_scs_min_eig_Z_mp50_raw": shunt_scs["min_eig_Z_bar_mp50_raw"],
                "shunted_euler_residual": shunt_cl["euler_homogeneity_residual"],
                "winick_d32_eps1e8_lb_bits": win_d32["certified_lb_winick_bits"],
                "strict_feasible_min_eig_rho_raw": pol_f["min_eig_rho_raw"],
                "clarabel_gr_min_eig_rho_raw": gr_cl["min_eig_rho_raw"],
                "max_equality_residual": eq_res,
            }
            bypass_sweep.append(row)
            if xi_v == 1e-4:
                shunted_1e4_cache = {
                    "model": bmod,
                    "rho_pol": pol_f["rho"],
                    "ub_true": ub_true,
                    "shunted_lb": shunt_cl["dual_lb_bits"],
                    "shunted_mev": shunt_cl["min_eig_Z_bar_mp50_raw"],
                    "shunted_keyrate": shunt_cl["dual_lb_bits"] - p_pass * float(h2_q),
                }

        # Real ambient-dimension d' in {8, 16, 32, 64, 128} isometric embedding SDP loop:
        # Actually construct d' x d' embedded operators + idle exposing-cone projector Pi_idle (rhs = 0.0)
        # and solve BOTH the full d'-dimensional Exposing-Cone Shunted Dual SDP AND corrected Winick SDP!
        dim_scaling = []
        bmod_1e4 = shunted_1e4_cache["model"]
        rho_pol_8 = shunted_1e4_cache["rho_pol"]
        A8 = apply_G(rho_pol_8, bmod_1e4["G_kraus"])
        B8 = apply_Z(A8, bmod_1e4["pinch_projs"])
        lA8, _ = mpmath_matrix_log2_hermitian(A8)
        lB8, _ = mpmath_matrix_log2_hermitian(B8)
        grad_8 = 0.5 * (apply_G_adj(lA8 - lB8, bmod_1e4["G_kraus"]) + apply_G_adj(lA8 - lB8, bmod_1e4["G_kraus"]).conj().T)

        # Pre-orthonormalize core 8x8 operators via SVD so d'-dim SDPs are strictly injective
        M_core_real = np.array(
            [np.concatenate([np.real(op.reshape(-1)), np.imag(op.reshape(-1))]) for op in bmod_1e4["constraints_ops"]],
            dtype=np.float64,
        )
        Uc, Sc, _ = np.linalg.svd(M_core_real, full_matrices=False)
        U_core_keep = Uc[:, Sc > 1e-12]
        ops_core_ind = []
        rhs_core_ind = []
        for col in range(U_core_keep.shape[1]):
            c_v = U_core_keep[:, col]
            op_c = sum(float(c_v[k]) * bmod_1e4["constraints_ops"][k] for k in range(len(bmod_1e4["constraints_ops"])))
            ops_core_ind.append(0.5 * (op_c + op_c.conj().T))
            rhs_core_ind.append(float(sum(float(c_v[k]) * bmod_1e4["constraints_rhs"][k] for k in range(len(bmod_1e4["constraints_ops"])))))

        for d_amb in [8, 16, 32, 64, 128]:
            if d_amb == 8:
                sh_amb_lb = shunted_1e4_cache["shunted_lb"]
                sh_amb_mev = shunted_1e4_cache["shunted_mev"]
            else:
                k_ex = d_amb - 8
                grad_emb = np.zeros((d_amb, d_amb), dtype=np.complex128)
                grad_emb[:8, :8] = grad_8
                ops_emb = []
                rhs_emb = []
                for op8, r8 in zip(ops_core_ind, rhs_core_ind):
                    O_d = np.zeros((d_amb, d_amb), dtype=np.complex128)
                    O_d[:8, :8] = op8
                    ops_emb.append(O_d)
                    rhs_emb.append(r8)
                # Exposing-cone projector on k_ex nullspace modes (Tr(Pi_idle rho) = 0)
                P_id = np.zeros((d_amb, d_amb), dtype=np.complex128)
                P_id[8:, 8:] = np.eye(k_ex)
                ops_emb.append(P_id)
                rhs_emb.append(0.0)

                y_d = cp.Variable(len(ops_emb))
                Z_d = grad_emb + sum(y_d[k] * ops_emb[k] for k in range(len(ops_emb)))
                prob_d = cp.Problem(
                    cp.Maximize(-sum(y_d[k] * rhs_emb[k] for k in range(len(ops_emb)))),
                    [Z_d >> 5e-7 * np.eye(d_amb), y_d[-1] <= 1.0],
                )
                prob_d.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
                y_d_val = np.array(y_d.value, dtype=np.float64)
                Z_d_mat = 0.5 * ((grad_emb + sum(y_d_val[k] * ops_emb[k] for k in range(len(ops_emb)))) + (grad_emb + sum(y_d_val[k] * ops_emb[k] for k in range(len(ops_emb)))).conj().T)
                off_blk = float(np.max(np.abs(Z_d_mat[:8, 8:])))
                if off_blk > 1e-14:
                    raise RuntimeError(f"Nonzero off-diagonal coupling at d'={d_amb}: {off_blk}")
                sh_amb_mev = min(mpmath_min_eig(Z_d_mat[:8, :8]), float(np.min(np.real(np.diag(Z_d_mat[8:, 8:])))))
                if sh_amb_mev <= 0.0:
                    raise RuntimeError(f"Embedded Shunted Dual failed PSD at d'={d_amb}: {sh_amb_mev}")
                mp.mp.dps = 50
                sh_amb_lb = float(-sum(mp.mpf(repr(float(y_d_val[k]))) * mp.mpf(repr(float(rhs_emb[k]))) for k in range(len(ops_emb))))

            w6 = winick_global_depolarized_bound(
                rho_pol_8, 8, bmod_1e4["constraints_ops"],
                bmod_1e4["constraints_rhs"], bmod_1e4["G_kraus"],
                bmod_1e4["pinch_projs"], eps_depol=1e-6, d_ambient_G=d_amb
            )
            w8 = winick_global_depolarized_bound(
                rho_pol_8, 8, bmod_1e4["constraints_ops"],
                bmod_1e4["constraints_rhs"], bmod_1e4["G_kraus"],
                bmod_1e4["pinch_projs"], eps_depol=1e-8, d_ambient_G=d_amb
            )
            dim_scaling.append({
                "d_ambient": d_amb,
                "shunted_dual_lb_bits": sh_amb_lb,
                "shunted_dual_gap_bits": shunted_1e4_cache["ub_true"] - sh_amb_lb,
                "shunted_min_eig_Z_mp50_raw": sh_amb_mev,
                "winick_eps1e6_gap_bits": shunted_1e4_cache["ub_true"] - w6["certified_lb_winick_bits"],
                "winick_eps1e8_gap_bits": shunted_1e4_cache["ub_true"] - w8["certified_lb_winick_bits"],
            })

        print(f"[02_solve] Stage 1 complete in {time.perf_counter()-t0:.1f}s", flush=True)

    # =========================================================================
    # Stage 2: Protocol 2 - Asymmetric Leaky-Receiver & Mismatched BB84 (d=12)
    # =========================================================================
    with stage_timeout(seconds=150, label="ws05_02_stage2_leaky_bb84"):
        leaky_sweep = []
        max_clarabel_scs_diff_p2 = 0.0
        for g_leak in [0.0, 1e-4, 1e-3]:
            lmod = build_leaky_mismatched_bb84_model(
                p_z=0.70, qber=0.03, eta_det0=1.0, eta_det1=0.70,
                xi_src_bypass=1e-4, gamma_rx_leak=g_leak,
            )
            ks_l_cl = solve_kossmann_schwonnek_sdp(
                12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], "CLARABEL", eps_grid=5e-4
            )
            ks_l_scs = solve_kossmann_schwonnek_sdp(
                12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], "SCS", eps_grid=5e-4
            )
            diff_ks = abs(ks_l_cl["ks_obj_bits"] - ks_l_scs["ks_obj_bits"])
            pol_l = polish_strict_feasible_primal(
                ks_l_cl["rho"], 12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], V_face=None, fw_steps=5, interior_floor=1e-11
            )
            ub_l = mpmath_exact_relent_bits(pol_l["rho"], lmod["G_kraus"], lmod["pinch_projs"])
            sh_l_cl = certify_shunted_dual(
                pol_l["rho"], 12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], V_face=None, solver_name="CLARABEL"
            )
            sh_l_scs = certify_shunted_dual(
                pol_l["rho"], 12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], V_face=None, solver_name="SCS"
            )
            diff_sh = abs(sh_l_cl["dual_lb_bits"] - sh_l_scs["dual_lb_bits"])
            max_clarabel_scs_diff_p2 = max(max_clarabel_scs_diff_p2, diff_ks, diff_sh)

            w_l_d12 = winick_global_depolarized_bound(
                pol_l["rho"], 12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], eps_depol=1e-6, d_ambient_G=12
            )
            w_l_d32 = winick_global_depolarized_bound(
                pol_l["rho"], 12, lmod["constraints_ops"], lmod["constraints_rhs"],
                lmod["G_kraus"], lmod["pinch_projs"], eps_depol=1e-6, d_ambient_G=32
            )
            eq_res_l = max(
                abs(float(np.real(np.trace(op @ pol_l["rho"]))) - r_val)
                for op, r_val in zip(lmod["constraints_ops"], lmod["constraints_rhs"])
            )
            leaky_sweep.append({
                "delta_rx_leak": g_leak,
                "gamma_overlap": 1.0 - g_leak,
                "primal_ub_mp50_bits": ub_l,
                "ks_2404_clarabel_lb_bits": ks_l_cl["ks_obj_bits"],
                "ks_2404_scs_lb_bits": ks_l_scs["ks_obj_bits"],
                "shunted_dual_clarabel_lb_bits": sh_l_cl["dual_lb_bits"],
                "shunted_dual_scs_lb_bits": sh_l_scs["dual_lb_bits"],
                "clarabel_vs_scs_max_diff": max(diff_ks, diff_sh),
                "ec_leak_bits": lmod["ec_leak_bits"],
                "net_keyrate_shunted_bits": sh_l_cl["dual_lb_bits"] - lmod["ec_leak_bits"],
                "net_keyrate_winick_d32_eps1e6_bits": w_l_d32["certified_lb_winick_bits"] - lmod["ec_leak_bits"],
                "winick_d12_eps1e6_two_zeta": w_l_d12["two_zeta_penalty_bits"],
                "winick_d32_eps1e6_two_zeta": w_l_d32["two_zeta_penalty_bits"],
                "min_eig_rho_raw": pol_l["min_eig_rho_raw"],
                "min_eig_Z_bar_mp50_raw": sh_l_cl["min_eig_Z_bar_mp50_raw"],
                "scs_min_eig_Z_bar_mp50_raw": sh_l_scs["min_eig_Z_bar_mp50_raw"],
                "euler_residual": sh_l_cl["euler_homogeneity_residual"],
                "max_equality_residual": eq_res_l,
            })

        print(f"[02_solve] Stage 2 complete in {time.perf_counter()-t0:.1f}s", flush=True)

    # =========================================================================
    # Stage 3: Protocol 3 - 4-State QPSK DM-CV-QKD (Nc in {8, 10, 12}, d'=36..52)
    # =========================================================================
    with stage_timeout(seconds=360, label="ws05_02_stage3_dmcv_qpsk"):
        dmcv_fock_ladder = []
        max_clarabel_scs_diff_p3 = 0.0
        for Nc_val in [8, 10, 12]:
            dm = build_dmcv_qpsk_model(N_c=Nc_val, alpha=0.45, eta_ch=0.40, excess_noise=0.02)
            res_dm = solve_dmcv_fw_and_shunted_dual(dm, fw_steps=4 if Nc_val <= 10 else 3)
            max_clarabel_scs_diff_p3 = max(max_clarabel_scs_diff_p3, res_dm["clarabel_vs_scs_diff"])
            dmcv_fock_ladder.append(res_dm)
            print(f"[02_solve] Stage 3 Nc={Nc_val} complete at {time.perf_counter()-t0:.1f}s (diff={res_dm['clarabel_vs_scs_diff']:.2e})", flush=True)

    with stage_timeout(seconds=240, label="ws05_02_stage3b_dmcv_30km"):
        # Also test 30-km low-rate regime (eta_ch = 0.25) at Nc=12 where Winick eps=1e-6 kills key rate!
        dm_30km = build_dmcv_qpsk_model(N_c=12, alpha=0.45, eta_ch=0.25, excess_noise=0.02)
        res_dm_30km = solve_dmcv_fw_and_shunted_dual(dm_30km, fw_steps=3)
        max_clarabel_scs_diff_p3 = max(max_clarabel_scs_diff_p3, res_dm_30km["clarabel_vs_scs_diff"])

    # =========================================================================
    # Stage 4: Full (N, l_c) Correlated-Source MEAT Finite-Key Phase Grid
    # =========================================================================
    with stage_timeout(seconds=60, label="ws05_02_stage4_meat_phase_grid"):
        eps_pa = 1e-12
        eps_ev = 1e-12
        mp.mp.dps = 50
        # Exact base-2 EAT/MEAT second-order constant (arXiv:2409.02630 Thm. 1 / DFR):
        # c_2 = (ln 2 / 2) * V^2 with V = log2(2*d_K^2 + 1) + sqrt(2 + Var[f]) at Var[f] -> 0 floor.
        v_eat_floor = mp.log(mp.mpf("9"), 2) + mp.sqrt(mp.mpf("2"))
        c2_mp = (mp.log(mp.mpf("2")) / 2) * (v_eat_floor ** 2)
        A_pa = mp.log(mp.mpf("1") / mp.mpf(repr(eps_pa)), 2)
        Lam_ev = mp.log(mp.mpf("2") / mp.mpf(repr(eps_ev)), 2)

        r_single_shunted = shunted_1e4_cache["shunted_keyrate"]

        def meat_rate_mp50(n_tot: int, l_corr: int, r_inf: float, scale_pa_by_L: bool) -> float:
            L_blk = l_corr + 1
            pa_mult = mp.mpf(L_blk) if scale_pa_by_L else mp.mpf("1")
            a_pa = pa_mult * A_pa / mp.mpf(n_tot)
            mu_opt = mp.sqrt(a_pa / c2_mp)
            pen = c2_mp * mu_opt + a_pa * (1 + mu_opt) / mu_opt + Lam_ev / mp.mpf(n_tot)
            return float(max(mp.mpf("0"), mp.mpf(repr(r_inf)) - pen))

        def closed_form_lc_star(n_tot: int, r_inf: float) -> tuple[float, int]:
            n_m = mp.mpf(n_tot)
            r_m = mp.mpf(repr(r_inf))
            if r_m <= Lam_ev / n_m:
                return 0.0, 0
            L_star = (n_m / A_pa) * (mp.sqrt(c2_mp + r_m - Lam_ev / n_m) - mp.sqrt(c2_mp)) ** 2
            return float(L_star), max(0, int(mp.ceil(L_star - 1)))

        N_grid = [10**5, 3 * 10**5, 10**6, 3 * 10**6, 10**7, 10**8, 10**9, 10**10]
        lc_grid = [0, 2, 5, 10, 20, 35, 40, 60, 100, 200, 500]
        phase_grid = []
        for N_val in N_grid:
            L_star_real, lc_star_int = closed_form_lc_star(N_val, r_single_shunted)
            # Verify Theorem 3 exact lc*(N) against direct mp50 evaluation
            rate_at_lc_star = meat_rate_mp50(N_val, lc_star_int, r_single_shunted, True)
            if rate_at_lc_star != 0.0:
                raise AssertionError(f"Rate nonzero at lc_star={lc_star_int}, N={N_val}: {rate_at_lc_star}")
            if lc_star_int > 0:
                rate_below = meat_rate_mp50(N_val, lc_star_int - 1, r_single_shunted, True)
                if rate_below <= 0.0:
                    raise AssertionError(f"Rate zero below lc_star={lc_star_int} at N={N_val}")
            curves = []
            for lc_val in lc_grid:
                r_m = meat_rate_mp50(N_val, lc_val, r_single_shunted, True)
                r_u = meat_rate_mp50(N_val, lc_val, r_single_shunted, False)
                curves.append({
                    "l_c": lc_val,
                    "L_blocks": lc_val + 1,
                    "meat_L_scaled_bits": r_m,
                    "unscaled_L1_bits": r_u,
                })
            phase_grid.append({
                "N_total": N_val,
                "L_star_real": L_star_real,
                "l_c_star": lc_star_int,
                "curves": curves,
            })

        # Fiber loss regimes (0.20 dB/km): L_km in {0, 25, 50}
        loss_regimes = []
        for dist_km in [0.0, 25.0, 50.0]:
            eta_fib = 10.0 ** (-0.02 * dist_km)
            r_inf_loss = eta_fib * r_single_shunted
            L_s_loss, lc_s_loss = closed_form_lc_star(10**7, r_inf_loss)
            loss_regimes.append({
                "distance_km": dist_km,
                "transmittance_eta": eta_fib,
                "asymptotic_rate_per_pulse_bits": r_inf_loss,
                "N_1e7_L_star_real": L_s_loss,
                "N_1e7_l_c_star": lc_s_loss,
            })

    elapsed = round(time.perf_counter() - t0, 4)
    payload = {
        "stream_id": "ws_05_qkd_exposing_cone_shunted_dual_and_meat",
        "python_env": f"Python {platform.python_version()}",
        "elapsed_seconds": elapsed,
        "protocol_1_pmbb84": {
            "analytic_unsifted_relent_bits": analytic_relent,
            "analytic_asymptotic_keyrate_bits": analytic_keyrate,
            "ideal_primal_ub_mp50_bits": primal_ub_ideal,
            "ideal_fr_dual_lb_bits": dual_fr_cert["dual_lb_bits"],
            "ideal_gr_clarabel_bits": gr_fr_cl["gr_obj_bits"],
            "ideal_gr_scs_bits": gr_fr_scs["gr_obj_bits"],
            "ideal_fr_euler_residual": dual_fr_cert["euler_homogeneity_residual"],
            "ideal_fr_min_eig_R_raw": gr_fr_cl["min_eig_R_raw"],
            "ideal_fr_min_eig_rho_raw": gr_fr_cl["min_eig_rho_raw"],
            "ideal_fr_min_eig_Z_mp50_raw": dual_fr_cert["min_eig_Z_bar_mp50_raw"],
            "ideal_full8_shunted_clarabel_bits": shunt_ideal_full8["dual_lb_bits"],
            "ideal_full8_shunted_scs_bits": shunt_ideal_full8_scs["dual_lb_bits"],
            "ideal_full8_shunted_min_eig_Z_mp50_raw": shunt_ideal_full8["min_eig_Z_bar_mp50_raw"],
            "ideal_full8_shunted_scs_min_eig_Z_mp50_raw": shunt_ideal_full8_scs["min_eig_Z_bar_mp50_raw"],
            "ideal_trace_residual": gr_fr_cl["trace_residual"],
            "ideal_hermiticity_residual": gr_fr_cl["hermiticity_fro_residual"],
            "max_clarabel_scs_diff": max_clarabel_scs_diff_p1,
            "zero_extended_eta_sweep": zero_ext_eta_sweep,
            "bypass_sweep": bypass_sweep,
            "ambient_dim_scaling_xi1e4": dim_scaling,
        },
        "protocol_2_leaky_mismatched_bb84": {
            "max_clarabel_scs_diff": max_clarabel_scs_diff_p2,
            "leaky_sweep": leaky_sweep,
        },
        "protocol_3_dmcv_qpsk": {
            "max_clarabel_scs_diff": max_clarabel_scs_diff_p3,
            "qpsk_fock_ladder_eta040": dmcv_fock_ladder,
            "qpsk_30km_eta025_nc12": res_dm_30km,
        },
        "protocol_4_meat_phase_grid": {
            "base_single_round_rate_xi1e4_bits": r_single_shunted,
            "c2_renyi_bits": float(c2_mp),
            "eps_pa": eps_pa,
            "eps_ev": eps_ev,
            "phase_grid": phase_grid,
            "fiber_loss_regimes_N1e7": loss_regimes,
        },
    }

    out_path = Path(__file__).resolve().parent / "02_solve.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[WS-05 02_solve] Saved {out_path.name} in {elapsed:.3f}s")
    print(
        f"  P1 pmBB84 diff={max_clarabel_scs_diff_p1:.2e} | "
        f"P2 Leaky diff={max_clarabel_scs_diff_p2:.2e} | "
        f"P3 DMCV diff={max_clarabel_scs_diff_p3:.2e}"
    )
    print(
        f"  DMCV Nc=12 eta=0.25: net_shunted={res_dm_30km['net_keyrate_shunted_bits']:.6f} vs "
        f"winick_1e6={res_dm_30km['net_keyrate_winick_eps1e6_bits']:.6f}"
    )


if __name__ == "__main__":
    main()
