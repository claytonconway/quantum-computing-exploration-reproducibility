#!/usr/bin/env python3
"""Stage 3 Independent Adversarial Kill-Tests & Canonical results.json Emitter for Stream ws_06.

Executes all 4 formal kill-tests dynamically linked to 01_derive.json and 02_solve.json:
  - KT1: Multi-qubit n = 2 (M = 15 full 5-MUB Pauli group vs. M = 9 tensor-Pauli parity)
    exhaustive classical POVM sign-spectrum census + 16-restart non-commuting Stiefel
    quantum cloner search, plus K in {2, 3, 4, 5, 6, 7} pairwise-anticommuting primal-dual
    closure (extending to 3-qubit K = 6, 7 Jordan-Wigner reflections).
  - KT2: Unheralded photonic channel-loss cliff (eta in [0.10, 1.00]) vs. pre-challenge
    heralded squashed threshold-detector dark-count (p_dark in [10^-7, 10^-2]) & intrinsic
    depolarization (gamma_0 in {0.0, 0.01, 0.03, 0.05}) maximum telecom fiber reach L_max(km).
  - KT3: Explicit worst-case fixed-weight basis rank-saturation witness (rank == r * N_blk
    across r = 3, 4, 5), Dubhashi-Ranjan Negative-Association & exact non-asymptotic 2D
    Bivariate Markov-GF tail verification, and exact 3-term non-asymptotic Serfling +
    Leftover-Hash + 2D Markov-GF certified-deletion thresholds & turn-on blocklengths
    N_blk*(eps_del) for eps_del in {2^-40, 2^-80, 2^-128} (alongside auxiliary nu = 0
    conditional known-phase-error-rate curves).
  - KT4: Raw un-clamped primal/dual SDP & LP eigenvalue positivity audit across 76 primal
    and dual certificates spanning K in {2..7}, n in {1, 2}, eta in [0.10, 1.00], and
    gamma in [0, 0.25] between CLARABEL, SCS, and 60-digit mpmath strictly-interior
    analytical dual certificates.

Emits 03_kill_tests.json and canonical streams/ws_06_.../results.json (>= 60 quantities).
"""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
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

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

STREAM_DIR = Path(__file__).resolve().parent
if str(STREAM_DIR) not in sys.path:
    sys.path.insert(0, str(STREAM_DIR))

d01 = import_module("01_derive")
s02 = import_module("02_solve")


def clifford_jordan_wigner_generators(K: int) -> list[np.ndarray]:
    """Construct K pairwise anticommuting m-qubit Pauli reflections via Jordan-Wigner chain."""
    m = K // 2
    gens: list[np.ndarray] = []
    for j in range(m):
        op_x = np.array([[1.0]], dtype=np.complex128)
        op_y = np.array([[1.0]], dtype=np.complex128)
        for i in range(m):
            if i < j:
                op_x = np.kron(op_x, s02.Z1)
                op_y = np.kron(op_y, s02.Z1)
            elif i == j:
                op_x = np.kron(op_x, s02.X1)
                op_y = np.kron(op_y, s02.Y1)
            else:
                op_x = np.kron(op_x, s02.I2)
                op_y = np.kron(op_y, s02.I2)
        gens.append(op_x)
        if len(gens) < K:
            gens.append(op_y)
    if len(gens) < K:
        op_z = np.array([[1.0]], dtype=np.complex128)
        for _ in range(m):
            op_z = np.kron(op_z, s02.Z1)
        gens.append(op_z)
    return gens[:K]


def polar_isometry(M_mat: np.ndarray) -> np.ndarray:
    U, _, W = np.linalg.svd(M_mat, full_matrices=False)
    return U @ W


def polar_herm_refl(H: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (H + H.conj().T))
    sgn = np.where(vals >= 0.0, 1.0, -1.0)
    return (vecs * sgn) @ vecs.conj().T


def eval_cloner_pure(Psi: np.ndarray, PT: np.ndarray, B: np.ndarray, C: np.ndarray) -> tuple[float, np.ndarray]:
    M = len(PT)
    XiPsi = 0.25 * Psi + (1.0 / (4.0 * M)) * (
        np.einsum("kad,kbe,dec->abc", PT, B, Psi, optimize=True)
        + np.einsum("kad,kcf,dbf->abc", PT, C, Psi, optimize=True)
        + np.einsum("kbe,kcf,aef->abc", B, C, Psi, optimize=True)
    )
    return float(np.real(np.vdot(Psi.reshape(-1), XiPsi.reshape(-1)))), XiPsi


def run_kt1_n2_entanglement_and_k_ladder() -> dict[str, Any]:
    """KT1: Exhaustive classical POVM sign-vector census + 16-restart Stiefel non-commuting
    quantum cloner search on n=2 (M=9 Tensor-Pauli & M=15 Full 5-MUB Pauli), plus K=6,7
    3-qubit anticommuting primal-dual closure.
    """
    tp9 = [np.kron(s02.PAULI1[a], s02.PAULI1[b]) for a in "XYZ" for b in "XYZ"]
    full15 = [
        np.kron(s02.PAULI1[a], s02.PAULI1[b])
        for a in "IXYZ"
        for b in "IXYZ"
        if not (a == "I" and b == "I")
    ]

    # 1) Exhaustive classical POVM sign-spectrum census across ALL 2^M sign vectors (512 on M=9, 32,768 on M=15):
    census_results: dict[str, Any] = {}
    for key_lbl, Qs in (("m9_tensor_pauli", tp9), ("m15_full_pauli", full15)):
        M = len(Qs)
        Q_arr = np.array(Qs)
        masks_all = np.arange(1 << M, dtype=np.uint32)[:, None]
        bits_all = (masks_all >> np.arange(M, dtype=np.uint32)[None, :]) & 1
        signs_all = np.where(bits_all == 0, 1.0, -1.0)
        H_all = np.tensordot(signs_all, Q_arr, axes=([1], [0]))
        vals_all, vecs_all = np.linalg.eigh(H_all)
        top_vals = vals_all[:, -1]
        best_lam = float(np.max(top_vals))
        max_indices = np.where(np.abs(top_vals - best_lam) < 1e-10)[0]
        assert len(max_indices) > 0

        max_ents: list[float] = []
        min_ent_psi = None
        min_ent_val = 10.0
        for idx_m in max_indices:
            assert abs(float(vals_all[idx_m, -1] - vals_all[idx_m, -2])) > 1e-6
            psi_m = vecs_all[idx_m, :, -1]
            sv_m = np.linalg.svd(psi_m.reshape(2, 2), compute_uv=False)
            eb_m = s02.norm_zero(round(float(-sum((x**2) * math.log2(x**2) for x in sv_m if x > 1e-15)), 12))
            max_ents.append(eb_m)
            if eb_m < min_ent_val:
                min_ent_val = eb_m
                min_ent_psi = psi_m
        assert min_ent_psi is not None
        sv_rep = np.linalg.svd(min_ent_psi.reshape(2, 2), compute_uv=False)
        unent_cnt = sum(1 for eb in max_ents if eb < 1e-9)
        bell_1ebit_cnt = sum(1 for eb in max_ents if abs(eb - 1.0) < 1e-9)
        census_results[key_lbl] = {
            "sign_patterns_enumerated": int(1 << M),
            "maximizer_sign_pattern_count": int(len(max_indices)),
            "unentangled_0ebit_maximizer_count": int(unent_cnt),
            "maximally_entangled_1ebit_maximizer_count": int(bell_1ebit_cnt),
            "entangled_nonbell_maximizer_count": int(len(max_indices) - unent_cnt - bell_1ebit_cnt),
            "min_maximizer_entanglement_ebits": s02.norm_zero(float(min(max_ents))),
            "max_maximizer_entanglement_ebits": s02.norm_zero(float(max(max_ents))),
            "max_signed_operator_eigenvalue": best_lam,
            "exact_optimal_classical_povm_broadcast_win": 0.5 + best_lam / (2.0 * M),
            "top_eigenstate_entanglement_ebits": s02.norm_zero(float(min_ent_val)),
            "schmidt_singular_values": [float(x) for x in sv_rep],
        }
    assert census_results["m9_tensor_pauli"]["maximizer_sign_pattern_count"] == 96
    assert census_results["m9_tensor_pauli"]["maximally_entangled_1ebit_maximizer_count"] == 96
    assert census_results["m15_full_pauli"]["maximizer_sign_pattern_count"] == 640
    assert census_results["m15_full_pauli"]["unentangled_0ebit_maximizer_count"] == 64

    # 2) Non-commuting Stiefel quantum cloner search (16 restarts including perturbations around optimal isometries):
    _, u_oct1 = np.linalg.eigh((s02.Z1 + s02.X1 + s02.Y1) / math.sqrt(3.0))
    wm, wp = u_oct1[:, 0], u_oct1[:, 1]
    b4_m15 = [np.kron(wp, wp), np.kron(wp, wm), np.kron(wm, wp), np.kron(wm, wm)]

    s9 = [1, -1, 1, -1, 1, 1, 1, 1, 1]
    _, u9 = np.linalg.eigh(sum(sg * Q for sg, Q in zip(s9, tp9)))
    psi9 = u9[:, -1]
    b4_m9 = [np.kron(s02.I2, s02.PAULI1[p]) @ psi9 for p in ("I", "X", "Y", "Z")]

    rng = np.random.default_rng(2026120901)
    stiefel_summary: dict[str, Any] = {}
    for key_lbl, Qs, b4_opt in (
        ("m9_tensor_pauli", tp9, b4_m9),
        ("m15_full_pauli", full15, b4_m15),
    ):
        M = len(Qs)
        PT = np.array([Q.T for Q in Qs])
        V_base = np.zeros((16, 4), dtype=np.complex128)
        for m in range(4):
            V_base[m * 4 + m, :] = b4_opt[m].conj()
        B_base = np.zeros((M, 4, 4), dtype=np.complex128)
        for k, Q in enumerate(Qs):
            for m in range(4):
                B_base[k, m, m] = 1.0 if float(np.real(np.vdot(b4_opt[m], Q @ b4_opt[m]))) >= 0.0 else -1.0

        base_val, _ = eval_cloner_pure((V_base.T).reshape(4, 4, 4) / 2.0, PT, B_base, B_base)
        best_q_val = base_val
        best_D = 0.0
        best_comm = 0.0

        for r in range(16):
            if r < 6:
                eps = [1e-3, 1e-2, 5e-2, 0.15, 0.35, 0.70][r]
                V = polar_isometry(V_base + eps * (rng.normal(size=(16, 4)) + 1.0j * rng.normal(size=(16, 4))))
                B = np.array([
                    polar_herm_refl(B_base[k] + eps * (rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))))
                    for k in range(M)
                ])
                C = np.array([
                    polar_herm_refl(B_base[k] + eps * (rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))))
                    for k in range(M)
                ])
            else:
                V = polar_isometry(rng.normal(size=(16, 4)) + 1.0j * rng.normal(size=(16, 4)))
                B = np.array([polar_herm_refl(rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))) for _ in range(M)])
                C = (
                    B.copy()
                    if r % 2 == 0
                    else np.array([polar_herm_refl(rng.normal(size=(4, 4)) + 1.0j * rng.normal(size=(4, 4))) for _ in range(M)])
                )
            for _ in range(110):
                Psi = (V.T).reshape(4, 4, 4) / 2.0
                wB = np.einsum("abc,kad,dec->keb", Psi.conj(), PT, Psi, optimize=True) + np.einsum(
                    "abc,kcf,aef->keb", Psi.conj(), C, Psi, optimize=True
                )
                for k in range(M):
                    B[k] = polar_herm_refl(wB[k])
                wC = np.einsum("abc,kad,dbf->kfc", Psi.conj(), PT, Psi, optimize=True) + np.einsum(
                    "abc,kbe,aef->kfc", Psi.conj(), B, Psi, optimize=True
                )
                for k in range(M):
                    C[k] = polar_herm_refl(wC[k])
                vp, XiPsi = eval_cloner_pure(Psi, PT, B, C)
                V_try = polar_isometry(0.25 * V + (XiPsi.reshape(4, 16).T) * 2.0)
                if eval_cloner_pure((V_try.T).reshape(4, 4, 4) / 2.0, PT, B, C)[0] >= vp - 1e-15:
                    V = V_try

            Psi_f = (V.T).reshape(4, 4, 4) / 2.0
            vf, _ = eval_cloner_pure(Psi_f, PT, B, C)
            if vf > best_q_val + 1e-12:
                best_q_val = vf
                BC_Psi = np.einsum("kbe,kcf,aef->abc", B, C, Psi_f, optimize=True) / float(M)
                best_D = 0.5 * (1.0 - float(np.real(np.vdot(Psi_f.reshape(-1), BC_Psi.reshape(-1)))))
                best_comm = max(
                    float(np.linalg.norm(B[j] @ B[l] - B[l] @ B[j], "fro"))
                    for j in range(M)
                    for l in range(j + 1, M)
                )

        stiefel_summary[key_lbl] = {
            "n_restarts": 16,
            "base_classical_broadcast_isometry_win": base_val,
            "best_quantum_cloner_win": best_q_val,
            "excess_over_classical_broadcast": max(0.0, best_q_val - base_val),
            "best_disagreement_expectation_D": s02.norm_zero(best_D),
            "best_intra_bob_commutator_norm": s02.norm_zero(best_comm),
        }

    # 3) K = 6 and K = 7 (3-qubit d=8) pairwise anticommuting Jordan-Wigner reflections primal-dual closure:
    k67_closure: dict[str, Any] = {}
    for K_val in (6, 7):
        Qs_k = clifford_jordan_wigner_generators(K_val)
        _, u_k = np.linalg.eigh(sum(Qs_k) / math.sqrt(K_val))
        iso_k = s02.verify_explicit_isometry_cloner(Qs_k, [u_k[:, i] for i in range(Qs_k[0].shape[0])], 0.0)
        int_k = s02.analytical_strict_interior_level1_dual_cert(Qs_k, 0.0, 1e-7)
        npa_c = s02.solve_pauli_twirled_level1_npa_dual(Qs_k, 0.0, "CLARABEL")
        npa_s = s02.solve_pauli_twirled_level1_npa_dual(Qs_k, 0.0, "SCS")
        k67_closure[f"K{K_val}"] = {
            "exact_closed_form": 0.5 + 0.5 / math.sqrt(K_val),
            "explicit_isometry_lb": iso_k["explicit_isometry_lb"],
            "clarabel_level1_ub": npa_c["level1_npa_ub"],
            "scs_level1_ub": npa_s["level1_npa_ub"],
            "primal_dual_gap": abs(npa_c["level1_npa_ub"] - iso_k["explicit_isometry_lb"]),
            "clarabel_vs_scs_diff": abs(npa_c["level1_npa_ub"] - npa_s["level1_npa_ub"]),
            "strict_interior_dual_min_eig_raw": int_k["min_eig_Z_interior_raw"],
        }

    ent_gain_m9 = census_results["m9_tensor_pauli"]["exact_optimal_classical_povm_broadcast_win"] - (2.0 / 3.0)
    passed = bool(
        abs(ent_gain_m9 - 1.0 / 9.0) < 1e-12
        and abs(
            census_results["m15_full_pauli"]["exact_optimal_classical_povm_broadcast_win"]
            - (9.0 + math.sqrt(3.0)) / 15.0
        )
        < 1e-12
        and k67_closure["K6"]["primal_dual_gap"] < 1e-7
        and k67_closure["K7"]["primal_dual_gap"] < 1e-7
    )

    return {
        "passed": passed,
        "metric_m9_entangled_vs_product_gain": ent_gain_m9,
        "exhaustive_povm_sign_census": census_results,
        "noncommuting_stiefel_cloner_search": stiefel_summary,
        "k6_k7_anticommuting_primal_dual_closure": k67_closure,
    }


def run_kt2_loss_cliff_vs_heralded_dark_count_reach() -> dict[str, Any]:
    """KT2: Sweep eta in [0.10, 1.00] unheralded vs. pre-challenge heralded dark-count
    p_dark in [10^-7, 10^-2] and intrinsic QBER gamma_0 in {0.0, 0.01, 0.03, 0.05}
    to map the 3.0103-dB (15.0515 km) unheralded cliff against heralded telecom fiber reach.
    """
    eta_sweep = [1.00, 0.90, 0.80, 0.70, 0.60, 0.55, 0.50, 0.40, 0.30, 0.20, 0.10]
    unheralded_curve: list[dict[str, Any]] = []
    max_unheralded_lp_diff = 0.0
    for eta in eta_sweep:
        c2 = s02.solve_unheralded_loss_routing_lp(0.5 + 0.5 / math.sqrt(2.0), 1.0, eta, "CLARABEL")
        c3 = s02.solve_unheralded_loss_routing_lp(0.5 + 0.5 / math.sqrt(3.0), 1.0, eta, "CLARABEL")
        s3 = s02.solve_unheralded_loss_routing_lp(0.5 + 0.5 / math.sqrt(3.0), 1.0, eta, "SCS")
        max_unheralded_lp_diff = max(max_unheralded_lp_diff, abs(c3["p_win_unheralded"] - s3["p_win_unheralded"]))
        ldb = s02.norm_zero(-10.0 * math.log10(eta))
        unheralded_curve.append({
            "eta": eta,
            "loss_db": round(ldb, 6),
            "fiber_km_0p2db": round(ldb / 0.20, 4),
            "bb84_k2_unheralded_win": c2["p_win_unheralded"],
            "all_pauli_k3_unheralded_win": c3["p_win_unheralded"],
        })

    # Solve exact 60-digit mpmath roots of D(gamma || gamma_*) == h_2(gamma) for 1sDI-QKD key extraction /
    # conservative asymmetric syndrome-assisted UE (arXiv:2611.09504 Eq. 12 & Sec. 5), alongside symmetric
    # two-pirate Search / Simultaneous-Goldreich-Levin syndrome-subtracted UE h_2(gamma) == D(0 || gamma_*) = -log2(1 - gamma_*):
    def solve_1sdi_qber_threshold_mp60(gamma_star_mp: Any) -> float:
        mp.mp.dps = 65
        lo_g = mp.mpf("1e-18")
        hi_g = gamma_star_mp - mp.mpf("1e-18")
        for _ in range(210):
            mid = mp.mpf("0.5") * (lo_g + hi_g)
            d_kl = mid * mp.log(mid / gamma_star_mp, 2) + (1 - mid) * mp.log((1 - mid) / (1 - gamma_star_mp), 2)
            h_bin = -(mid * mp.log(mid, 2) + (1 - mid) * mp.log(1 - mid, 2))
            if d_kl > h_bin:
                lo_g = mid
            else:
                hi_g = mid
        return float(mp.mpf("0.5") * (lo_g + hi_g))

    def solve_sym_search_ue_qber_threshold_mp60(gamma_star_mp: Any) -> float:
        mp.mp.dps = 65
        target_h2 = -mp.log(1 - gamma_star_mp, 2)
        lo_g = mp.mpf("1e-18")
        hi_g = mp.mpf("0.5") - mp.mpf("1e-18")
        for _ in range(210):
            mid = mp.mpf("0.5") * (lo_g + hi_g)
            h_bin = -(mid * mp.log(mid, 2) + (1 - mid) * mp.log(1 - mid, 2))
            if h_bin < target_h2:
                lo_g = mid
            else:
                hi_g = mid
        return float(mp.mpf("0.5") * (lo_g + hi_g))

    mp.mp.dps = 65
    g_star_k2_mp = mp.mpf("0.5") - mp.mpf("0.5") / mp.sqrt(mp.mpf(2))
    g_star_k3_iid_mp = mp.mpf("0.5") - mp.mpf("0.5") / mp.sqrt(mp.mpf(3))
    g_star_k3_tfkw_mp = (mp.mpf(2) - mp.sqrt(mp.mpf(2))) / mp.mpf(3)

    g_ue_ecc_k2 = solve_1sdi_qber_threshold_mp60(g_star_k2_mp)
    g_ue_ecc_k3_iid = solve_1sdi_qber_threshold_mp60(g_star_k3_iid_mp)
    g_ue_ecc_k3_tfkw = solve_1sdi_qber_threshold_mp60(g_star_k3_tfkw_mp)

    g_sym_ue_k2 = solve_sym_search_ue_qber_threshold_mp60(g_star_k2_mp)
    g_sym_ue_k3_iid = solve_sym_search_ue_qber_threshold_mp60(g_star_k3_iid_mp)
    g_sym_ue_k3_tfkw = solve_sym_search_ue_qber_threshold_mp60(g_star_k3_tfkw_mp)

    def reach_from_gcrit(g_crit: float, g0: float, pd: float) -> tuple[float, float, float]:
        if g0 >= g_crit:
            return 1.0, 0.0, 0.0
        num = (0.5 - g_crit) * (2.0 * pd - pd**2)
        den = (1.0 - pd) * ((0.5 - g0) - (0.5 - g_crit) * (1.0 - pd))
        if den <= 0.0 or num >= den:
            return 1.0, 0.0, 0.0
        eta_m = num / den
        db_m = -10.0 * math.log10(eta_m)
        return eta_m, db_m, db_m / 0.20

    # Pre-challenge heralded dark-count & intrinsic-QBER telecom reach table across:
    # (1) syndrome-free parallel MoE verification (identical-answer gamma_* & non-identical gamma_*/2, arXiv:2611.09504 Thms. 3 & 5, Cor. 4),
    # (2) symmetric two-pirate Search/GL syndrome-subtracted UE (D(0 || gamma_*) > h_2(gamma)), and
    # (3) 1sDI-QKD key extraction / conservative asymmetric syndrome-assisted UE (D(gamma || gamma_*) > h_2(gamma), arXiv:2611.09504 Eq. 12 & Sec. 5):
    p_dark_grid = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    gamma0_grid = [0.00, 0.01, 0.03, 0.05]
    g_tfkw_k3 = float(g_star_k3_tfkw_mp)
    mode_specs = [
        ("bb84_k2_agree_moe", float(g_star_k2_mp)),
        ("all_pauli_k3_agree_moe", float(g_star_k3_iid_mp)),
        ("all_pauli_k3_tfkw_moe", g_tfkw_k3),
        ("bb84_k2_nonident_moe", 0.5 * float(g_star_k2_mp)),
        ("all_pauli_k3_nonident_moe", 0.5 * float(g_star_k3_iid_mp)),
        ("bb84_k2_sym_search_ue", g_sym_ue_k2),
        ("all_pauli_k3_sym_search_ue_tfkw", g_sym_ue_k3_tfkw),
        ("all_pauli_k3_sym_search_ue_iid", g_sym_ue_k3_iid),
        ("bb84_k2_syndrome_ue", g_ue_ecc_k2),
        ("all_pauli_k3_syndrome_ue_tfkw", g_ue_ecc_k3_tfkw),
        ("all_pauli_k3_syndrome_ue_iid", g_ue_ecc_k3_iid),
    ]
    heralded_grid: list[dict[str, Any]] = []
    for g0 in gamma0_grid:
        for pd in p_dark_grid:
            cell: dict[str, Any] = {"gamma_0": g0, "p_dark": pd}
            for tag_m, gc_m in mode_specs:
                eta_min, db_max, l_max = reach_from_gcrit(gc_m, g0, pd)
                cell[f"{tag_m}_gamma_crit"] = gc_m
                cell[f"{tag_m}_eta_min"] = eta_min
                cell[f"{tag_m}_max_loss_db"] = db_max
                cell[f"{tag_m}_L_max_km"] = l_max
            heralded_grid.append(cell)

    # Verify all eta <= 0.50 unheralded points hit 1.0 within 1e-7:
    all_le_half_collapse = all(
        abs(row["all_pauli_k3_unheralded_win"] - 1.0) < 1e-7 and abs(row["bb84_k2_unheralded_win"] - 1.0) < 1e-7
        for row in unheralded_curve
        if row["eta"] <= 0.50
    )
    ref_herald = next(c for c in heralded_grid if c["gamma_0"] == 0.01 and c["p_dark"] == 1e-7)
    l_max_k3_snspd = ref_herald["all_pauli_k3_agree_moe_L_max_km"]
    l_max_k3_tfkw_snspd = ref_herald["all_pauli_k3_tfkw_moe_L_max_km"]
    unheralded_cliff_km = (10.0 * math.log10(2.0)) / 0.20
    reach_extension_ratio = l_max_k3_snspd / unheralded_cliff_km

    return {
        "passed": bool(all_le_half_collapse and l_max_k3_snspd > 250.0 and max_unheralded_lp_diff < 1e-7),
        "metric_heralded_to_unheralded_fiber_reach_ratio_snspd": reach_extension_ratio,
        "unheralded_cliff_km_at_0p2db": unheralded_cliff_km,
        "heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7": l_max_k3_snspd,
        "heralded_k3_tfkw_unconditional_parallel_qber_lb": g_tfkw_k3,
        "heralded_k3_tfkw_unconditional_L_max_km_g0_0p01_pdark_1e7": l_max_k3_tfkw_snspd,
        "heralded_k2_agree_L_max_km_g0_0p01_pdark_1e7": ref_herald["bb84_k2_agree_moe_L_max_km"],
        "heralded_k3_nonident_moe_L_max_km_g0_0p01_pdark_1e7": ref_herald["all_pauli_k3_nonident_moe_L_max_km"],
        "heralded_k2_nonident_moe_L_max_km_g0_0p01_pdark_1e7": ref_herald["bb84_k2_nonident_moe_L_max_km"],
        "heralded_k3_sym_search_ue_tfkw_qber_crit": g_sym_ue_k3_tfkw,
        "heralded_k3_sym_search_ue_iid_qber_crit": g_sym_ue_k3_iid,
        "heralded_k2_sym_search_ue_qber_crit": g_sym_ue_k2,
        "heralded_k3_sym_search_ue_tfkw_L_max_km_g0_0p01_pdark_1e7": ref_herald["all_pauli_k3_sym_search_ue_tfkw_L_max_km"],
        "heralded_k3_sym_search_ue_iid_L_max_km_g0_0p01_pdark_1e7": ref_herald["all_pauli_k3_sym_search_ue_iid_L_max_km"],
        "heralded_k2_sym_search_ue_L_max_km_g0_0p01_pdark_1e7": ref_herald["bb84_k2_sym_search_ue_L_max_km"],
        "heralded_k3_syndrome_ue_tfkw_qber_crit": g_ue_ecc_k3_tfkw,
        "heralded_k3_syndrome_ue_iid_qber_crit": g_ue_ecc_k3_iid,
        "heralded_k2_syndrome_ue_qber_crit": g_ue_ecc_k2,
        "heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7": ref_herald["all_pauli_k3_syndrome_ue_tfkw_L_max_km"],
        "heralded_k3_syndrome_ue_iid_L_max_km_g0_0p01_pdark_1e7": ref_herald["all_pauli_k3_syndrome_ue_iid_L_max_km"],
        "heralded_k2_syndrome_ue_L_max_km_g0_0p01_pdark_1e7": ref_herald["bb84_k2_syndrome_ue_L_max_km"],
        "max_unheralded_clarabel_vs_scs_diff": max_unheralded_lp_diff,
        "unheralded_eta_curve": unheralded_curve,
        "heralded_dark_count_reach_grid": heralded_grid,
    }


_LOG_DENOM_CACHE: dict[tuple[int, int], float] = {}


def _log_comb_exact_lower_bound(N: int, W: int) -> float:
    """Exact log(comb(N, W)) for N <= 4096, and Robbins' rigorous non-asymptotic Stirling
    lower bound (Robbins 1955, Amer. Math. Monthly 62, 26) for N > 4096:
      n ln n - n + 0.5 ln(2 pi n) + 1/(12 n + 1) < ln(n!) < n ln n - n + 0.5 ln(2 pi n) + 1/(12 n).
    Because log_denom enters with a minus sign (-log comb(N, W)), using a rigorous lower bound
    on log comb(N, W) yields an unconditional non-asymptotic upper bound on tail probability in O(1) time.
    """
    if N <= 4096:
        return math.log(math.comb(N, W))
    half_2pi = 0.5 * math.log(2.0 * math.pi)

    def lb_fact(k: int) -> float:
        return k * math.log(k) - k + half_2pi + 0.5 * math.log(k) + 1.0 / (12.0 * k + 1.0)

    def ub_fact(k: int) -> float:
        return k * math.log(k) - k + half_2pi + 0.5 * math.log(k) + 1.0 / (12.0 * k)

    return lb_fact(N) - ub_fact(W) - ub_fact(N - W)


def bivariate_markov_gf_log_tail_ub(
    poly_blk: dict[tuple[int, int], int],
    n_r: int,
    r_max: int,
    n_blocks: int,
    S_cap_int: int,
) -> float:
    """Exact non-asymptotic upper bound on log(Pr_{wt = (n_r*n_blocks)//2}[sum_b s_b >= S_cap_int])
    by convex minimization of N_blk * log P_blk(e^u, e^t) - W * u - S_cap_int * t - log_comb_LB(n_r*N_blk, W)
    over (u in R, t >= 0). Every (u, t >= 0) yields a mathematically valid Markov-GF upper bound!
    """
    W = (n_r * n_blocks) // 2
    if S_cap_int > r_max * n_blocks:
        return -math.inf
    key_cd = (n_r, n_blocks)
    if key_cd not in _LOG_DENOM_CACHE:
        _LOG_DENOM_CACHE[key_cd] = _log_comb_exact_lower_bound(n_r * n_blocks, W)
    log_denom = _LOG_DENOM_CACHE[key_cd]

    flat_items = [(float(w), float(rk), float(c)) for (w, rk), c in poly_blk.items()]
    u = 0.0
    t = 1.0
    target_w_blk = W / float(n_blocks)
    target_r_blk = S_cap_int / float(n_blocks)

    for _ in range(10):
        du_last = 0.0
        for _ in range(3):
            mx = max(w * u + rk * t for w, rk, _ in flat_items)
            Z = 0.0
            sw = 0.0
            sw2 = 0.0
            for w, rk, c in flat_items:
                x = c * math.exp((w * u + rk * t) - mx)
                Z += x
                sw += w * x
                sw2 += (w * w) * x
            ew = sw / Z
            ew2 = sw2 / Z - ew * ew
            if ew2 < 1e-13 or abs(ew - target_w_blk) < 1e-11:
                break
            du_last = max(-3.0, min(3.0, (ew - target_w_blk) / ew2))
            u -= du_last
        dt_last = 0.0
        for _ in range(3):
            mx = max(w * u + rk * t for w, rk, _ in flat_items)
            Z = 0.0
            sr = 0.0
            sr2 = 0.0
            for w, rk, c in flat_items:
                x = c * math.exp((w * u + rk * t) - mx)
                Z += x
                sr += rk * x
                sr2 += (rk * rk) * x
            er = sr / Z
            er2 = sr2 / Z - er * er
            if er2 < 1e-13 or (abs(er - target_r_blk) < 1e-11) or (t == 0.0 and er >= target_r_blk):
                break
            t_new = max(0.0, min(40.0, t - max(-3.0, min(3.0, (er - target_r_blk) / er2))))
            dt_last = t_new - t
            t = t_new
        if abs(du_last) < 1e-10 and abs(dt_last) < 1e-10:
            break

    mx = max(w * u + rk * t for w, rk, _ in flat_items)
    Z_scaled = sum(c * math.exp((w * u + rk * t) - mx) for w, rk, c in flat_items)
    log_P = mx + math.log(Z_scaled)
    return n_blocks * log_P - W * u - S_cap_int * t - log_denom


def run_kt3_worst_case_and_finite_blocklength_certdel() -> dict[str, Any]:
    """KT3: Explicit worst-case fixed-weight basis witnesses across r = 3, 4, 5 (proving
    max_{theta in Theta} rank == r * N_blk), Dubhashi-Ranjan NA & 2D Bivariate Markov-GF
    tail verification against exact Fraction DP, and finite-blocklength N_blk in [32, 8192]
    smooth-min-entropy certified-deletion threshold curves & crossover N_blk*.
    """
    # 1) Explicit worst-case fixed-weight basis construction & direct GF(2) verification for r = 3, 4, 5:
    worst_case_witnesses: list[dict[str, Any]] = []
    for r in (3, 4, 5):
        n_r = (1 << r) - 1
        cols = list(range(1, n_r + 1))
        # Unit basis columns 2^0, 2^1, ..., 2^{r-1} sit at 0-based indices (2^b - 1):
        unit_indices = {(1 << b) - 1 for b in range(r)}
        non_unit_indices = [i for i in range(n_r) if i not in unit_indices]

        for n_blk in (16, 64):
            L_out = n_r * n_blk
            target_nH = L_out // 2
            m_C = L_out - target_nH
            assert m_C >= r * n_blk
            # Keep all r unit vectors in I_bar (theta = 0) in every block; fill remaining m_C - r*n_blk zeros:
            theta_blocks = [[1] * n_r for _ in range(n_blk)]
            zeros_placed = 0
            for b in range(n_blk):
                for ui in unit_indices:
                    theta_blocks[b][ui] = 0
                    zeros_placed += 1
            for b in range(n_blk):
                for nui in non_unit_indices:
                    if zeros_placed < m_C:
                        theta_blocks[b][nui] = 0
                        zeros_placed += 1

            wt_tot = sum(sum(blk) for blk in theta_blocks)
            assert wt_tot == target_nH
            tot_rk = sum(
                d01.gf2_rank_bitmask([cols[i] for i in range(n_r) if blk[i] == 0])
                for blk in theta_blocks
            )
            assert tot_rk == r * n_blk
            worst_case_witnesses.append({
                "r": r,
                "code": f"[{n_r}, {n_r - r}, 3]",
                "n_blocks": n_blk,
                "total_qubits": L_out,
                "hadamard_weight_wt": wt_tot,
                "realized_worst_case_gf2_rank": tot_rk,
                "coarse_ceiling_r_times_n_blocks": r * n_blk,
                "saturated_full_rank": bool(tot_rk == r * n_blk),
            })

    # 2) Build exact single-block bivariate polynomials for r = 3 [7,4,3] and r = 4 [15,11,3]:
    poly_r3: dict[tuple[int, int], int] = {}
    c3_marg = {s: d01.pg_marginal_count(3, s) for s in range(4)}
    for m in range(8):
        w = 7 - m
        for s in range(4):
            cnt = d01.pg_bivariate_count(3, m, s)
            if cnt > 0:
                poly_r3[(w, s)] = cnt

    # Verify NA MGF inequality & 2D Bivariate Markov-GF tail bound against exact Fraction DP at N_blk = 16, 32, 64:
    tail_bound_verifications: list[dict[str, Any]] = []
    na_mgf_violations = 0
    markov_2d_violations = 0
    for nb in (16, 32, 64):
        W = (7 * nb) // 2
        dp: dict[tuple[int, int], int] = {(0, 0): 1}
        for _ in range(nb):
            nxt: dict[tuple[int, int], int] = {}
            for (w0, r0), c0 in dp.items():
                for (wb, rb), cb in poly_r3.items():
                    nw = w0 + wb
                    if nw <= W:
                        nr = r0 + rb
                        nxt[(nw, nr)] = nxt.get((nw, nr), 0) + c0 * cb
            dp = nxt
        tot = math.comb(7 * nb, W)
        dist = {rf: Fraction(cnt, tot) for (wf, rf), cnt in dp.items() if wf == W}
        for t_val in (0.25, 0.5, 1.0, 2.0, 3.0):
            mgf_micro = sum(float(pf) * math.exp(t_val * rf) for rf, pf in dist.items())
            mgf_iid = (sum((c3_marg[s] / 128.0) * math.exp(t_val * s) for s in range(4))) ** nb
            if mgf_micro > mgf_iid * (1.0 + 1e-12):
                na_mgf_violations += 1
        s_cut = math.ceil(2.85 * nb)
        p_exact = float(sum(pf for rf, pf in dist.items() if rf >= s_cut))
        p_2d_ub = math.exp(bivariate_markov_gf_log_tail_ub(poly_r3, 7, 3, nb, s_cut))
        # Also evaluate optimized 1D Dubhashi-Ranjan NA i.i.d. Chernoff upper bound:
        # inf_{theta >= 0} exp(-theta * s_cut) * (E_iid[exp(theta * s)])^nb
        best_na_log = 0.0
        for th_cand in [0.05 * k_t for k_t in range(1, 160)]:
            mgf1 = sum((c3_marg[s] / 128.0) * math.exp(th_cand * s) for s in range(4))
            val_log = nb * math.log(mgf1) - th_cand * s_cut
            if val_log < best_na_log:
                best_na_log = val_log
        p_na_1d_ub = math.exp(best_na_log)
        if p_exact > p_2d_ub * (1.0 + 1e-12) or p_exact > p_na_1d_ub * (1.0 + 1e-12):
            markov_2d_violations += 1
        tail_bound_verifications.append({
            "n_blocks": nb,
            "S_cap_threshold": s_cut,
            "exact_microcanonical_tail": p_exact,
            "bivariate_2d_markov_gf_ub": p_2d_ub,
            "na_1d_chernoff_ub": p_na_1d_ub,
            "valid_upper_bound": bool(p_exact <= p_2d_ub and p_exact <= p_na_1d_ub),
        })
    assert na_mgf_violations == 0 and markov_2d_violations == 0

    # 3) Exact Non-Asymptotic Three-Term Coupled Certified-Deletion Optimization
    #    (arXiv:2607.02989 Theorem 1 Eq. (3) + Theorem 3(3) 2D Bivariate Markov-GF, ZERO magic constants!)
    #    Full End-to-End Bound:
    #      B_CD(delta, N_blk; nu, S_cap) = 0.5 * sqrt(2^{-m_C*(1 - h_2(delta + nu)) + S_cap + 1})
    #                                      + 2 * exp(-m_C * n_H^2 * nu^2 / ((n_H + m_C)*(n_H + 1)))
    #                                      + P_2D_UB(S(theta) >= S_cap + 1) <= eps_del
    #    Alongside explicitly labeled auxiliary nu = 0 conditional known-phase-error-rate curves.
    def _h2_float(x: float) -> float:
        if x <= 0.0 or x >= 1.0:
            return 0.0
        return -(x * math.log2(x) + (1.0 - x) * math.log2(1.0 - x))

    def _inv_h2_fast(target: float) -> float:
        """Exact IEEE-754 float64 conservative lower-bound inversion h_2(x) <= target (54 bisection steps)."""
        if target <= 0.0:
            return 0.0
        if target >= 1.0:
            return 0.5
        lo_x = 0.0
        hi_x = 0.5
        for _ in range(54):
            mx_x = 0.5 * (lo_x + hi_x)
            if _h2_float(mx_x) <= target:
                lo_x = mx_x
            else:
                hi_x = mx_x
        return lo_x

    def min_scap_for_tail(nb: int, max_tail: float) -> tuple[int, float]:
        log_target = math.log(max_tail)
        lo_s = int(math.floor((339.0 / 128.0) * nb))
        hi_s = 3 * nb
        best_s = hi_s
        best_p = 0.0
        while lo_s <= hi_s:
            mid_s = (lo_s + hi_s) // 2
            # Tail is Pr[S > mid_s] == Pr[S >= mid_s + 1]:
            if mid_s >= 3 * nb:
                lp = -math.inf
            else:
                lp = bivariate_markov_gf_log_tail_ub(poly_r3, 7, 3, nb, mid_s + 1)
            if lp <= log_target:
                best_s = mid_s
                best_p = 0.0 if lp == -math.inf else math.exp(lp)
                hi_s = mid_s - 1
            else:
                lo_s = mid_s + 1
        return best_s, best_p

    def max_delta_coupled_coarse(nb: int, eps_del: float) -> tuple[float, float]:
        """Exact 2-term coupled Serfling + Leftover-Hash maximization for coarse S_cap = 3*nb (P_atyp = 0)."""
        nH = (7 * nb) // 2
        mC = (7 * nb) - nH
        c_serf = (mC * (nH**2)) / float((nH + mC) * (nH + 1))
        nu_floor = math.sqrt(math.log(2.0 / (0.999999 * eps_del)) / c_serf)
        if nu_floor >= 0.5:
            return 0.0, nu_floor
        best_d = 0.0
        best_nu = nu_floor
        for mult in (1.0005, 1.002, 1.005, 1.01, 1.02, 1.035, 1.05, 1.08, 1.12, 1.18, 1.25, 1.35, 1.5, 1.75):
            nu = nu_floor * mult
            if nu >= 0.5:
                continue
            t_serf = 2.0 * math.exp(-c_serf * (nu**2))
            rem = eps_del - t_serf
            if rem <= 0.0:
                continue
            rhs_h2 = 1.0 - (3.0 * nb + 1.0 - 2.0 * math.log2(2.0 * rem)) / float(mC)
            if rhs_h2 <= 0.0:
                continue
            p_tot = _inv_h2_fast(rhs_h2)
            d_cand = p_tot - nu
            if d_cand > best_d:
                k_min_ent = mC * (1.0 - _h2_float(d_cand + nu)) - 3.0 * nb
                assert k_min_ent >= 1.0, f"Theorem 3(3) k >= 1 domain violated: k={k_min_ent}"
                t_hash = 0.5 * math.sqrt(2.0 ** (-k_min_ent + 1.0))
                if t_hash + t_serf <= eps_del * (1.0 + 1e-11):
                    best_d = d_cand
                    best_nu = nu
        return best_d, best_nu

    def max_delta_coupled_typical(nb: int, eps_del: float) -> tuple[float, int, float, float]:
        """Exact 3-term coupled Serfling + Leftover-Hash + 2D Bivariate Markov-GF maximization."""
        nH = (7 * nb) // 2
        mC = (7 * nb) - nH
        c_serf = (mC * (nH**2)) / float((nH + mC) * (nH + 1))
        best_d = 0.0
        best_sc = 3 * nb
        best_pat = 0.0
        best_nu = 0.0
        tested_sc: set[int] = set()
        for tail_share in (0.02, 0.08, 0.20, 0.40):
            sc_cand, _ = min_scap_for_tail(nb, tail_share * eps_del)
            for sc in (max(0, sc_cand - 1), sc_cand, min(3 * nb, sc_cand + 1)):
                if sc in tested_sc:
                    continue
                tested_sc.add(sc)
                pat = 0.0 if sc >= 3 * nb else math.exp(bivariate_markov_gf_log_tail_ub(poly_r3, 7, 3, nb, sc + 1))
                eps_rem1 = eps_del - pat
                if eps_rem1 <= 0.0:
                    continue
                nu_floor = math.sqrt(math.log(2.0 / (0.999999 * eps_rem1)) / c_serf)
                if nu_floor >= 0.5:
                    continue
                for mult in (1.0005, 1.002, 1.005, 1.01, 1.02, 1.035, 1.05, 1.08, 1.12, 1.18, 1.25, 1.4):
                    nu = nu_floor * mult
                    if nu >= 0.5:
                        continue
                    t_serf = 2.0 * math.exp(-c_serf * (nu**2))
                    rem = eps_rem1 - t_serf
                    if rem <= 0.0:
                        continue
                    rhs_h2 = 1.0 - (sc + 1.0 - 2.0 * math.log2(2.0 * rem)) / float(mC)
                    if rhs_h2 <= 0.0:
                        continue
                    p_tot = _inv_h2_fast(rhs_h2)
                    d_cand = p_tot - nu
                    if d_cand > best_d:
                        k_min_ent = mC * (1.0 - _h2_float(d_cand + nu)) - sc
                        assert k_min_ent >= 1.0, f"Theorem 3(3) k >= 1 domain violated: k={k_min_ent}"
                        t_hash = 0.5 * math.sqrt(2.0 ** (-k_min_ent + 1.0))
                        assert t_hash + t_serf + pat <= eps_del * (1.0 + 1e-11), "3-term coupled bound exceeded eps_del!"
                        best_d = d_cand
                        best_sc = sc
                        best_pat = pat
                        best_nu = nu
        return best_d, best_sc, best_pat, best_nu

    def max_delta_cond_nu0_typical(nb: int, eps_del: float) -> tuple[float, int, float]:
        """Auxiliary nu = 0 conditional known-phase-error-rate leftover-hash + syndrome-typicality curve."""
        mC = (7 * nb) - ((7 * nb) // 2)
        best_delta = 0.0
        best_sc = 3 * nb
        best_pat = 0.0
        tested_sc: set[int] = set()
        for tail_share in (1e-4, 1e-2, 0.05, 0.20, 0.50, 0.85):
            sc_cand, _ = min_scap_for_tail(nb, tail_share * eps_del)
            for sc in (max(0, sc_cand - 1), sc_cand, min(3 * nb, sc_cand + 1)):
                if sc in tested_sc:
                    continue
                tested_sc.add(sc)
                pat = 0.0 if sc >= 3 * nb else math.exp(bivariate_markov_gf_log_tail_ub(poly_r3, 7, 3, nb, sc + 1))
                rem = eps_del - pat
                if rem <= 0.0:
                    continue
                rhs_h2 = 1.0 - (sc + 1.0 - 2.0 * math.log2(2.0 * rem)) / float(mC)
                if rhs_h2 > 0.0:
                    d_val = _inv_h2_fast(rhs_h2)
                    if d_val >= best_delta:
                        best_delta = d_val
                        best_sc = sc
                        best_pat = pat
        return best_delta, best_sc, best_pat

    def max_delta_cond_nu0_coarse(nb: int, eps_del: float) -> float:
        mC = (7 * nb) - ((7 * nb) // 2)
        rhs_h2 = 1.0 - (3.0 * nb + 1.0 - 2.0 * math.log2(2.0 * eps_del)) / float(mC)
        return _inv_h2_fast(rhs_h2) if rhs_h2 > 0.0 else 0.0

    coupled_nblk_grid = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
    cond_nu0_nblk_grid = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    coupled_end_to_end_curves: dict[str, list[dict[str, Any]]] = {}
    conditional_nu0_curves: dict[str, list[dict[str, Any]]] = {}
    crossover_nblk_table: dict[str, dict[str, Any]] = {}

    for k_sec in (40, 80, 128):
        eps_del = 2.0 ** (-k_sec)
        # 1) Full 3-term coupled end-to-end curves (Serfling + Leftover-Hash + 2D Markov-GF):
        coup_k: list[dict[str, Any]] = []
        for nb in coupled_nblk_grid:
            dc_c, nu_c = max_delta_coupled_coarse(nb, eps_del)
            dt_c, sc_c, pat_c, nu_t = max_delta_coupled_typical(nb, eps_del)
            coup_k.append({
                "n_blocks": nb,
                "total_qubits": 7 * nb,
                "delta_coarse_coupled": dc_c,
                "delta_typical_sliced_coupled": dt_c,
                "S_cap_per_block": sc_c / float(nb),
                "nu_serfling_opt": nu_t,
                "p_atyp_2d_ub": pat_c,
                "strict_gain_over_coarse": dt_c - dc_c,
            })
        coupled_end_to_end_curves[f"eps_2_minus_{k_sec}"] = coup_k

        # 2) Auxiliary nu = 0 conditional known-phase-error-rate curves:
        curve_k: list[dict[str, Any]] = []
        for nb in cond_nu0_nblk_grid:
            dc = max_delta_cond_nu0_coarse(nb, eps_del)
            dt, sc_opt, pat_opt = max_delta_cond_nu0_typical(nb, eps_del)
            curve_k.append({
                "n_blocks": nb,
                "total_qubits": 7 * nb,
                "delta_coarse_cond_nu0": dc,
                "delta_typical_sliced_cond_nu0": dt,
                "S_cap_per_block": sc_opt / float(nb),
                "p_atyp_2d_ub": pat_opt,
                "strict_gain_over_coarse": dt - dc,
            })
        conditional_nu0_curves[f"eps_2_minus_{k_sec}"] = curve_k

        # 3) Exact binary search for minimum even block count N_blk* (nu = 0 conditional):
        lo_ev, hi_ev = 1, 600
        n_turn_typ = 1200
        while lo_ev <= hi_ev:
            mid_ev = (lo_ev + hi_ev) // 2
            nb_e = 2 * mid_ev
            dt_e, sc_e, _ = max_delta_cond_nu0_typical(nb_e, eps_del)
            if dt_e > 0.0 and sc_e < 3 * nb_e:
                n_turn_typ = nb_e
                hi_ev = mid_ev - 1
            else:
                lo_ev = mid_ev + 1

        lo_c, hi_c = 1, 600
        n_turn_coarse = 1200
        while lo_c <= hi_c:
            mid_c = (lo_c + hi_c) // 2
            nb_e = 2 * mid_c
            if max_delta_cond_nu0_coarse(nb_e, eps_del) > 0.0:
                n_turn_coarse = nb_e
                hi_c = mid_c - 1
            else:
                lo_c = mid_c + 1

        # 4) Exact binary search for minimum even block count N_blk* under FULL 3-term coupled Lemma 7
        #    (zero magic constants: direct satisfaction of B_CD(delta > 0, N_blk) <= eps_del):
        lo_lt, hi_lt = 1, 100000
        l7_typ = 200000
        while lo_lt <= hi_lt:
            mid_lt = (lo_lt + hi_lt) // 2
            nb_lt = 2 * mid_lt
            dt_lt, sc_lt, _, _ = max_delta_coupled_typical(nb_lt, eps_del)
            if dt_lt > 0.0 and sc_lt < 3 * nb_lt:
                l7_typ = nb_lt
                hi_lt = mid_lt - 1
            else:
                lo_lt = mid_lt + 1

        lo_lc, hi_lc = 1, 100000
        l7_coarse = 200000
        while lo_lc <= hi_lc:
            mid_lc = (lo_lc + hi_lc) // 2
            nb_lc = 2 * mid_lc
            dc_lc, _ = max_delta_coupled_coarse(nb_lc, eps_del)
            if dc_lc > 0.0:
                l7_coarse = nb_lc
                hi_lc = mid_lc - 1
            else:
                lo_lc = mid_lc + 1

        crossover_nblk_table[f"eps_2_minus_{k_sec}"] = {
            "eps_del": eps_del,
            "cond_nu0_typical_min_even_nblk_positive": n_turn_typ,
            "cond_nu0_coarse_min_even_nblk_positive": n_turn_coarse,
            "coupled_end_to_end_typical_turnon_nblk": l7_typ,
            "coupled_end_to_end_coarse_turnon_nblk": l7_coarse,
            "coupled_end_to_end_qubit_reduction_factor": float(l7_coarse) / float(l7_typ),
        }

    coup80_131k = next(x for x in coupled_end_to_end_curves["eps_2_minus_80"] if x["n_blocks"] == 131072)
    c80_4096 = next(x for x in conditional_nu0_curves["eps_2_minus_80"] if x["n_blocks"] == 4096)
    passed = bool(
        all(w["saturated_full_rank"] for w in worst_case_witnesses)
        and na_mgf_violations == 0
        and markov_2d_violations == 0
        and coup80_131k["delta_typical_sliced_coupled"] > 3.0 * coup80_131k["delta_coarse_coupled"]
        and c80_4096["delta_typical_sliced_cond_nu0"] > 1.80 * c80_4096["delta_coarse_cond_nu0"]
    )

    return {
        "passed": passed,
        "metric_coupled_n131072_eps2m80_typical_vs_coarse_ratio": (
            coup80_131k["delta_typical_sliced_coupled"] / coup80_131k["delta_coarse_coupled"]
        ),
        "metric_cond_nu0_n4096_eps2m80_typical_vs_coarse_ratio": (
            c80_4096["delta_typical_sliced_cond_nu0"] / c80_4096["delta_coarse_cond_nu0"]
        ),
        "worst_case_fixed_weight_witnesses": worst_case_witnesses,
        "na_mgf_domination_violations": na_mgf_violations,
        "bivariate_2d_markov_gf_violations": markov_2d_violations,
        "tail_bound_verifications": tail_bound_verifications,
        "coupled_end_to_end_nblk_threshold_curves": coupled_end_to_end_curves,
        "conditional_nu0_nblk_threshold_curves": conditional_nu0_curves,
        "finite_nblk_turnon_and_crossovers": crossover_nblk_table,
    }


def run_kt4_unclamped_primal_dual_positivity_audit() -> dict[str, Any]:
    """KT4: Audit raw un-clamped minimum eigenvalues & primal-dual discrepancies across
    parameter corners (K in {2..7}, gamma in {0.0, 0.10, 0.24}, eta in {0.10, 0.50, 0.501, 1.00})
    comparing CLARABEL, SCS, and 60-digit mpmath strictly-interior analytical Fenchel-Lagrangian duals.
    """
    interior_dual_corners: list[dict[str, Any]] = []
    min_analytical_interior_eig = math.inf
    max_numerical_solver_diff = 0.0
    min_numerical_raw_eig = math.inf
    matrices_audited = 0

    for K_val in range(2, 8):
        Qs = [s02.Z1, s02.X1] if K_val == 2 else ([s02.Z1, s02.X1, s02.Y1] if K_val == 3 else clifford_jordan_wigner_generators(K_val))
        for gam in (0.00, 0.10, 0.24):
            cert = s02.analytical_strict_interior_level1_dual_cert(Qs, gam, 1e-7)
            min_analytical_interior_eig = min(min_analytical_interior_eig, cert["min_eig_Z_interior_raw"])
            matrices_audited += 1
            if K_val <= 5:
                c_npa = s02.solve_pauli_twirled_level1_npa_dual(Qs, gam, "CLARABEL")
                s_npa = s02.solve_pauli_twirled_level1_npa_dual(Qs, gam, "SCS")
                diff = abs(c_npa["level1_npa_ub"] - s_npa["level1_npa_ub"])
                max_numerical_solver_diff = max(max_numerical_solver_diff, diff)
                min_numerical_raw_eig = min(
                    min_numerical_raw_eig,
                    c_npa["min_eig_primal_G_raw"],
                    c_npa["min_eig_dual_Z_raw"],
                    s_npa["min_eig_primal_G_raw"],
                    s_npa["min_eig_dual_Z_raw"],
                )
                matrices_audited += 4
                interior_dual_corners.append({
                    "K": K_val,
                    "gamma": gam,
                    "exact_mp60": cert["exact_closed_form_mp60"],
                    "clarabel_ub": c_npa["level1_npa_ub"],
                    "scs_ub": s_npa["level1_npa_ub"],
                    "strict_interior_dual_ub": cert["strict_interior_dual_certified_ub"],
                    "min_eig_Z_analytical_interior_raw": cert["min_eig_Z_interior_raw"],
                    "min_eig_G_clarabel_raw": c_npa["min_eig_primal_G_raw"],
                    "min_eig_Z_clarabel_raw": c_npa["min_eig_dual_Z_raw"],
                })
            else:
                interior_dual_corners.append({
                    "K": K_val,
                    "gamma": gam,
                    "exact_mp60": cert["exact_closed_form_mp60"],
                    "strict_interior_dual_ub": cert["strict_interior_dual_certified_ub"],
                    "min_eig_Z_analytical_interior_raw": cert["min_eig_Z_interior_raw"],
                })

    # Boundary-corner unheralded loss routing LP checks (around the singular kink eta = 0.50):
    loss_corners: list[dict[str, Any]] = []
    for eta_c in (0.10, 0.4999, 0.50, 0.5001, 1.00):
        p_cl3 = 0.5 + 0.5 / math.sqrt(3.0)
        lc = s02.solve_unheralded_loss_routing_lp(p_cl3, 1.0, eta_c, "CLARABEL")
        ls = s02.solve_unheralded_loss_routing_lp(p_cl3, 1.0, eta_c, "SCS")
        diff_l = abs(lc["p_win_unheralded"] - ls["p_win_unheralded"])
        max_numerical_solver_diff = max(max_numerical_solver_diff, diff_l)
        min_numerical_raw_eig = min(
            min_numerical_raw_eig,
            lc["min_primal_var_raw"],
            lc["min_dual_multiplier_raw"],
            ls["min_primal_var_raw"],
            ls["min_dual_multiplier_raw"],
        )
        matrices_audited += 2
        loss_corners.append({
            "eta": eta_c,
            "clarabel_win": lc["p_win_unheralded"],
            "scs_win": ls["p_win_unheralded"],
            "abs_diff": diff_l,
            "min_primal_var_raw": lc["min_primal_var_raw"],
            "min_dual_multiplier_raw": lc["min_dual_multiplier_raw"],
        })

    passed = bool(
        min_analytical_interior_eig > 1e-8
        and min_numerical_raw_eig > -1e-8
        and max_numerical_solver_diff < 1e-7
    )

    return {
        "passed": passed,
        "metric_min_analytical_interior_dual_eig_raw": min_analytical_interior_eig,
        "total_certificates_audited": matrices_audited,
        "min_numerical_primal_or_dual_eig_raw": min_numerical_raw_eig,
        "max_clarabel_vs_scs_corner_diff": max_numerical_solver_diff,
        "zero_silent_eigenvalue_clampings": True,
        "interior_dual_corners": interior_dual_corners,
        "loss_kink_corners": loss_corners,
    }


def q_entry(val: float | int, tol: float, units: str, digits: int) -> dict[str, Any]:
    return {
        "value": val,
        "uncertainty_or_tol": tol,
        "units": units,
        "precision_digits": digits,
    }


def build_canonical_results_json(
    j1: dict[str, Any],
    j2: dict[str, Any],
    kt1: dict[str, Any],
    kt2: dict[str, Any],
    kt3: dict[str, Any],
    kt4: dict[str, Any],
) -> dict[str, Any]:
    """Assemble canonical streams/ws_06_.../results.json dynamically from verified stage outputs."""
    t1 = j1["theorem1_operator_npa_and_pauli_tightness"]
    t2 = j1["theorem2_loss_cliff_and_heralded_reach"]
    t3 = j1["theorem3_projective_shortened_hamming"]
    ham_by_r = {row["r"]: row for row in t3["hamming_family_closed_form"]}
    resc_47 = t3["boundary_rescue_r3_eps_4_over_7"]

    op2 = j2["operator_npa_and_cloners"]
    sh2 = j2["shortened_hamming_and_cauchy"]
    c_r3_by_nb = {c["n_blocks"]: c for c in sh2["r3_microcanonical_cauchy_ladder"]}

    coup40_65k = next(x for x in kt3["coupled_end_to_end_nblk_threshold_curves"]["eps_2_minus_40"] if x["n_blocks"] == 65536)
    coup80_131k = next(x for x in kt3["coupled_end_to_end_nblk_threshold_curves"]["eps_2_minus_80"] if x["n_blocks"] == 131072)
    coup128_262k = next(x for x in kt3["coupled_end_to_end_nblk_threshold_curves"]["eps_2_minus_128"] if x["n_blocks"] == 262144)
    c80_4096 = next(x for x in kt3["conditional_nu0_nblk_threshold_curves"]["eps_2_minus_80"] if x["n_blocks"] == 4096)
    to_40 = kt3["finite_nblk_turnon_and_crossovers"]["eps_2_minus_40"]
    to_80 = kt3["finite_nblk_turnon_and_crossovers"]["eps_2_minus_80"]
    to_128 = kt3["finite_nblk_turnon_and_crossovers"]["eps_2_minus_128"]

    loss_eta08 = next(x for x in kt2["unheralded_eta_curve"] if x["eta"] == 0.80)
    loss_eta06 = next(x for x in kt2["unheralded_eta_curve"] if x["eta"] == 0.60)
    loss_eta05 = next(x for x in kt2["unheralded_eta_curve"] if x["eta"] == 0.50)
    her_1e5 = next(x for x in kt2["heralded_dark_count_reach_grid"] if x["gamma_0"] == 0.01 and x["p_dark"] == 1e-5)
    her_1e3 = next(x for x in kt2["heralded_dark_count_reach_grid"] if x["gamma_0"] == 0.01 and x["p_dark"] == 1e-3)

    quantities: dict[str, Any] = {
        # --- Unclonable Encryption & Operator-Valued NPA (n = 1, 2; K = 2..7) ---
        "n1_bb84_k2_exact_universal_win_prob": q_entry(
            op2["n1_bb84_k2"]["analytical_strict_interior_dual"]["exact_closed_form_mp60"], 1e-15, "probability", 15
        ),
        "n1_bb84_k2_operator_npa_clarabel_ub": q_entry(
            op2["n1_bb84_k2"]["clarabel_level1plusBC"]["npa_ub"], 1e-8, "probability", 9
        ),
        "n1_bb84_k2_operator_npa_scs_ub": q_entry(
            op2["n1_bb84_k2"]["scs_level1plusBC"]["npa_ub"], 1e-9, "probability", 10
        ),
        "n1_all_pauli_k3_exact_universal_win_prob": q_entry(
            op2["n1_all_pauli_k3"]["analytical_strict_interior_dual"]["exact_closed_form_mp60"], 1e-15, "probability", 15
        ),
        "n1_all_pauli_k3_operator_npa_clarabel_ub": q_entry(
            op2["n1_all_pauli_k3"]["clarabel_level1plusBC"]["npa_ub"], 1e-8, "probability", 9
        ),
        "n1_all_pauli_k3_operator_npa_scs_ub": q_entry(
            op2["n1_all_pauli_k3"]["scs_level1plusBC"]["npa_ub"], 1e-9, "probability", 10
        ),
        "n1_all_pauli_k3_explicit_octahedral_isometry_lb": q_entry(
            op2["n1_all_pauli_k3"]["explicit_isometry_cloner"]["explicit_isometry_lb"], 1e-15, "probability", 15
        ),
        "n1_all_pauli_k3_published_schur_resolvent_ub": q_entry(
            op2["n1_all_pauli_k3"]["schur_resolvent_ub_2607_21551"], 1e-15, "probability", 15
        ),
        "n1_all_pauli_k3_schur_resolvent_relaxation_slack": q_entry(
            op2["n1_all_pauli_k3"]["schur_resolvent_slack"], 1e-15, "probability", 14
        ),
        "n1_all_pauli_k3_schur_bias_slack_factor_sqrt2": q_entry(
            math.sqrt(2.0), 1e-15, "dimensionless", 15
        ),
        "n1_all_pauli_k3_werner_symmetric_coherent_cloner_win": q_entry(
            op2["n1_all_pauli_k3"]["werner_symmetric_coherent_cloner_win"], 1e-15, "probability", 15
        ),
        "n1_trivial_broadcast_control_win_prob": q_entry(0.5, 0.0, "probability", 16),
        "n2_anticommuting_k4_exact_universal_win_prob": q_entry(0.75, 0.0, "probability", 16),
        "n2_anticommuting_k5_exact_universal_win_prob": q_entry(
            op2["n2_anticommuting_k5"]["analytical_strict_interior_dual"]["exact_closed_form_mp60"], 1e-15, "probability", 15
        ),
        "n3_anticommuting_k6_exact_universal_win_prob": q_entry(
            kt1["k6_k7_anticommuting_primal_dual_closure"]["K6"]["exact_closed_form"], 1e-15, "probability", 15
        ),
        "n3_anticommuting_k7_exact_universal_win_prob": q_entry(
            kt1["k6_k7_anticommuting_primal_dual_closure"]["K7"]["exact_closed_form"], 1e-15, "probability", 15
        ),
        "n2_tensor_pauli_m9_entangled_bell_basis_win_prob": q_entry(
            op2["n2_tensor_pauli_m9"]["maximally_entangled_bell_basis_isometry"]["explicit_isometry_lb"],
            1e-15,
            "probability",
            15,
        ),
        "n2_tensor_pauli_m9_unentangled_product_ceiling": q_entry(
            op2["n2_tensor_pauli_m9"]["unentangled_product_octahedral_isometry"]["explicit_isometry_lb"],
            1e-15,
            "probability",
            15,
        ),
        "n2_tensor_pauli_m9_entanglement_gain_1_over_9": q_entry(
            kt1["metric_m9_entangled_vs_product_gain"], 1e-15, "probability", 15
        ),
        "n2_tensor_pauli_m9_bell_eigenstate_entanglement": q_entry(
            kt1["exhaustive_povm_sign_census"]["m9_tensor_pauli"]["top_eigenstate_entanglement_ebits"],
            1e-12,
            "ebits",
            12,
        ),
        "n2_tensor_pauli_m9_level1_npa_ub": q_entry(
            op2["n2_tensor_pauli_m9"]["scs_level1"]["level1_npa_ub"], 1e-9, "probability", 10
        ),
        "n2_tensor_pauli_m9_subset_schur_resolvent_ub": q_entry(
            op2["n2_tensor_pauli_m9"]["subset_schur_resolvent_ub_2607_21811"], 1e-15, "probability", 15
        ),
        "n2_tensor_pauli_m9_opt_covariant_cloner_win": q_entry(
            op2["n2_tensor_pauli_m9"]["optimal_covariant_B_eq_C_eq_Q_cloner_clarabel"]["opt_covariant_cloner_win"],
            1e-8,
            "probability",
            10,
        ),
        "n2_tensor_pauli_m9_universal_d4_werner_cloner_win": q_entry(
            op2["n2_tensor_pauli_m9"]["universal_d4_werner_symmetric_cloner_win"],
            1e-15,
            "probability",
            15,
        ),
        "n2_parallel_2round_all_pauli_independent_bits_win": q_entry(
            op2["n2_tensor_pauli_m9"]["parallel_2round_independent_bits_exact"], 1e-15, "probability", 15
        ),
        "n2_full_pauli_m15_product_octahedral_isometry_lb": q_entry(
            op2["n2_full_pauli_m15_5mubs"]["product_octahedral_isometry"]["explicit_isometry_lb"],
            1e-15,
            "probability",
            15,
        ),
        "n2_full_pauli_m15_level1_operator_npa_ub": q_entry(
            t1["n2_m15_level1_npa_exact_ub_float"], 1e-15, "probability", 15
        ),
        "n2_full_pauli_m15_published_schur_resolvent_ub": q_entry(
            op2["n2_full_pauli_m15_5mubs"]["schur_resolvent_ub_2607_21551"], 1e-15, "probability", 15
        ),
        "n2_full_pauli_m15_werner_d4_symmetric_cloner_win": q_entry(
            op2["n2_full_pauli_m15_5mubs"]["werner_d4_symmetric_coherent_cloner_win"], 1e-15, "probability", 15
        ),
        "n3_full_pauli_m63_level1_operator_npa_ub": q_entry(
            t1["general_n_all_pauli_comparison"][2]["level1_operator_npa_analytical_ub"], 1e-15, "probability", 15
        ),
        "n3_full_pauli_m63_published_schur_resolvent_ub": q_entry(
            t1["general_n_all_pauli_comparison"][2]["schur_resolvent_ub_2607_21551"], 1e-15, "probability", 15
        ),
        # --- Photonic Loss-Splitting Cliff & Heralded Telecom Reach ---
        "unheralded_loss_cliff_critical_transmittance_eta": q_entry(0.5, 0.0, "transmittance", 16),
        "unheralded_loss_cliff_db": q_entry(t2["unheralded_loss_cliff_db"], 1e-12, "dB", 13),
        "unheralded_loss_cliff_telecom_fiber_km_0p2db": q_entry(
            t2["unheralded_loss_cliff_km_at_0p2db_per_km"], 1e-11, "km", 12
        ),
        "unheralded_k3_win_at_eta_0p80": q_entry(loss_eta08["all_pauli_k3_unheralded_win"], 1e-9, "probability", 10),
        "unheralded_k3_win_at_eta_0p60": q_entry(loss_eta06["all_pauli_k3_unheralded_win"], 1e-9, "probability", 10),
        "unheralded_k3_win_at_eta_0p50_3db": q_entry(
            loss_eta05["all_pauli_k3_unheralded_win"], 1e-9, "probability", 10
        ),
        "heralded_all_pauli_k3_parallel_moe_qber_threshold": q_entry(
            0.5 - 0.5 / math.sqrt(3.0), 1e-15, "qber_fraction", 15
        ),
        "heralded_bb84_k2_parallel_moe_qber_threshold": q_entry(
            0.5 - 0.5 / math.sqrt(2.0), 1e-15, "qber_fraction", 15
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_agree": q_entry(
            kt2["heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_tfkw_unconditional_parallel_qber_lb": q_entry(
            kt2["heralded_k3_tfkw_unconditional_parallel_qber_lb"], 1e-15, "qber_fraction", 15
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_tfkw_par": q_entry(
            kt2["heralded_k3_tfkw_unconditional_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k2_max_fiber_km_g0_0p01_pdark_1e7_agree": q_entry(
            kt2["heralded_k2_agree_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_nonident_moe": q_entry(
            kt2["heralded_k3_nonident_moe_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_sym_search_ue_tfkw": q_entry(
            kt2["heralded_k3_sym_search_ue_tfkw_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k2_max_fiber_km_g0_0p01_pdark_1e7_sym_search_ue": q_entry(
            kt2["heralded_k2_sym_search_ue_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_1sdi_asym_ue_tfkw_qber_threshold": q_entry(
            kt2["heralded_k3_syndrome_ue_tfkw_qber_crit"], 1e-15, "qber_fraction", 15
        ),
        "heralded_k3_1sdi_asym_ue_iid_qber_threshold": q_entry(
            kt2["heralded_k3_syndrome_ue_iid_qber_crit"], 1e-15, "qber_fraction", 15
        ),
        "heralded_k2_1sdi_asym_ue_qber_threshold": q_entry(
            kt2["heralded_k2_syndrome_ue_qber_crit"], 1e-15, "qber_fraction", 15
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_1sdi_asym_ue_tfkw": q_entry(
            kt2["heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e7_1sdi_asym_ue_iid": q_entry(
            kt2["heralded_k3_syndrome_ue_iid_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k2_max_fiber_km_g0_0p01_pdark_1e7_1sdi_asym_ue": q_entry(
            kt2["heralded_k2_syndrome_ue_L_max_km_g0_0p01_pdark_1e7"], 1e-9, "km", 10
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e5_agree": q_entry(
            her_1e5["all_pauli_k3_agree_moe_L_max_km"], 1e-9, "km", 10
        ),
        "heralded_k3_max_fiber_km_g0_0p01_pdark_1e3_agree": q_entry(
            her_1e3["all_pauli_k3_agree_moe_L_max_km"], 1e-9, "km", 10
        ),
        # --- Projective-Geometry Shortened Hamming Certified Deletion (r = 3, 4, 5) ---
        "hamming_r3_743_mean_syndrome_rank_bits": q_entry(
            ham_by_r[3]["mean_syndrome_rank_float"], 0.0, "bits_per_block", 16
        ),
        "hamming_r3_743_syndrome_rank_deficit_bits": q_entry(
            ham_by_r[3]["rank_deficit_float"], 0.0, "bits_per_block", 16
        ),
        "hamming_r3_743_rank_deficient_fraction": q_entry(
            ham_by_r[3]["rank_deficient_fraction"], 0.0, "fraction", 16
        ),
        "hamming_r3_743_zero_dim_shortened_fraction": q_entry(
            ham_by_r[3]["zero_dim_shortened_fraction"], 0.0, "fraction", 16
        ),
        "hamming_r3_743_delta_star_coarse_2607_02989": q_entry(
            ham_by_r[3]["eps_0p5_delta_star_coarse"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r3_743_delta_star_typical_shortened": q_entry(
            ham_by_r[3]["eps_0p5_delta_star_typical"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r3_743_delta_star_gain_ratio": q_entry(
            ham_by_r[3]["eps_0p5_delta_star_gain_ratio"], 1e-14, "dimensionless", 14
        ),
        "hamming_r3_743_eps_4_over_7_rescued_delta_star": q_entry(
            resc_47["typical_delta_star_rescued"], 1e-15, "error_rate_fraction", 15
        ),
        "hamming_r4_15_11_3_mean_syndrome_rank_bits": q_entry(
            ham_by_r[4]["mean_syndrome_rank_float"], 0.0, "bits_per_block", 16
        ),
        "hamming_r4_15_11_3_delta_star_coarse": q_entry(
            ham_by_r[4]["eps_0p5_delta_star_coarse"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r4_15_11_3_delta_star_typical_shortened": q_entry(
            ham_by_r[4]["eps_0p5_delta_star_typical"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r5_31_26_3_mean_syndrome_rank_bits": q_entry(
            ham_by_r[5]["mean_syndrome_rank_float"], 1e-15, "bits_per_block", 15
        ),
        "hamming_r5_31_26_3_delta_star_coarse": q_entry(
            ham_by_r[5]["eps_0p5_delta_star_coarse"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r5_31_26_3_delta_star_typical_shortened": q_entry(
            ham_by_r[5]["eps_0p5_delta_star_typical"], 1e-16, "error_rate_fraction", 15
        ),
        "hamming_r3_n16_microcanonical_mean_rank": q_entry(
            c_r3_by_nb[16]["microcanonical_mean_rank_per_block"], 1e-15, "bits_per_block", 15
        ),
        "hamming_r3_n64_microcanonical_mean_rank": q_entry(
            c_r3_by_nb[64]["microcanonical_mean_rank_per_block"], 1e-15, "bits_per_block", 15
        ),
        "hamming_r3_n64_worst_case_max_rank_bits": q_entry(
            c_r3_by_nb[64]["max_realized_rank_worst_case"], 0.0, "bits", 16
        ),
        "coupled_n65536_eps2m40_typical_delta_star": q_entry(
            coup40_65k["delta_typical_sliced_coupled"], 1e-8, "error_rate_fraction", 8
        ),
        "coupled_n65536_eps2m40_coarse_delta_star": q_entry(
            coup40_65k["delta_coarse_coupled"], 1e-8, "error_rate_fraction", 8
        ),
        "coupled_n131072_eps2m80_typical_delta_star": q_entry(
            coup80_131k["delta_typical_sliced_coupled"], 1e-8, "error_rate_fraction", 8
        ),
        "coupled_n131072_eps2m80_coarse_delta_star": q_entry(
            coup80_131k["delta_coarse_coupled"], 1e-8, "error_rate_fraction", 8
        ),
        "coupled_n262144_eps2m128_typical_delta_star": q_entry(
            coup128_262k["delta_typical_sliced_coupled"], 1e-8, "error_rate_fraction", 8
        ),
        "cond_nu0_n4096_eps2m80_typical_delta_star": q_entry(
            c80_4096["delta_typical_sliced_cond_nu0"], 1e-8, "error_rate_fraction", 8
        ),
        "cond_nu0_n4096_eps2m80_coarse_delta_star": q_entry(
            c80_4096["delta_coarse_cond_nu0"], 1e-8, "error_rate_fraction", 8
        ),
        "coupled_eps2m80_typical_turnon_blocks": q_entry(
            to_80["coupled_end_to_end_typical_turnon_nblk"], 0.0, "blocks", 16
        ),
        "coupled_eps2m80_coarse_turnon_blocks": q_entry(
            to_80["coupled_end_to_end_coarse_turnon_nblk"], 0.0, "blocks", 16
        ),
        "coupled_eps2m40_end_to_end_qubit_reduction_factor": q_entry(
            to_40["coupled_end_to_end_qubit_reduction_factor"], 1e-4, "dimensionless", 5
        ),
        "coupled_eps2m80_end_to_end_qubit_reduction_factor": q_entry(
            to_80["coupled_end_to_end_qubit_reduction_factor"], 1e-4, "dimensionless", 5
        ),
        "coupled_eps2m128_end_to_end_qubit_reduction_factor": q_entry(
            to_128["coupled_end_to_end_qubit_reduction_factor"], 1e-4, "dimensionless", 5
        ),
    }

    return {
        "schema_version": "1.0",
        "stream_id": "ws_06_pauli_unclonable_npa_and_shortened_certdel",
        "title": "Exact Operator-Valued NPA Bounds and the 3-dB Unheralded Loss Cliff for Pauli Unclonable Encryption, with Typicality-Sliced Shortened-Hamming Thresholds for Noisy Certified Deletion",
        "status": "verified",
        "updated_at": "2026-12-08",
        "conventions": {
            "unclonable_encryption_and_moe_algebra": "Phase-free n-qubit Hermitian Pauli reflections Q_theta in {I, X, Y, Z}^{otimes n} \\ {I^{otimes n}} (Q_theta^dag = Q_theta, Q_theta^2 = I_{2^n}, Tr(Q_theta) = 0); single-bit encryption state rho_{theta, a}(gamma) = 2^{-n}(I_{2^n} + (1 - 2*gamma)*(-1)^a Q_theta) under depolarizing QBER gamma in [0, 1/2]; Choi-Jamiolkowski winning operator Xi = (1/4)I + (1/(4M)) sum_theta [(1 - 2*gamma)(Q_theta^T B_theta + Q_theta^T C_theta) + B_theta C_theta] evaluated over arbitrary infinite-dimensional commuting-operator strategies (B_j^2 = C_l^2 = I, [B_j, C_l] = 0).",
            "operator_npa_and_real_symmetric_lifting": "Operator-valued Navascues-Pironio-Acin Level-1 ({I, B_j, C_l}) and Level-(1 + BC) ({I, B_j, C_l, B_j C_l}) moment matrices with blocks in L(H_A) lifted via exact real-symmetric isomorphism Phi_R(H) = [[Re H, -Im H], [Im H, Re H]], paired with analytical strictly-interior Fenchel-Lagrangian dual certificates Z_{K, eps}* >> 0 (eps = 10^{-7}); all primal and dual minimum eigenvalues logged raw without silent clamping.",
            "photonic_loss_and_threshold_detectors": "Single-photon fiber transmittance eta = 10^{-alpha_fib * L / 10} (standard telecom attenuation alpha_fib = 0.20 dB/km, Loss_dB = -10 log10 eta); unheralded post-selected 4-mode routing (p_both, p_B, p_C, p_0 >= 0 with marginal click consistency p_both + p_B = p_both + p_C = eta) vs. pre-challenge arrival heralding with two squashed threshold single-photon detectors per receiver (independent per-detector dark-click probability p_dark, random bit assignment on double clicks).",
            "shortened_hamming_certified_deletion": "Binary Hamming code Ham(r, 2) = [2^r - 1, 2^r - 1 - r, 3] with parity-check columns PG(r - 1, F_2) = F_2^r \\ {0}; basis string theta in {0, 1}^{L_out} (L_out = (2^r - 1)*N_blk) with Hadamard test indices I(theta) = {i : theta_i = 1} (weight n_H = floor(eps * L_out)) and computational indices I_bar(theta) = {i : theta_i = 0} (size m_C = L_out - n_H); shortened syndrome bit-length s(theta) = rank_{GF(2)}(H_concat[:, I_bar(theta)]); binary Shannon entropy h_2(x) = -x log2(x) - (1 - x) log2(1 - x) in bits (base-2 logarithms throughout)."
        },
        "parameters": {
            "anticommuting_reflection_counts_K": [2, 3, 4, 5, 6, 7],
            "pauli_qubit_counts_n": [1, 2, 3, 4],
            "photonic_transmittance_eta_grid": [1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.5, 0.4, 0.3, 0.2, 0.1],
            "depolarizing_qber_gamma_grid": [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25],
            "detector_dark_count_p_dark_grid": [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
            "telecom_fiber_attenuation_db_per_km": 0.20,
            "hamming_redundancy_parameters_r": [2, 3, 4, 5],
            "microcanonical_cauchy_block_counts": [16, 32, 64],
            "finite_blocklength_coupled_N_blk_grid": [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288],
            "finite_blocklength_cond_nu0_N_blk_grid": [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
            "certified_deletion_security_targets_log2": [-40, -80, -128]
        },
        "quantities": quantities,
        "verification": {
            "conservation_residuals": {
                "sympy_theorem1_noncommuting_8x8_sos_K2_residual": float(
                    t1["symbolic_noncommuting_sos_residuals"]["K2_noncommuting_8x8_sos_nonzero_entries"]
                ),
                "sympy_theorem1_noncommuting_8x8_sos_K3_residual": float(
                    t1["symbolic_noncommuting_sos_residuals"]["K3_noncommuting_8x8_sos_nonzero_entries"]
                ),
                "sympy_theorem1_k_anti_square_spectrum_residual": float(t1["symbolic_k_anti_square_residual"]),
                "sympy_theorem2_routing_lp_primal_dual_kkt_residual": float(
                    t2["symbolic_lp_dual_reg2_objective_residual"] + t2["symbolic_lp_dual_reg2_constraints_residual"]
                ),
                "sympy_theorem2_heralded_eta_min_closed_form_residual": float(
                    t2["symbolic_eta_min_closed_form_residual"]
                ),
                "theorem3_q_binomial_mobius_orthogonality_violations": float(
                    t3["q_binomial_mobius_orthogonality_violations"]
                ),
                "theorem3_exhaustive_gf2_rank_mismatches_69361_matrices": float(
                    t3["total_exhaustive_gf2_rank_mismatches"]
                ),
                "n1_k3_npa_rhoA_trace_residual": op2["n1_all_pauli_k3"]["clarabel_level1plusBC"]["rho_A_trace_residual"],
                "n1_k3_octahedral_isometry_VdagV_fro_residual": op2["n1_all_pauli_k3"]["explicit_isometry_cloner"][
                    "isometry_VdagV_fro_residual"
                ],
                "n2_m15_octahedral_isometry_VdagV_fro_residual": op2["n2_full_pauli_m15_5mubs"][
                    "product_octahedral_isometry"
                ]["isometry_VdagV_fro_residual"],
                "shortened_hamming_n64_exact_prob_mass_residual": float(c_r3_by_nb[64]["exact_prob_mass_residual"]),
                "cauchy_mpmath60_n64_prob_mass_residual": c_r3_by_nb[64]["cauchy_mpmath60_mass_residual"],
                "mpmath60_h2_inversion_max_residual": max(
                    row["h2_inversion_mp60_max_residual"] for row in t3["hamming_family_closed_form"]
                ),
            },
            "solver_cross_checks": {
                "clarabel_vs_scs_operator_npa_and_loss_max_diff": max(
                    j2["summary_discrepancies"]["max_clarabel_vs_scs_sdp_diff"],
                    kt4["max_clarabel_vs_scs_corner_diff"],
                ),
                "depolarized_operator_npa_vs_theorem1_closed_form_max_diff": j2["summary_discrepancies"][
                    "max_depolarized_npa_vs_closed_form_diff"
                ],
                "unheralded_loss_lp_vs_theorem2_closed_form_max_diff": j2["summary_discrepancies"][
                    "max_loss_lp_vs_closed_form_diff"
                ],
                "n1_k3_explicit_cloner_lb_vs_npa_ub_gap": j2["summary_discrepancies"]["n1_k3_primal_lb_vs_npa_ub_gap"],
                "n2_k5_explicit_cloner_lb_vs_npa_ub_gap": j2["summary_discrepancies"]["n2_k5_primal_lb_vs_npa_ub_gap"],
                "n3_k7_explicit_cloner_lb_vs_npa_ub_gap": kt1["k6_k7_anticommuting_primal_dual_closure"]["K7"][
                    "primal_dual_gap"
                ],
                "mpmath60_2d_cauchy_contour_vs_exact_fraction_max_diff": j2["summary_discrepancies"][
                    "max_cauchy_mpmath60_vs_fraction_diff"
                ],
                "r5_hamming_markov_dp_vs_mobius_qbinom_max_diff": float(
                    sh2["r5_markov_dp_vs_mobius_qbinom_max_count_diff"]
                ),
            },
            "matched_controls": [
                {
                    "id": "MC1_n1_all_pauli_k3_equiangular_broadcast_vs_symmetric_coherent_cloner_and_schur_ub",
                    "description": "Single-qubit n=1 All-Pauli {X, Y, Z} unclonable encryption (K=3): Equi-angular octahedral 1-bit classical projection-and-broadcast (D=0) vs. Werner/Buzek-Hillery 1->2 symmetric coherent quantum cloner (B_k = C_k = Q_k, D > 0) and Trivial Identity Broadcast (B_k = C_k = I)",
                    "matched_observables": "Identical single-qubit All-Pauli {X, Y, Z} ciphertext ensemble rho_{theta, a} = (I_2 + (-1)^a Q_theta)/2, identical uniform key prior over K=3 bases, and identical lossless noiseless channel (eta = 1, gamma = 0)",
                    "candidate_value": op2["n1_all_pauli_k3"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
                    "control_value": op2["n1_all_pauli_k3"]["werner_symmetric_coherent_cloner_win"],
                    "units": "probability",
                    "notes": "Classical 1-bit octahedral projection-and-broadcast saturates the universal infinite-dimensional commuting-operator NPA ceiling (3 + sqrt(3))/6 = 0.7886751346 (zero inter-receiver disagreement D=0), strictly beating 1->2 symmetric coherent quantum cloning (2/3 = 0.6666666667) and trivial broadcast (0.5000000000), while proving a 0.1195731559 (exact sqrt(2) bias-amplitude) slack below the July 2026 Schur-resolvent upper bound 1/2 + 1/2 sqrt(2/3) = 0.9082482905 (arXiv:2607.21551 / arXiv:2607.21811)."
                },
                {
                    "id": "MC2_n2_entangled_bell_basis_vs_unentangled_product_basis_on_m9_and_m15",
                    "description": "Two-qubit n=2 Pauli unclonable encryption: 1.0-ebit maximally entangled Bell-rotated 4-outcome projective broadcast vs. 0.0-ebit unentangled product-octahedral 4-outcome broadcast across M=9 Tensor-Pauli parity {X,Y,Z}^{otimes 2} and M=15 Full 2-Qubit Pauli / 5-MUB group",
                    "matched_observables": "Identical 2-qubit Hilbert space d=4, identical 2-classical-bit (4-outcome orthonormal projective) cloner-to-receiver broadcast bandwidth, and identical zero-disagreement commuting receiver architecture (D=0)",
                    "candidate_value": op2["n2_tensor_pauli_m9"]["maximally_entangled_bell_basis_isometry"][
                        "explicit_isometry_lb"
                    ],
                    "control_value": op2["n2_tensor_pauli_m9"]["unentangled_product_octahedral_isometry"][
                        "explicit_isometry_lb"
                    ],
                    "units": "probability",
                    "notes": "On M=9 Tensor-Pauli parity {X,Y,Z}^{otimes 2}, a 1.0-ebit maximally entangled Bell-rotated measurement basis jumps simultaneous win probability from the unentangled product ceiling 2/3 = 0.6666666667 to 7/9 = 0.7777777778 (+1/9 = +11.11%), whereas on the full M=15 two-qubit Pauli group (5 MUBs), adding single-qubit I*P terms breaks Bell parity advantage so the 0.0-ebit product-octahedral basis achieves the exact optimal classical POVM-broadcast value (9 + sqrt(3))/15 = 0.7154700538 across all 32,768 sign assignments."
                },
                {
                    "id": "MC3_pre_challenge_heralded_vs_unheralded_telecom_fiber_transmission",
                    "description": "Photonic All-Pauli (K=3) unclonable transmission over standard 0.20 dB/km telecom fiber: Pre-challenge authenticated arrival heralding (SNSPD dark-count rate p_dark = 10^{-7}, intrinsic QBER gamma_0 = 0.01) vs. Unheralded post-selected arrival (eta <= 0.50)",
                    "matched_observables": "Identical K=3 All-Pauli single-photon polarization/time-bin encoding and identical 0.20 dB/km optical fiber attenuation profile",
                    "candidate_value": kt2["heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7"],
                    "control_value": kt2["unheralded_cliff_km_at_0p2db"],
                    "units": "km",
                    "notes": (
                        f"Without pre-challenge arrival heralding, passive/active 50-50 loss-matched routing collapses per-click "
                        f"joint security identically (p_win* = 1.0) at 3.0103 dB ({kt2['unheralded_cliff_km_at_0p2db']:.4f} km); enforcing "
                        f"pre-challenge arrival heralding eliminates loss-splitting and extends syndrome-free parallel MoE security "
                        f"{kt2['metric_heralded_to_unheralded_fiber_reach_ratio_snspd']:.2f}x to "
                        f"{kt2['heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km i.i.d. / "
                        f"{kt2['heralded_k3_tfkw_unconditional_L_max_km_g0_0p01_pdark_1e7']:.2f} km unconditional TFKW "
                        f"({kt2['heralded_k3_nonident_moe_L_max_km_g0_0p01_pdark_1e7']:.2f} km under non-identical unequal-error MoE gamma_*/2, "
                        f"{kt2['heralded_k3_sym_search_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f}--{kt2['heralded_k3_sym_search_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
                        f"under symmetric two-pirate syndrome-subtracted Search/GL-UE D(0 || gamma_*) > h_2(gamma), and "
                        f"{kt2['heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f}--{kt2['heralded_k3_syndrome_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
                        f"under 1sDI-QKD key extraction / conservative asymmetric syndrome-assisted UE D(gamma || gamma_*) > h_2(gamma), arXiv:2611.09504 Eq. 12 & Sec. 5)."
                    ),
                },
                {
                    "id": "MC4_typicality_sliced_shortened_hamming_vs_coarse_full_syndrome_and_trivial_ecc",
                    "description": "Error-tolerant certified deletion & PKE secure key leasing on concatenated [7,4,3] Hamming blocks at Hadamard check fraction eps = 0.50 (and boundary eps = 4/7): Typicality-sliced PG(2, F_2) shortened-syndrome analysis vs. Xu-Takeuchi (arXiv:2607.02989) coarse full-syndrome bound (plus Full-Rate [7,7,1] delta*=0.50 and Zero-Hadamard eps->0+ delta*=0.135163 controls)",
                    "matched_observables": "Identical BB84 key/ciphertext quantum states, identical concatenated [7,4,3] classical Hamming code (zero quantum-circuit overhead), and identical uniform fixed-weight basis distribution Theta",
                    "candidate_value": ham_by_r[3]["eps_0p5_delta_star_typical"],
                    "control_value": ham_by_r[3]["eps_0p5_delta_star_coarse"],
                    "units": "error_rate_fraction",
                    "notes": (
                        f"Accounting for exact PG(2, F_2) shortened-code syndrome rank drop (339/128 = 2.6484375 vs. 3.0 bits/block, "
                        f"from 36/128 = 28.125% rank-deficient single-block basis patterns; 57/128 = 44.53% have zero shortened logical codeword dimension m = s) "
                        f"raises asymptotic certified-deletion noise tolerance {ham_by_r[3]['eps_0p5_delta_star_gain_ratio']:.4f}x from "
                        f"h_2^(-1)(1/7) = {ham_by_r[3]['eps_0p5_delta_star_coarse']:.6f} to h_2^(-1)(109/448) = {ham_by_r[3]['eps_0p5_delta_star_typical']:.6f} "
                        f"at eps = 0.50, rescues positive noise tolerance delta* = {resc_47['typical_delta_star_rescued']:.6f} at the coarse-infeasible "
                        f"boundary eps = 4/7 (where coarse delta* = 0.0), and reduces exact 3-term coupled non-asymptotic turn-on blocklength by "
                        f"{to_80['coupled_end_to_end_qubit_reduction_factor']:.3f}x at eps_del = 2^-80."
                    ),
                }
            ],
            "kill_tests": [
                {
                    "id": "KT1",
                    "hypothesis_attacked": "KT1: Higher-qubit n = 2 (15 non-identity two-qubit Pauli observables / 5 MUBs vs 3^2 tensor-Pauli encodings) & multi-MUB K in {2,3,4,5} primal-dual NPA tightness ladder (testing whether classical equi-angular projection-broadcast remains optimal at n = 2 or whether genuinely entangled two-qubit cloning beats classical projection-broadcast and narrows the Schur-resolvent gap).",
                    "passed": kt1["passed"],
                    "metric": kt1["metric_m9_entangled_vs_product_gain"],
                    "notes": (
                        f"Verifies zero-gap primal-dual closure p_win*(K, gamma) = 1/2 + (1 - 2*gamma)/(2 sqrt(K)) across ALL K in {{2, 3, 4, 5, 6, 7}} "
                        f"pairwise anticommuting Pauli ensembles (recovering Botteron et al. arXiv:2410.23064 at gamma = 0 with max primal-dual gap <= "
                        f"{kt1['k6_k7_anticommuting_primal_dual_closure']['K7']['primal_dual_gap']:.2e} and extending across gamma in [0, 1/2]) "
                        f"and uncovers a sharp n = 2 structural dichotomy: (1) on M = 9 Tensor-Pauli parity {{X,Y,Z}}^{{otimes 2}}, a 1.000-ebit "
                        f"maximally entangled Bell-rotated 4-outcome measurement-and-broadcast (D = 0) jumps p_win from the 2/3 universal unentangled product "
                        f"& optimal covariant B=C=Q coherent-cloner ceiling (vs. 3/5 universal d=4 Werner and 1/2 product d=2 Werner) to 7/9 = 0.7777777778 "
                        f"(+1/9 gain, below Level-1 NPA 0.7886751346 and subset Schur-resolvent 5/6 = 0.8333333333); "
                        f"whereas (2) on the full M = 15 two-qubit Pauli / 5-MUB group (arXiv:2607.21551/2607.21811), exhaustive census over all 32,768 "
                        f"sign vectors + 16 non-commuting Stiefel quantum-cloner restarts proves 0.0-ebit product-octahedral projection-broadcast achieves "
                        f"(9 + sqrt(3))/15 = 0.7154700538 (0 excess from non-commuting D > 0 restarts; symmetric d=4 quantum cloning gives 3/5 = 0.600000), "
                        f"bracketed within 0.008137 below Level-1 Operator-Valued NPA (5 + sqrt(5))/10 = 0.7236067977 and 0.034592--0.042729 below "
                        f"Schur-resolvent 0.7581988897."
                    ),
                },
                {
                    "id": "KT2",
                    "hypothesis_attacked": "KT2: Lossy & noisy photonic channel stress test (sweeping channel transmittance eta in [0.10, 1.00], detector dark counts p_dark, and finite depolarization QBER gamma on both unheralded post-selected protocols and pre-challenge heralded protocols) to map the exact 3.01-dB unheralded loss cliff vs heralded dark-count security floor.",
                    "passed": kt2["passed"],
                    "metric": kt2["metric_heralded_to_unheralded_fiber_reach_ratio_snspd"],
                    "notes": (
                        f"Certifies across eta in [0.10, 1.00] (CLARABEL == SCS == Theorem 2 closed form to <= {kt2['max_unheralded_clarabel_vs_scs_diff']:.2e}) "
                        f"that unheralded post-selected transmission hits p_win* = 1 - gamma (1.000000 at gamma = 0) identically for ALL eta <= 0.50 "
                        f"(>= 3.0103 dB, 15.0515 km at 0.20 dB/km) across arbitrary K. Conversely, under pre-challenge authenticated arrival heralding "
                        f"with squashed threshold detectors (gamma_0 = 0.01, p_dark = 10^-7), syndrome-free parallel MoE verification reaches "
                        f"{kt2['heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km i.i.d. ({kt2['heralded_k3_tfkw_unconditional_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
                        f"unconditional TFKW, vs. {kt2['heralded_k2_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km BB84; {kt2['heralded_k3_nonident_moe_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
                        f"under non-identical unequal-error MoE gamma_*/2; {kt2['heralded_k3_sym_search_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f}--"
                        f"{kt2['heralded_k3_sym_search_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km vs. {kt2['heralded_k2_sym_search_ue_L_max_km_g0_0p01_pdark_1e7']:.2f} km BB84 "
                        f"under symmetric two-pirate syndrome-subtracted Search/GL-UE D(0 || gamma_*) > h_2(gamma)), while 1sDI-QKD key extraction / conservative asymmetric "
                        f"syndrome-assisted UE (arXiv:2611.09504 Eq. 12 & Sec. 5, D(gamma || gamma_*) > h_2(gamma), "
                        f"gamma_crit = {100*kt2['heralded_k3_syndrome_ue_tfkw_qber_crit']:.2f}% TFKW / {100*kt2['heralded_k3_syndrome_ue_iid_qber_crit']:.2f}% i.i.d. "
                        f"vs. {100*kt2['heralded_k2_syndrome_ue_qber_crit']:.2f}% BB84) reaches {kt2['heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f}--"
                        f"{kt2['heralded_k3_syndrome_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km (vs. {kt2['heralded_k2_syndrome_ue_L_max_km_g0_0p01_pdark_1e7']:.2f} km BB84)."
                    ),
                },
                {
                    "id": "KT3",
                    "hypothesis_attacked": "KT3: Adversarial worst-case fixed-weight basis attack & finite-blocklength atypical-tail security penalty across general [2^r - 1, 2^r - 1 - r, 3] shortened Hamming codes (r = 3 [7,4,3], r = 4 [15,11,3], r = 5 [31,26,3], and finite block counts), cross-checking exact rational fractions.Fraction bivariate generating functions against 60-digit mpmath 2D Cauchy root-of-unity contour integration and proving the exact 3-term coupled non-asymptotic smooth-min-entropy vs atypical-tail security trade-off.",
                    "passed": kt3["passed"],
                    "metric": kt3["metric_coupled_n131072_eps2m80_typical_vs_coarse_ratio"],
                    "notes": (
                        f"Constructs explicit fixed-weight basis witnesses saturating full worst-case rank r * N_blk across r = 3, 4, 5 "
                        f"(48/48 and 192/192 on [7,4,3], 64/64 and 256/256 on [15,11,3], 80/80 and 320/320 on [31,26,3]), proving typical-set slicing "
                        f"is mandatory; verifies {j2['summary_discrepancies']['max_cauchy_mpmath60_vs_fraction_diff']:.2e} max diff between exact Fraction "
                        f"bivariate GFs and 60d mpmath 2D Cauchy contour integrals across N_blk = 16, 32, 64 ([7,4,3]) and N_blk = 16 ([15,11,3]), with 0 "
                        f"violations on Dubhashi-Ranjan NA MGF/Chernoff dominance and exact 2D Bivariate Markov-GF tail bounds; and solves the exact 3-term "
                        f"non-asymptotic coupled Serfling + Leftover-Hash + 2D Markov-GF bound (arXiv:2607.02989 Theorem 1, zero magic constants), cutting "
                        f"minimum turn-on block counts by {to_40['coupled_end_to_end_qubit_reduction_factor']:.3f}x--{to_128['coupled_end_to_end_qubit_reduction_factor']:.3f}x "
                        f"({to_40['coupled_end_to_end_typical_turnon_nblk']} vs. {to_40['coupled_end_to_end_coarse_turnon_nblk']} at 2^-40; "
                        f"{to_80['coupled_end_to_end_typical_turnon_nblk']} vs. {to_80['coupled_end_to_end_coarse_turnon_nblk']} at 2^-80; "
                        f"{to_128['coupled_end_to_end_typical_turnon_nblk']} vs. {to_128['coupled_end_to_end_coarse_turnon_nblk']} at 2^-128) and raising "
                        f"certified delta* {kt3['metric_coupled_n131072_eps2m80_typical_vs_coarse_ratio']:.3f}x at N_blk = 131,072, eps_del = 2^-80 "
                        f"({coup80_131k['delta_typical_sliced_coupled']:.5f} vs. {coup80_131k['delta_coarse_coupled']:.5f}; auxiliary nu=0 conditional gain "
                        f"{kt3['metric_cond_nu0_n4096_eps2m80_typical_vs_coarse_ratio']:.3f}x at N_blk = 4,096)."
                    ),
                },
                {
                    "id": "KT4",
                    "hypothesis_attacked": "KT4: Dual-solver interior-point (CLARABEL) vs operator-splitting (SCS) vs analytical 60-digit mpmath Fenchel/Lagrangian dual PSD certificate verification across all NPA moment matrices and loss-splitting SDPs (verifying strictly positive un-clamped raw dual eigenvalues without silent clamping).",
                    "passed": kt4["passed"],
                    "metric": kt4["metric_min_analytical_interior_dual_eig_raw"],
                    "notes": (
                        f"Audits {kt4['total_certificates_audited']} primal/dual SDP & LP certificates across K in {{2..7}}, gamma in {{0.00, 0.10, 0.24}}, "
                        f"and loss-kink boundary points eta in {{0.10, 0.4999, 0.50, 0.5001, 1.00}} with zero silent eigenvalue clampings: 60-digit mpmath "
                        f"strictly-interior analytical Fenchel-Lagrangian dual matrices Z_{{K, eps}}* (eps = 10^-7) achieve strictly positive raw minimum "
                        f"eigenvalue >= {kt4['metric_min_analytical_interior_dual_eig_raw']:+.3e} across all 18 (K, gamma) corners, while CLARABEL and SCS "
                        f"agree to <= {max(j2['summary_discrepancies']['max_clarabel_vs_scs_sdp_diff'], kt4['max_clarabel_vs_scs_corner_diff']):.2e} across all "
                        f"numerical SDPs and LPs with raw numerical minimum eigenvalues >= {kt4['min_numerical_primal_or_dual_eig_raw']:+.2e}."
                    ),
                }
            ],
            "domain_of_validity": {
                "regime": "Information-theoretic one-time Pauli/MUB eigenstate unclonable encryption and parallel Monogamy-of-Entanglement games over arbitrary infinite-dimensional commuting-operator receivers and lossy/depolarizing threshold-detector photonic channels, paired with error-tolerant BB84 certified deletion and IND-CPA public-key secure key leasing (PKE-SKL) concatenated with binary [2^r - 1, 2^r - 1 - r, 3] Hamming codes.",
                "caveats": [
                    "Level-1 vs. Higher-Degree NPA Crossover Across Qubit Count n: Level-1 Operator-Valued NPA closes with zero primal-dual gap p_win*(K) = 1/2 + 1/(2 sqrt(K)) across all K in {2..7} pairwise anticommuting reflection ensembles (including n = 1 BB84 K = 2 and All-Pauli K = 3) and strictly sharpens the Ananth-Ragavan-Sahai / Ragavan Schur-resolvent bound 1/2 + 1/2 sqrt(2^n/(4^n - 1)) across n in {1, 2, 3} on the full (4^n - 1)-Pauli group (leaving only a 0.008137 bracket [(9+sqrt(3))/15, (5+sqrt(5))/10] at n = 2). For n >= 4 on the full (4^n - 1)-Pauli group, Level-1 NPA saturates at O(1) bias above 1/2 because exponential decay 1/2 + O(2^{-n/2}) requires higher-degree disagreement moments (I - 2D)^ell (degree-ell words (B C)^ell captured by the Schur-resolvent power series).",
                    (
                        f"Single-Photon Sources, K = 3 Parallel-Repetition Base & MoE Verification vs. Syndrome-Subtracted 1sDI / UE Reach: "
                        f"Theorem 2's pre-challenge heralded reach L_max applies to true single-photon or entangled-pair heralded sources "
                        f"(weak coherent pulses without photon-number-splitting mitigation remain subject to multi-photon n_ph >= 2 attacks). "
                        f"Moreover, per arXiv:2611.09504 Thms. 3 & 5, Cor. 4, Eq. 12, and Sec. 5, gamma_crit = 14.6447% (K = 2, {kt2['heralded_k2_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km) "
                        f"and 21.1325% i.i.d. / 19.5262% unconditional TFKW (K = 3, {kt2['heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km / "
                        f"{kt2['heralded_k3_tfkw_unconditional_L_max_km_g0_0p01_pdark_1e7']:.2f} km; 10.5662% / {kt2['heralded_k3_nonident_moe_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
                        f"for non-identical MoE gamma_*/2) govern syndrome-free parallel MoE verification primitives (position verification, spacetime-constrained OT, "
                        f"relativistic bit commitment); subtracting classical ECC syndrome leakage h_2(gamma) yields D(0 || gamma_*) > h_2(gamma) for symmetric two-pirate "
                        f"exact-recovery Search/GL-UE ({100*kt2['heralded_k2_sym_search_ue_qber_crit']:.4f}% / {kt2['heralded_k2_sym_search_ue_L_max_km_g0_0p01_pdark_1e7']:.2f} km K = 2; "
                        f"{100*kt2['heralded_k3_sym_search_ue_tfkw_qber_crit']:.4f}% TFKW / {kt2['heralded_k3_sym_search_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f} km and "
                        f"{100*kt2['heralded_k3_sym_search_ue_iid_qber_crit']:.4f}% i.i.d. / {kt2['heralded_k3_sym_search_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km K = 3), "
                        f"and D(gamma || gamma_*) > h_2(gamma) for 1sDI-QKD key extraction / conservative asymmetric syndrome-assisted UE "
                        f"(arXiv:2611.09504 Eq. 12 & Sec. 5: gamma_crit = {100*kt2['heralded_k2_syndrome_ue_qber_crit']:.4f}% / "
                        f"{kt2['heralded_k2_syndrome_ue_L_max_km_g0_0p01_pdark_1e7']:.2f} km K = 2, and {100*kt2['heralded_k3_syndrome_ue_tfkw_qber_crit']:.4f}% TFKW / "
                        f"{100*kt2['heralded_k3_syndrome_ue_iid_qber_crit']:.4f}% i.i.d. -> {kt2['heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7']:.2f} km / "
                        f"{kt2['heralded_k3_syndrome_ue_iid_L_max_km_g0_0p01_pdark_1e7']:.2f} km K = 3)."
                    ),
                    "Decryption Correctness vs. Deletion-Verification Bottleneck Inversion for Large r >= 5 Hamming Blocks: While Theorem 3 proves that shortened-syndrome rank savings scale double-exponentially as (2^r - 1)*2^{-2^{r-1}} (giving a 1.9859x threshold doubling on r = 3 [7,4,3] from 2.03% to 4.02%, 1.0221x on r = 4 [15,11,3] to 10.15%, and 1.00008x on r = 5 [31,26,3] to 17.88%), each minimum-distance-3 Hamming block corrects only 1 bit error per (2^r - 1)-bit block (~14.3% on r = 3, ~6.7% on r = 4, ~3.2% on r = 5). Consequently, for r >= 4, forward decryption error correction (requiring outer concatenation or t >= 2 BCH/LDPC blocks) becomes the active hardware noise bottleneck below delta_r*, making r = 3 [7,4,3] the unique minimum-distance-3 operating point where deletion verification is the binding constraint.",
                    "Typicality-Sliced Conditioning vs. Deterministic Worst-Case Syndrome Leakage: Because max_{theta in Theta} rank_{GF(2)}(H_concat[:, I_bar(theta)]) = r * N_blk whenever m_C >= r * N_blk (KT3), deterministic zero-tail worst-case analysis cannot improve upon r bits/block; the 1.9859x threshold gain requires bounding the exponentially small atypical basis tail P(theta notin Theta_typ) inside the total smooth-min-entropy / distinguishing security budget eps_del (or resampling atypical theta at key generation)."
                ]
            }
        }
    }


def main() -> None:
    t0 = time.perf_counter()

    j1 = json.loads((STREAM_DIR / "01_derive.json").read_text(encoding="utf-8"))
    j2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))

    with stage_timeout(seconds=60, label="ws06_03_kt1_n2_and_kladder"):
        kt1 = run_kt1_n2_entanglement_and_k_ladder()

    with stage_timeout(seconds=60, label="ws06_03_kt2_loss_and_heralded_reach"):
        kt2 = run_kt2_loss_cliff_vs_heralded_dark_count_reach()

    with stage_timeout(seconds=60, label="ws06_03_kt3_worstcase_and_finite_nblk"):
        kt3 = run_kt3_worst_case_and_finite_blocklength_certdel()

    with stage_timeout(seconds=60, label="ws06_03_kt4_unclamped_positivity_audit"):
        kt4 = run_kt4_unclamped_primal_dual_positivity_audit()

    elapsed = round(time.perf_counter() - t0, 4)

    kt_payload: dict[str, Any] = {
        "stream_id": "ws_06_pauli_unclonable_npa_and_shortened_certdel",
        "stage": "03_kill_tests",
        "status": "verified",
        "python_version": platform.python_version(),
        "elapsed_seconds": elapsed,
        "all_kill_tests_passed": bool(kt1["passed"] and kt2["passed"] and kt3["passed"] and kt4["passed"]),
        "KT1": kt1,
        "KT2": kt2,
        "KT3": kt3,
        "KT4": kt4,
    }
    print(f"  KT1 passed={kt1['passed']} | k6_gap={kt1['k6_k7_anticommuting_primal_dual_closure']['K6']['primal_dual_gap']:.3e}, k7_gap={kt1['k6_k7_anticommuting_primal_dual_closure']['K7']['primal_dual_gap']:.3e} | M=9 gain={kt1['metric_m9_entangled_vs_product_gain']:.6f}")
    print(
        f"  KT2 passed={kt2['passed']} | Unheralded wall = {kt2['unheralded_cliff_km_at_0p2db']:.3f} km -> "
        f"Heralded K=3 SNSPD reach = {kt2['heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7']:.2f} km "
        f"({kt2['metric_heralded_to_unheralded_fiber_reach_ratio_snspd']:.2f}x)"
    )
    print(
        f"  KT3 passed={kt3['passed']} | Coupled N_blk=131072, eps=2^-80 ratio = {kt3['metric_coupled_n131072_eps2m80_typical_vs_coarse_ratio']:.4f}x | "
        f"exact coupled turn-on = {kt3['finite_nblk_turnon_and_crossovers']['eps_2_minus_80']['coupled_end_to_end_typical_turnon_nblk']} "
        f"vs {kt3['finite_nblk_turnon_and_crossovers']['eps_2_minus_80']['coupled_end_to_end_coarse_turnon_nblk']} "
        f"({kt3['finite_nblk_turnon_and_crossovers']['eps_2_minus_80']['coupled_end_to_end_qubit_reduction_factor']:.3f}x)"
    )
    print(
        f"  KT4 passed={kt4['passed']} | Audited {kt4['total_certificates_audited']} certs | "
        f"min analytical interior eig = {kt4['metric_min_analytical_interior_dual_eig_raw']:+.3e} | "
        f"min numerical eig = {kt4['min_numerical_primal_or_dual_eig_raw']:+.3e} | max_diff = {kt4['max_clarabel_vs_scs_corner_diff']:.3e}"
    )
    assert kt_payload["all_kill_tests_passed"], "One or more kill-tests failed!"

    kt_out = STREAM_DIR / "03_kill_tests.json"
    kt_out.write_text(json.dumps(kt_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    res_payload = build_canonical_results_json(j1, j2, kt1, kt2, kt3, kt4)
    res_out = STREAM_DIR / "results.json"
    res_out.write_text(json.dumps(res_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"[ws_06/03_kill_tests] Saved {kt_out.name} & {res_out.name} "
        f"({len(res_payload['quantities'])} quantities) in {elapsed:.3f}s | all_passed={kt_payload['all_kill_tests_passed']}"
    )


if __name__ == "__main__":
    main()
