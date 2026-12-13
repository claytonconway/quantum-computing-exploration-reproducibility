#!/usr/bin/env python3
"""Stage 2 Multi-Solver Numerical Verification for WS-03.

Cross-checks exact rational bivariate generating functions, 55-digit mpmath 2D
Cauchy contour inversion, 2D Legendre-Fenchel saddlepoint bounds, exact 2^n ideal-
codimension KL divergence, exhaustive GF(2) concatenated RM+RS censuses (>14M
vectors), and NIST Round-4 HQC-128 / HQC-192 / HQC-256 DFR and weak-key sweeps.
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

mp.mp.dps = 55


def h_tilde_mp(omega: mp.mpf) -> mp.mpf:
    """Binary entropy h_tilde(omega) = H(Ber((1 - 2^{-omega}) / 2)) in bits."""
    p1 = (mp.mpf(1) - mp.power(2, -omega)) / mp.mpf(2)
    p0 = mp.mpf(1) - p1
    if p1 <= 0 or p0 <= 0:
        return mp.mpf(0)
    return -(p1 * mp.log(p1, 2) + p0 * mp.log(p0, 2))


def cyclic_mul_f2_mask(mask_a: int, mask_b: int, n: int) -> int:
    """Multiply two polynomials in F_2[X]/(X^n - 1) represented as n-bit integers."""
    out = 0
    full_mask = (1 << n) - 1
    b = mask_b
    while b:
        lsb = b & -b
        shift = lsb.bit_length() - 1
        rot = ((mask_a << shift) | (mask_a >> (n - shift))) & full_mask if shift else mask_a
        out ^= rot
        b ^= lsb
    return out


def multiplicity_spectrum(n: int, n2: int, e_supp: list[int], target_blocks: list[int]) -> dict[int, int]:
    """Compute input-slot multiplicity histogram n_r(M) = #{j in 0..n-1 : G_j(M) = r}."""
    target_coords: set[int] = set()
    for b in target_blocks:
        start = b * n2
        target_coords.update(range(start, start + n2))
    counts: dict[int, int] = {}
    for j in range(n):
        g = 0
        for u in e_supp:
            if ((j + u) % n) in target_coords:
                g += 1
        counts[g] = counts.get(g, 0) + 1
    return counts


def exact_bivariate_gf_distribution(n: int, w_budget: int, mult_hist: dict[int, int]) -> list[Fraction]:
    """Method A: Exact rational coefficient extraction [z^W t^s] prod_r (1 + z t^r)^{n_r} / C(n, W)."""
    max_r = max(mult_hist.keys())
    max_s = w_budget * max_r
    dp: list[list[int]] = [[0] * (max_s + 1) for _ in range(w_budget + 1)]
    dp[0][0] = 1

    for r_val, count_r in sorted(mult_hist.items()):
        max_k = min(count_r, w_budget)
        binom_c = [math.comb(count_r, k) for k in range(max_k + 1)]
        new_dp = [[0] * (max_s + 1) for _ in range(w_budget + 1)]
        for w_prev in range(w_budget + 1):
            row_prev = dp[w_prev]
            for k in range(min(max_k, w_budget - w_prev) + 1):
                c_k = binom_c[k]
                if c_k == 0:
                    continue
                s_shift = k * r_val
                dest = new_dp[w_prev + k]
                for s_prev in range(max_s + 1 - s_shift):
                    val = row_prev[s_prev]
                    if val:
                        dest[s_prev + s_shift] += val * c_k
        dp = new_dp

    denom = math.comb(n, w_budget)
    return [Fraction(c, denom) for c in dp[w_budget]]


def mpmath_cauchy_contour_distribution(
    n: int, w_budget: int, mult_hist: dict[int, int]
) -> tuple[list[mp.mpf], mp.mpf]:
    """Method B1: 55-digit mpmath 2D Cauchy root-of-unity discrete contour integral on G(z, t)."""
    max_r = max(mult_hist.keys())
    max_s = w_budget * max_r
    m_z = n + 1
    m_t = max_s + 1
    r_z = mp.mpf(w_budget) / mp.mpf(max(1, n - w_budget))
    two_pi_i = mp.mpc(0, 2 * mp.pi)
    denom_binom = mp.binomial(n, w_budget)

    pw_at_t: list[mp.mpc] = []
    for b_idx in range(m_t):
        t_val = mp.exp(two_pi_i * mp.mpf(b_idx) / mp.mpf(m_t))
        acc_z = mp.mpc(0)
        for a_idx in range(m_z):
            z_val = r_z * mp.exp(two_pi_i * mp.mpf(a_idx) / mp.mpf(m_z))
            prod_val = mp.mpc(1)
            for r_mult, cnt in mult_hist.items():
                prod_val *= mp.power(1 + z_val * mp.power(t_val, r_mult), cnt)
            acc_z += prod_val * mp.power(z_val, -w_budget)
        pw_at_t.append((acc_z / mp.mpf(m_z)) / denom_binom)

    probs_s: list[mp.mpf] = []
    for s_idx in range(m_t):
        acc_t = mp.mpc(0)
        for b_idx in range(m_t):
            phase_inv = mp.exp(-two_pi_i * mp.mpf(b_idx * s_idx) / mp.mpf(m_t))
            acc_t += pw_at_t[b_idx] * phase_inv
        probs_s.append(mp.re(acc_t) / mp.mpf(m_t))

    total_mass = mp.fsum(probs_s)
    return probs_s, abs(total_mass - mp.mpf(1))


def saddlepoint_2d_log2_upper_bound(
    n: int, w_budget: int, mult_hist: dict[int, int], s_threshold: int
) -> dict[str, float]:
    """Method B2: O(d) 2D Legendre-Fenchel Chernoff-Saddlepoint microcanonical log2 upper bound."""
    rem = w_budget
    cap_sum = 0
    for r_val in sorted(mult_hist.keys(), reverse=True):
        take = min(rem, mult_hist[r_val])
        cap_sum += take * r_val
        rem -= take
        if rem == 0:
            break
    if s_threshold > cap_sum:
        return {"log2_bound": -1000.0, "theta_star": float("inf"), "q_residual": 0.0, "feasible": 0.0}

    log_binom = mp.log(mp.binomial(n, w_budget))
    mean_s = mp.mpf(w_budget) * mp.fsum(mp.mpf(r * c) for r, c in mult_hist.items()) / mp.mpf(n)
    if mp.mpf(s_threshold) <= mean_s:
        return {"log2_bound": 0.0, "theta_star": 0.0, "q_residual": 0.0, "feasible": 1.0}

    items = [(mp.mpf(r_val), mp.mpf(cnt)) for r_val, cnt in sorted(mult_hist.items())]
    w_mp = mp.mpf(w_budget)
    u_init = mp.log(w_mp / mp.mpf(n - w_budget))

    def eval_dual(theta_val: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
        lo_u, hi_u = mp.mpf(-60), mp.mpf(60)
        u = u_init
        for _ in range(30):
            f_val = -w_mp
            df_val = mp.mpf(0)
            for r_mp, c_mp in items:
                sig = mp.mpf(1) / (1 + mp.exp(-u - theta_val * r_mp))
                f_val += c_mp * sig
                df_val += c_mp * sig * (1 - sig)
            if f_val < 0:
                lo_u = max(lo_u, u)
            else:
                hi_u = min(hi_u, u)
            if abs(f_val) < mp.mpf("1e-44"):
                break
            u_new = u - f_val / df_val if df_val > 0 else (lo_u + hi_u) / 2
            u = u_new if (lo_u < u_new < hi_u) else (lo_u + hi_u) / 2
        q_star = mp.mpf(1) / (1 + mp.exp(-u))
        lhs_check = mp.fsum(c_mp / (1 + mp.exp(-u - theta_val * r_mp)) for r_mp, c_mp in items)
        q_res = abs(lhs_check - w_mp)
        val = -theta_val * mp.mpf(s_threshold) - log_binom - w_mp * mp.log(q_star) - mp.mpf(n - w_budget) * mp.log(1 - q_star)
        for r_mp, c_mp in items:
            val += c_mp * mp.log(1 - q_star + q_star * mp.exp(theta_val * r_mp))
        return val / mp.log(2), q_res

    a, b = mp.mpf(0), mp.mpf(20)
    gr = (mp.sqrt(5) - 1) / 2
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, qc = eval_dual(c)
    fd, qd = eval_dual(d)
    for _ in range(55):
        if fc < fd:
            b, d, fd, qd = d, c, fc, qc
            c = b - gr * (b - a)
            fc, qc = eval_dual(c)
        else:
            a, c, fc, qc = c, d, fd, qd
            d = a + gr * (b - a)
            fd, qd = eval_dual(d)
    theta_best = c if fc < fd else d
    best_val = fc if fc < fd else fd
    best_qres = qc if fc < fd else qd
    return {
        "log2_bound": float(best_val),
        "theta_star": float(theta_best),
        "q_residual": float(best_qres),
        "feasible": 1.0,
    }


def exhaustive_f2_concatenated_census(
    n1: int, n2: int, w_r: int, e_supp: list[int], tau_blk_fail: int, m_rs_fail: int
) -> dict[str, Any]:
    """Exhaustively enumerate ALL C(n, w_r) weight-w_r vectors over F_2[X]/(X^n - 1)."""
    n = n1 * n2
    total_vecs = math.comb(n, w_r)
    e_mask = sum(1 << (u % n) for u in e_supp)
    full_mask = (1 << n) - 1
    shift_masks = np.zeros(n, dtype=np.uint64)
    hit_rows = np.zeros((n, n1), dtype=np.int16)
    for j in range(n):
        rot = ((e_mask << j) | (e_mask >> (n - j))) & full_mask if j else e_mask
        shift_masks[j] = np.uint64(rot)
        for u in e_supp:
            blk = ((j + u) % n) // n2
            hit_rows[j, blk] += 1

    comb_iter = itertools.combinations(range(n), w_r)
    batch_size = 250_000

    f2_blk_fail_counts = np.zeros(n1, dtype=np.int64)
    f2_rs_fail_total = 0
    f2_blk012_joint_fail = 0
    int_sum_conservation_max_dev = 0
    sum_f2_parity_loss = 0

    pop_lut = np.array([bin(x).count("1") for x in range(1 << n2)], dtype=np.uint8)
    blk_mask = np.uint64((1 << n2) - 1)
    expected_total_hits = w_r * len(e_supp)

    while True:
        chunk = list(itertools.islice(comb_iter, batch_size))
        if not chunk:
            break
        idx_arr = np.array(chunk, dtype=np.int32)
        b_len = idx_arr.shape[0]

        xor_prod = np.zeros(b_len, dtype=np.uint64)
        int_hits = np.zeros((b_len, n1), dtype=np.int16)
        for col in range(w_r):
            j_col = idx_arr[:, col]
            xor_prod ^= shift_masks[j_col]
            int_hits += hit_rows[j_col]

        dev = int(np.max(np.abs(np.sum(int_hits, axis=1) - expected_total_hits)))
        if dev > int_sum_conservation_max_dev:
            int_sum_conservation_max_dev = dev

        f2_fails = np.zeros((b_len, n1), dtype=bool)
        total_f2_wt = np.zeros(b_len, dtype=np.int32)
        for b_id in range(n1):
            sub = (xor_prod >> np.uint64(b_id * n2)) & blk_mask
            wts = pop_lut[sub]
            total_f2_wt += wts
            fail_b = wts >= tau_blk_fail
            f2_fails[:, b_id] = fail_b
            f2_blk_fail_counts[b_id] += int(np.sum(fail_b))

        sum_f2_parity_loss += int(np.sum(expected_total_hits - total_f2_wt))
        f2_num_failed_blks = np.sum(f2_fails, axis=1)
        f2_rs_fail_total += int(np.sum(f2_num_failed_blks >= m_rs_fail))
        f2_blk012_joint_fail += int(np.sum(f2_fails[:, 0] & f2_fails[:, 1] & f2_fails[:, 2]))

    p_blk_f2 = f2_blk_fail_counts.astype(np.float64) / float(total_vecs)
    p_blk_mean = float(np.mean(p_blk_f2))
    dfr_iid = sum(
        math.comb(n1, k) * (p_blk_mean**k) * ((1.0 - p_blk_mean) ** (n1 - k))
        for k in range(m_rs_fail, n1 + 1)
    )
    return {
        "total_vectors": total_vecs,
        "int_sum_conservation_max_dev": int_sum_conservation_max_dev,
        "mean_gf2_parity_loss_bits": sum_f2_parity_loss / float(total_vecs),
        "f2_single_block_fail_mean": p_blk_mean,
        "f2_rs_dfr_exact": f2_rs_fail_total / float(total_vecs),
        "f2_rs_fail_count": f2_rs_fail_total,
        "f2_iid_binomial_from_true_marginal": dfr_iid,
        "f2_blk012_joint_exact": f2_blk012_joint_fail / float(total_vecs),
        "f2_blk012_iid_cube": p_blk_mean**3,
        "ratio_true_over_own_iid": (f2_rs_fail_total / float(total_vecs)) / max(1e-18, dfr_iid),
    }


def exact_kl_suite() -> dict[str, Any]:
    """Exact 2^n KL divergence across invertible and non-invertible divisors of X^n - 1."""
    specs = [
        {"name": "n7_wt1_inv", "n": 7, "t_exps": [2], "omega": 1},
        {"name": "n7_wt3_inv", "n": 7, "t_exps": [0, 1, 2], "omega": 1},
        {"name": "n7_wt3_noninv_dgcd3", "n": 7, "t_exps": [0, 1, 3], "omega": 1},
        {"name": "n9_wt3_noninv_dgcd6", "n": 9, "t_exps": [0, 3, 6], "omega": 2},
        {"name": "n11_wt3_inv", "n": 11, "t_exps": [0, 1, 3], "omega": 2},
        {"name": "n11_wt4_noninv_dgcd1", "n": 11, "t_exps": [0, 1, 2, 5], "omega": 2},
        {"name": "n15_wt3_noninv_dgcd4", "n": 15, "t_exps": [0, 1, 4], "omega": 2},
    ]
    x_sym = sp.Symbol("x")
    rows = []
    max_marginal_err = 0.0
    max_inv_diff = 0.0
    max_chain_err = 0.0

    for spec in specs:
        n = spec["n"]
        t_exps = spec["t_exps"]
        omega = spec["omega"]
        wt_t = len(t_exps)
        d_gcd = int(
            sp.gcd(
                sp.Poly(sum(x_sym**e for e in t_exps), x_sym, modulus=2),
                sp.Poly(x_sym**n - 1, x_sym, modulus=2),
            ).degree()
        )
        bias = Fraction(1, 1 << omega)
        p1_r = (Fraction(1, 1) - bias) / 2
        p0_r = (Fraction(1, 1) + bias) / 2
        q1_i = (Fraction(1, 1) - (bias**wt_t)) / 2
        q0_i = (Fraction(1, 1) + (bias**wt_t)) / 2

        t_mask = sum(1 << (e % n) for e in t_exps)
        dist_p: list[Fraction] = [Fraction(0, 1) for _ in range(1 << n)]
        for r_vec in range(1 << n):
            w_r = r_vec.bit_count()
            prob_r = (p1_r**w_r) * (p0_r ** (n - w_r))
            dist_p[cyclic_mul_f2_mask(t_mask, r_vec, n)] += prob_r

        total_mass = sum(dist_p, Fraction(0, 1))
        assert total_mass == Fraction(1, 1)

        for coord in range(n):
            marg = sum((dist_p[v] for v in range(1 << n) if (v >> coord) & 1), Fraction(0, 1))
            max_marginal_err = max(max_marginal_err, float(abs(marg - q1_i)))

        omega_mp = mp.mpf(omega)
        kl_mp = mp.mpf(0)
        h_tr = mp.mpf(0)
        support = 0
        for v in range(1 << n):
            pv = dist_p[v]
            if pv > 0:
                support += 1
                wt_v = v.bit_count()
                qv = (q1_i**wt_v) * (q0_i ** (n - wt_v))
                pv_mp = mp.mpf(pv.numerator) / mp.mpf(pv.denominator)
                qv_mp = mp.mpf(qv.numerator) / mp.mpf(qv.denominator)
                kl_mp += pv_mp * mp.log(pv_mp / qv_mp, 2)
                h_tr -= pv_mp * mp.log(pv_mp, 2)

        kl_inv = mp.mpf(n) * (h_tilde_mp(wt_t * omega_mp) - h_tilde_mp(omega_mp))
        h_cond = mp.mpf(n) * h_tilde_mp(omega_mp) - h_tr
        chain_err = float(abs(kl_mp - (kl_inv + h_cond)))
        max_chain_err = max(max_chain_err, chain_err)
        if d_gcd == 0:
            max_inv_diff = max(max_inv_diff, float(abs(kl_mp - kl_inv)))

        rows.append(
            {
                "name": spec["name"],
                "n": n,
                "wt_t": wt_t,
                "omega": omega,
                "d_gcd": d_gcd,
                "support_size": support,
                "expected_support_size": 1 << (n - d_gcd),
                "kl_exact_bits": float(kl_mp),
                "kl_thm_deptR_bits": float(kl_inv),
                "excess_fiber_entropy_bits": float(h_cond),
                "chain_rule_residual": chain_err,
            }
        )

    return {
        "rows": rows,
        "max_marginal_residual": max_marginal_err,
        "max_inv_thm_deptR_diff": max_inv_diff,
        "max_chain_rule_residual": max_chain_err,
    }


def compute_hqc_full_suite() -> dict[str, Any]:
    """Compute 55-digit FHT-ML DFR and 2D bivariate saddlepoint bounds across HQC-128, HQC-192, HQC-256."""
    specs = [
        {"name": "HQC-128", "sec_bits": 128, "n": 17669, "n1": 46, "n2": 384, "m_rep": 3, "k_rs": 16, "w": 66, "wr": 75, "we": 75, "s_thr": 2020, "ap_taps": 4},
        {"name": "HQC-192", "sec_bits": 192, "n": 35851, "n1": 56, "n2": 640, "m_rep": 5, "k_rs": 24, "w": 100, "wr": 114, "we": 114, "s_thr": 4150, "ap_taps": 5},
        {"name": "HQC-256", "sec_bits": 256, "n": 57637, "n1": 90, "n2": 640, "m_rep": 5, "k_rs": 32, "w": 131, "wr": 149, "we": 149, "s_thr": 7420, "ap_taps": 4},
    ]

    rng = np.random.default_rng(20261208)
    out: dict[str, Any] = {}
    max_rm_mass_res = 0.0
    max_q_res = 0.0

    for sp_cfg in specs:
        n = sp_cfg["n"]
        n1 = sp_cfg["n1"]
        n2 = sp_cfg["n2"]
        m_rep = sp_cfg["m_rep"]
        k_rs = sp_cfg["k_rs"]
        w = sp_cfg["w"]
        wr = sp_cfg["wr"]
        we = sp_cfg["we"]
        d_rm = 64 * m_rep
        m_fail = (n1 - k_rs) // 2 + 1

        def odd_xor_prob(wa: int, wb: int) -> mp.mpf:
            pa = mp.mpf(wa) / mp.mpf(n)
            pb = mp.mpf(wb) / mp.mpf(n)
            return (mp.mpf(1) - mp.power(1 - 2 * pa * pb, n)) / 2

        def xor2(a: mp.mpf, b: mp.mpf) -> mp.mpf:
            return a * (1 - b) + (1 - a) * b

        p_star = xor2(xor2(odd_xor_prob(w, wr), odd_xor_prob(wr, w)), mp.mpf(we) / mp.mpf(n))
        probs_rm = [
            mp.binomial(d_rm, k) * mp.power(p_star, k) * mp.power(1 - p_star, d_rm - k)
            for k in range(d_rm + 1)
        ]
        rm_mass_res = float(abs(mp.fsum(probs_rm) - mp.mpf(1)))
        max_rm_mass_res = max(max_rm_mass_res, rm_mass_res)

        p_pair_rm = mp.mpf("0.5") * probs_rm[d_rm // 2] + mp.fsum(probs_rm[d_rm // 2 + 1 :])
        p_blk_fht = min(mp.mpf(1), mp.mpf(254) * p_pair_rm)
        dfr_iid = mp.fsum(
            mp.binomial(n1, k) * mp.power(p_blk_fht, k) * mp.power(1 - p_blk_fht, n1 - k)
            for k in range(m_fail, n1 + 1)
        )
        log2_p_blk = float(mp.log(p_blk_fht, 2))
        log2_dfr_iid = float(mp.log(dfr_iid, 2))

        # Construct dispersed key, full m_fail-block AP weak key, and half-locked partial AP key
        e_dispersed = sorted(rng.choice(n, size=w, replace=False).tolist())
        taps = sp_cfg["ap_taps"]
        e_ap_full: list[int] = []
        for b_idx in range(m_fail):
            for st in range(taps):
                e_ap_full.append(b_idx * n2 + st * 23)
        rem = w - len(e_ap_full)
        cand = m_fail * n2 + 5
        while rem > 0:
            if cand not in e_ap_full:
                e_ap_full.append(cand)
                rem -= 1
            cand += n2 if cand + n2 < n else 1
        e_ap_full.sort()
        assert len(e_ap_full) == w and len(set(e_ap_full)) == w

        # Half-locked partial AP key: floor(taps*m_fail/2) aligned taps + remainder dispersed
        e_ap_half = e_ap_full[: (taps * m_fail) // 2]
        avail = [idx for idx in range(n) if idx not in set(e_ap_half)]
        e_ap_half = sorted(e_ap_half + rng.choice(avail, size=w - len(e_ap_half), replace=False).tolist())

        target_m = list(range(m_fail))
        h_disp = multiplicity_spectrum(n, n2, e_dispersed, target_m)
        h_half = multiplicity_spectrum(n, n2, e_ap_half, target_m)
        h_full = multiplicity_spectrum(n, n2, e_ap_full, target_m)

        s_thr = sp_cfg["s_thr"]
        sp_disp = saddlepoint_2d_log2_upper_bound(n, wr, h_disp, s_thr)
        sp_half = saddlepoint_2d_log2_upper_bound(n, wr, h_half, s_thr)
        sp_full = saddlepoint_2d_log2_upper_bound(n, wr, h_full, s_thr)
        max_q_res = max(max_q_res, sp_disp["q_residual"], sp_half["q_residual"], sp_full["q_residual"])

        out[sp_cfg["name"]] = {
            "security_bits": sp_cfg["sec_bits"],
            "n": n,
            "n1": n1,
            "n2": n2,
            "n_pad": n - n1 * n2,
            "m_rep": m_rep,
            "k_rs": k_rs,
            "m_fail": m_fail,
            "w": w,
            "wr": wr,
            "we": we,
            "p_star": float(p_star),
            "rm_mass_residual": rm_mass_res,
            "p_blk_fht_ub": float(p_blk_fht),
            "log2_p_blk_fht_ub": log2_p_blk,
            "log2_dfr_iid_fht_ub": log2_dfr_iid,
            "passes_nist_target": bool(log2_dfr_iid < -float(sp_cfg["sec_bits"])),
            "s_thr_mfail_blocks": s_thr,
            "mean_hits_mfail_blocks": (wr * w * m_fail * n2) / float(n),
            "dispersed_max_slot_mult": max(h_disp.keys()),
            "partial_ap_max_slot_mult": max(h_half.keys()),
            "ap_locked_max_slot_mult": max(h_full.keys()),
            "log2_sp_dispersed": sp_disp["log2_bound"],
            "log2_sp_partial_ap": sp_half["log2_bound"],
            "log2_sp_ap_locked": sp_full["log2_bound"],
            "ap_vs_dispersed_log2_gap": sp_full["log2_bound"] - sp_disp["log2_bound"],
            "qrom_fo_sqrt_delta_log2_iid": 0.5 * log2_dfr_iid,
            "qrom_fo_sqrt_delta_log2_locked": 0.5 * log2_p_blk,
        }

    return {
        "levels": out,
        "max_rm_mass_residual": max_rm_mass_res,
        "max_saddlepoint_q_residual": max_q_res,
    }


def main() -> int:
    t0 = time.perf_counter()

    with stage_timeout(60, label="ws03_solve_stage1_bivariate_contour_vs_fraction"):
        n1_s, n2_s, w_s = 6, 6, 5
        n_s = n1_s * n2_s
        e_coprime = [(7 * a) % n_s for a in range(6)]
        e_ap_3blk = [0, 1, 6, 7, 12, 13]
        e_ap_stride6 = [6 * a for a in range(6)]
        target_3blks = [0, 1, 2]

        hist_coprime = multiplicity_spectrum(n_s, n2_s, e_coprime, target_3blks)
        hist_ap3 = multiplicity_spectrum(n_s, n2_s, e_ap_3blk, target_3blks)
        hist_ap6 = multiplicity_spectrum(n_s, n2_s, e_ap_stride6, target_3blks)

        dist_cop_frac = exact_bivariate_gf_distribution(n_s, w_s, hist_coprime)
        dist_ap3_frac = exact_bivariate_gf_distribution(n_s, w_s, hist_ap3)
        dist_ap6_frac = exact_bivariate_gf_distribution(n_s, w_s, hist_ap6)

        assert sum(dist_cop_frac, Fraction(0, 1)) == Fraction(1, 1)
        assert sum(dist_ap3_frac, Fraction(0, 1)) == Fraction(1, 1)
        assert sum(dist_ap6_frac, Fraction(0, 1)) == Fraction(1, 1)

        probs_cop_mp, res_cop_mp = mpmath_cauchy_contour_distribution(n_s, w_s, hist_coprime)
        probs_ap3_mp, res_ap3_mp = mpmath_cauchy_contour_distribution(n_s, w_s, hist_ap3)

        max_contour_diff = mp.mpf(0)
        for p_f, p_m in zip(dist_cop_frac, probs_cop_mp):
            d_val = abs((mp.mpf(p_f.numerator) / mp.mpf(p_f.denominator)) - p_m)
            if d_val > max_contour_diff:
                max_contour_diff = d_val
        for p_f, p_m in zip(dist_ap3_frac, probs_ap3_mp):
            d_val = abs((mp.mpf(p_f.numerator) / mp.mpf(p_f.denominator)) - p_m)
            if d_val > max_contour_diff:
                max_contour_diff = d_val

        saddle_ladder = []
        for s_thr in range(16, 21):
            p_cop = sum(dist_cop_frac[s_thr:], Fraction(0, 1))
            p_ap3 = sum(dist_ap3_frac[s_thr:], Fraction(0, 1))
            sp_cop = saddlepoint_2d_log2_upper_bound(n_s, w_s, hist_coprime, s_thr)
            sp_ap3 = saddlepoint_2d_log2_upper_bound(n_s, w_s, hist_ap3, s_thr)
            log2_cop_exact = float(mp.log(mp.mpf(p_cop.numerator) / mp.mpf(p_cop.denominator), 2))
            log2_ap3_exact = float(mp.log(mp.mpf(p_ap3.numerator) / mp.mpf(p_ap3.denominator), 2))
            assert sp_cop["log2_bound"] >= log2_cop_exact - 1e-12
            assert sp_ap3["log2_bound"] >= log2_ap3_exact - 1e-12
            saddle_ladder.append(
                {
                    "s_thr": s_thr,
                    "coprime_exact_prob": float(mp.mpf(p_cop.numerator) / mp.mpf(p_cop.denominator)),
                    "coprime_log2_exact": log2_cop_exact,
                    "coprime_log2_saddlepoint_ub": sp_cop["log2_bound"],
                    "coprime_saddlepoint_slack_bits": sp_cop["log2_bound"] - log2_cop_exact,
                    "ap3_exact_prob": float(mp.mpf(p_ap3.numerator) / mp.mpf(p_ap3.denominator)),
                    "ap3_log2_exact": log2_ap3_exact,
                    "ap3_log2_saddlepoint_ub": sp_ap3["log2_bound"],
                    "ap3_saddlepoint_slack_bits": sp_ap3["log2_bound"] - log2_ap3_exact,
                }
            )

    with stage_timeout(60, label="ws03_solve_stage2_ideal_kl_suite"):
        kl_suite = exact_kl_suite()

    with stage_timeout(120, label="ws03_solve_stage3_exhaustive_gf2_census"):
        census_coprime_tail = exhaustive_f2_concatenated_census(6, 6, 5, e_coprime, tau_blk_fail=5, m_rs_fail=3)
        census_ap6_tail = exhaustive_f2_concatenated_census(6, 6, 5, e_ap_stride6, tau_blk_fail=5, m_rs_fail=3)
        census_ap3_tail = exhaustive_f2_concatenated_census(6, 6, 5, e_ap_3blk, tau_blk_fail=5, m_rs_fail=3)

        # Threshold sweep on AP6 vs Coprime across tau_blk in {3, 4, 5} at W=5 and W=6 (bulk crossover)
        crossover_sweep = []
        for w_cur in (5, 6):
            for tau_cur in (3, 4, 5):
                res_ap6 = exhaustive_f2_concatenated_census(6, 6, w_cur, e_ap_stride6, tau_blk_fail=tau_cur, m_rs_fail=3)
                res_cop = exhaustive_f2_concatenated_census(6, 6, w_cur, e_coprime, tau_blk_fail=tau_cur, m_rs_fail=3)
                crossover_sweep.append(
                    {
                        "W": w_cur,
                        "tau_blk_fail": tau_cur,
                        "ap6_p_blk": res_ap6["f2_single_block_fail_mean"],
                        "ap6_dfr_true": res_ap6["f2_rs_dfr_exact"],
                        "ap6_dfr_iid": res_ap6["f2_iid_binomial_from_true_marginal"],
                        "ap6_ratio_true_over_iid": res_ap6["ratio_true_over_own_iid"],
                        "coprime_p_blk": res_cop["f2_single_block_fail_mean"],
                        "coprime_dfr_true": res_cop["f2_rs_dfr_exact"],
                        "coprime_dfr_iid": res_cop["f2_iid_binomial_from_true_marginal"],
                        "coprime_ratio_true_over_iid": res_cop["ratio_true_over_own_iid"],
                    }
                )

        # 32 uniform random weight-6 keys (32 x 376,992 = 12,063,744 exact GF(2) vectors)
        rng = np.random.default_rng(314159)
        rand_rows = []
        for idx_k in range(32):
            e_rand = sorted(rng.choice(n_s, size=6, replace=False).tolist())
            res_r = exhaustive_f2_concatenated_census(6, 6, 5, e_rand, tau_blk_fail=5, m_rs_fail=3)
            rand_rows.append(
                {
                    "key_index": idx_k,
                    "e_supp": e_rand,
                    "f2_single_block_fail_mean": res_r["f2_single_block_fail_mean"],
                    "f2_rs_dfr_exact": res_r["f2_rs_dfr_exact"],
                    "f2_iid_binomial": res_r["f2_iid_binomial_from_true_marginal"],
                    "ratio_true_over_iid": res_r["ratio_true_over_own_iid"],
                    "exceeds_iid": bool(res_r["f2_rs_dfr_exact"] > res_r["f2_iid_binomial_from_true_marginal"]),
                    "int_sum_conservation_max_dev": res_r["int_sum_conservation_max_dev"],
                }
            )

    with stage_timeout(60, label="ws03_solve_stage4_hqc_full_suite"):
        hqc_suite = compute_hqc_full_suite()

    elapsed = round(time.perf_counter() - t0, 3)
    max_int_dev = max(
        census_coprime_tail["int_sum_conservation_max_dev"],
        census_ap6_tail["int_sum_conservation_max_dev"],
        census_ap3_tail["int_sum_conservation_max_dev"],
        max(r["int_sum_conservation_max_dev"] for r in rand_rows),
    )

    out = {
        "stream_id": "ws_03_hqc_bivariate_saddlepoint_and_weak_keys",
        "elapsed_seconds": elapsed,
        "bivariate_dual_solver": {
            "max_contour_vs_fraction_diff": float(max_contour_diff),
            "cauchy_mass_residual_coprime": float(res_cop_mp),
            "cauchy_mass_residual_ap3": float(res_ap3_mp),
            "saddle_ladder": saddle_ladder,
        },
        "ideal_codimension_kl_suite": kl_suite,
        "exhaustive_gf2_census": {
            "coprime_tail": census_coprime_tail,
            "ap6_tail": census_ap6_tail,
            "ap3_tail": census_ap3_tail,
            "crossover_sweep": crossover_sweep,
            "random_32_keys": rand_rows,
            "random_32_summary": {
                "count": len(rand_rows),
                "total_vectors": len(rand_rows) * 376_992,
                "exceed_iid_count": sum(1 for r in rand_rows if r["exceeds_iid"]),
                "mean_true_dfr": float(np.mean([r["f2_rs_dfr_exact"] for r in rand_rows])),
                "mean_iid_dfr": float(np.mean([r["f2_iid_binomial"] for r in rand_rows])),
                "mean_ratio": float(np.mean([r["f2_rs_dfr_exact"] for r in rand_rows]))
                / float(np.mean([r["f2_iid_binomial"] for r in rand_rows])),
            },
            "max_int_sum_conservation_dev": max_int_dev,
        },
        "hqc_nist_round4_suite": hqc_suite,
    }
    out_path = Path(__file__).resolve().parent / "02_solve.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[02_solve] Completed in {elapsed:.3f}s -> {out_path.name}")
    print(
        f"  Contour diff={float(max_contour_diff):.2e} | "
        f"KL inv diff={kl_suite['max_inv_thm_deptR_diff']:.2e} | "
        f"Max int conservation dev={max_int_dev} | "
        f"Rand > iid: {out['exhaustive_gf2_census']['random_32_summary']['exceed_iid_count']}/32"
    )
    for lvl_name, lvl in hqc_suite["levels"].items():
        print(
            f"  {lvl_name}: log2(DFR_iid)={lvl['log2_dfr_iid_fht_ub']:.2f}, "
            f"SP_disp={lvl['log2_sp_dispersed']:.2f} vs SP_ap={lvl['log2_sp_ap_locked']:.2f} "
            f"(gap=+{lvl['ap_vs_dispersed_log2_gap']:.2f} bits)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
