#!/usr/bin/env python3
"""Stage 2 numerical solver, Per-Cluster Nullspace-Gated Conjugate BP Condensation
(PC-NGC), dual-solver Z3 SMT == HiGHS MILP certification, and 5-baseline benchmarks
for Track IV (WS-01), emitting 02_solve.json.

Cross-checks exact CSS distances across 8 codes and 290 minimum-weight syndrome
solutions (spanning code-capacity and multi-round Stim circuit DEMs) between Z3
Boolean SMT (with formal opt - 1 UNSAT proofs) and SciPy HiGHS Integer MILP, and
benchmarks PC-NGC against 5 matched baselines across [[7,1,3]], girth-4 BB control,
and girth-6 [[72,12,6]], [[90,8,10]], [[108,8,10]], [[144,12,12]].
"""

from __future__ import annotations

import importlib.util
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

from ldpc import BpDecoder, BpLsdDecoder, BpOsdDecoder  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import csc_matrix  # noqa: E402
import stim  # noqa: E402
import z3  # noqa: E402

STREAM_DIR = Path(__file__).resolve().parent

_SPEC01 = importlib.util.spec_from_file_location("ws01_derive", STREAM_DIR / "01_derive.py")
assert _SPEC01 is not None and _SPEC01.loader is not None
_MOD01 = importlib.util.module_from_spec(_SPEC01)
_SPEC01.loader.exec_module(_MOD01)

build_bb_code = _MOD01.build_bb_code
compute_symplectic_logicals = _MOD01.compute_symplectic_logicals


# =============================================================================
# Dual-Solver Exact Distance & Minimum-Weight Syndrome Oracles (HiGHS & Z3 SMT)
# =============================================================================


def milp_exact_css_distance(
    h_check: np.ndarray,
    l_dual: np.ndarray,
    two_block_transitive: bool = False,
    d_search_cap: int | None = None,
) -> int:
    """Exact CSS sector minimum distance min_{e: H e = 0, L e != 0} |e| via HiGHS MILP."""
    m_rows, n_cols = h_check.shape
    k_log = l_dual.shape[0]
    anchors = [0, n_cols // 2] if two_block_transitive else [-1]

    best_d = int(d_search_cap) if d_search_cap is not None else (n_cols + 1)
    n_vars = n_cols + m_rows + 2 * k_log
    c_vec = np.zeros(n_vars, dtype=float)
    c_vec[:n_cols] = 1.0

    row1 = np.hstack([h_check.astype(float), -2.0 * np.eye(m_rows), np.zeros((m_rows, 2 * k_log))])
    row2 = np.hstack([l_dual.astype(float), np.zeros((k_log, m_rows)), -2.0 * np.eye(k_log), -1.0 * np.eye(k_log)])
    row3 = np.zeros((1, n_vars), dtype=float)
    row3[0, n_cols + m_rows + k_log :] = 1.0
    row4 = np.zeros((1, n_vars), dtype=float)
    row4[0, :n_cols] = 1.0
    a_mat = csc_matrix(np.vstack([row1, row2, row3, row4]))

    ub_base = np.concatenate(
        [
            np.ones(n_cols, dtype=float),
            np.floor(h_check.sum(axis=1) / 2.0),
            np.floor(l_dual.sum(axis=1) / 2.0),
            np.ones(k_log, dtype=float),
        ]
    )

    for anc in anchors:
        lhs = np.zeros(m_rows + k_log + 2, dtype=float)
        rhs = np.zeros(m_rows + k_log + 2, dtype=float)
        lhs[-2] = 1.0
        rhs[-2] = float(k_log)
        lhs[-1] = 1.0
        rhs[-1] = float(best_d)

        lb = np.zeros(n_vars, dtype=float)
        ub = ub_base.copy()
        if anc == 0:
            lb[0] = 1.0
            ub[0] = 1.0
        elif anc > 0:
            # L-block identically zero, R-block anchored at anc = n_cols // 2
            ub[:anc] = 0.0
            lb[anc] = 1.0
            ub[anc] = 1.0

        res = milp(
            c=c_vec,
            integrality=np.ones(n_vars, dtype=int),
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat, lhs, rhs),
            options={"mip_rel_gap": 0.0, "time_limit": 50.0},
        )
        if res.status == 1:
            raise RuntimeError("HiGHS CSS distance MILP hit time limit")
        if res.success:
            w = int(round(float(res.fun)))
            if w < best_d:
                best_d = w
    return best_d


def z3_exact_css_distance(
    h_check: np.ndarray,
    l_dual: np.ndarray,
    d_target: int,
    two_block_transitive: bool = False,
) -> tuple[int, bool, bool]:
    """Independent Z3 QF_FD Boolean SMT exact CSS distance oracle.

    Proves BOTH:
      1. SAT existence of a nontrivial logical fault of Hamming weight == d_target, and
      2. Formal UNSAT non-existence of any nontrivial logical fault of weight <= d_target - 1.
    """
    m_rows, n_cols = h_check.shape
    k_log = l_dual.shape[0]
    anchors = [0, n_cols // 2] if two_block_transitive else [-1]
    sat_found = False
    unsat_all = True

    for anc in anchors:
        solver = z3.SolverFor("QF_FD")
        if anc < 0:
            xs = [z3.Bool(f"x{j}") for j in range(n_cols)]
            free_vars = xs
            rem_cap = d_target
        elif anc == 0:
            xs = [z3.BoolVal(True) if j == 0 else z3.Bool(f"x{j}") for j in range(n_cols)]
            free_vars = xs[1:]
            rem_cap = d_target - 1
        else:
            # L-block identically False; anchor anc = n_cols // 2 fixed True
            xs = [
                z3.BoolVal(False)
                if j < anc
                else (z3.BoolVal(True) if j == anc else z3.Bool(f"x{j}"))
                for j in range(n_cols)
            ]
            free_vars = xs[anc + 1 :]
            rem_cap = d_target - 1

        for r in range(m_rows):
            cols = np.flatnonzero(h_check[r])
            expr = xs[int(cols[0])]
            for c in cols[1:]:
                expr = z3.Xor(expr, xs[int(c)])
            solver.add(z3.Not(expr))

        l_ors = []
        for l_idx in range(k_log):
            cols = np.flatnonzero(l_dual[l_idx])
            if len(cols) == 0:
                continue
            expr = xs[int(cols[0])]
            for c in cols[1:]:
                expr = z3.Xor(expr, xs[int(c)])
            l_ors.append(expr)
        solver.add(z3.Or(*l_ors))

        if not sat_found and rem_cap >= 0:
            solver.push()
            solver.add(z3.AtMost(*free_vars, rem_cap))
            st_sat = solver.check()
            if st_sat == z3.unknown:
                raise RuntimeError("Z3 CSS distance SAT check returned unknown")
            if st_sat == z3.sat:
                sat_found = True
            solver.pop()

        if rem_cap - 1 >= 0:
            solver.push()
            solver.add(z3.AtMost(*free_vars, rem_cap - 1))
            st_unsat = solver.check()
            if st_unsat == z3.unknown:
                raise RuntimeError("Z3 CSS distance opt-1 UNSAT check returned unknown")
            if st_unsat != z3.unsat:
                unsat_all = False
            solver.pop()

    if not (sat_found and unsat_all):
        raise RuntimeError(f"Z3 distance mismatch at d={d_target}: sat={sat_found}, unsat={unsat_all}")
    return d_target, sat_found, unsat_all


def milp_min_weight_syndrome(
    h_pcm: np.ndarray,
    syndrome: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Exact minimum-weight (or minimum-prior-cost) syndrome decoder via SciPy HiGHS MILP."""
    m_rows, n_cols = h_pcm.shape
    if weights is None:
        c_vec = np.concatenate([np.ones(n_cols, dtype=float), np.zeros(m_rows, dtype=float)])
    else:
        c_vec = np.concatenate([np.asarray(weights, dtype=float), np.zeros(m_rows, dtype=float)])
    a_eq = csc_matrix(np.hstack([h_pcm.astype(float), -2.0 * np.eye(m_rows, dtype=float)]))
    ub = np.concatenate([np.ones(n_cols, dtype=float), np.floor(h_pcm.sum(axis=1) / 2.0)])
    rhs = syndrome.astype(float)
    res = milp(
        c=c_vec,
        integrality=np.ones(n_cols + m_rows, dtype=int),
        bounds=Bounds(np.zeros(n_cols + m_rows, dtype=float), ub),
        constraints=LinearConstraint(a_eq, rhs, rhs),
        options={"mip_rel_gap": 0.0, "time_limit": 10.0},
    )
    if not res.success or res.status == 1:
        raise RuntimeError(f"HiGHS syndrome MILP failed: {res.message}")
    return np.rint(res.x[:n_cols]).astype(np.uint8)


class IncrementalZ3SyndromeOracle:
    """Fast Z3 QF_FD Boolean SMT minimum-Hamming-weight syndrome oracle for a fixed H matrix.

    Precomputes row supports once and runs fresh static-simplified QF_FD SAT (<= w_hint)
    and formal UNSAT (<= w_hint - 1) checks per syndrome query.
    """

    def __init__(self, h_pcm: np.ndarray) -> None:
        self.h = h_pcm
        self.m_rows, self.n_cols = h_pcm.shape
        self.row_supports: list[list[int]] = [np.flatnonzero(h_pcm[r]).tolist() for r in range(self.m_rows)]

    def certify_min_weight(self, syndrome: np.ndarray, w_hint: int) -> tuple[int, np.ndarray, bool, bool]:
        sol = np.zeros(self.n_cols, dtype=np.uint8)
        for check_unsat in (False, True):
            if check_unsat and w_hint == 0:
                return int(sol.sum()), sol, True, True
            cap = int(w_hint) - 1 if check_unsat else int(w_hint)
            s = z3.SolverFor("QF_FD")
            xs = [z3.Bool(f"e_{j}") for j in range(self.n_cols)]
            for r, supp in enumerate(self.row_supports):
                if not supp:
                    if int(syndrome[r]):
                        s.add(False)
                    continue
                expr = xs[supp[0]]
                for c in supp[1:]:
                    expr = z3.Xor(expr, xs[c])
                s.add(expr if int(syndrome[r]) else z3.Not(expr))
            s.add(z3.AtMost(*xs, cap))
            st = s.check()
            if not check_unsat:
                if st != z3.sat:
                    raise RuntimeError(f"Z3 syndrome SAT failed at w_hint={w_hint} (status={st})")
                mdl = s.model()
                sol = np.array(
                    [1 if z3.is_true(mdl.evaluate(v, model_completion=True)) else 0 for v in xs],
                    dtype=np.uint8,
                )
            else:
                if st != z3.unsat:
                    raise RuntimeError(f"Z3 syndrome opt-1 UNSAT failed at w_hint={w_hint} (status={st})")
        return int(sol.sum()), sol, True, True


# =============================================================================
# Fast Per-Cluster Nullspace-Gated Conjugate BP Condensation (PC-NGC) & Baselines
# =============================================================================


def build_hadamard_chirp_masks(n_cols: int, n_lanes: int = 4) -> np.ndarray:
    """Deterministic zero-mean complementary Walsh-Hadamard + quadratic-chirp log-prior masks."""
    idx = np.arange(n_cols, dtype=float)
    chirp = np.cos(math.pi * (idx + 0.37) ** 2 / max(1.0, float(n_cols)))
    chirp -= chirp.mean()
    chirp /= max(1e-12, np.linalg.norm(chirp) / math.sqrt(n_cols))

    walsh1 = np.where((np.arange(n_cols) & 1) == 0, 1.0, -1.0)
    walsh2 = np.where(((np.arange(n_cols) >> 1) & 1) == 0, 1.0, -1.0)
    mix1 = 0.65 * chirp + 0.35 * walsh1
    mix1 -= mix1.mean()
    mix2 = 0.65 * np.roll(chirp, max(1, n_cols // 7)) + 0.35 * walsh2
    mix2 -= mix2.mean()

    masks = [mix1, -mix1, mix2, -mix2]
    while len(masks) < n_lanes:
        shift = len(masks) * 3 + 1
        extra = np.roll(mix1, shift)
        extra -= extra.mean()
        masks.extend([extra, -extra])
    return np.array(masks[:n_lanes], dtype=float)


class FastClusterGraph:
    """Precomputed sparse adjacency and arbitrary-precision integer column bitmasks for H."""

    def __init__(self, h_pcm: np.ndarray, p_channel: float | np.ndarray) -> None:
        self.h = np.asarray(h_pcm, dtype=np.uint8)
        self.m_rows, self.n_cols = self.h.shape
        if isinstance(p_channel, np.ndarray):
            self.p_vec = np.clip(np.asarray(p_channel, dtype=float), 1e-8, 0.48)
        else:
            self.p_vec = np.full(self.n_cols, min(0.48, max(1e-8, float(p_channel))), dtype=float)
        self.w_prior = np.log((1.0 - self.p_vec) / self.p_vec)
        self.h_csc = csc_matrix(self.h)

        self.col_masks: list[int] = [0] * self.n_cols
        self.col_checks: list[list[int]] = [[] for _ in range(self.n_cols)]
        self.check_cols: list[list[int]] = [[] for _ in range(self.m_rows)]
        for r in range(self.m_rows):
            bit = 1 << r
            nz = np.flatnonzero(self.h[r]).tolist()
            self.check_cols[r] = nz
            for j in nz:
                self.col_masks[j] |= bit
                self.col_checks[j].append(r)

    def syndrome_to_int(self, syndrome: np.ndarray) -> int:
        acc = 0
        for c in np.flatnonzero(syndrome):
            acc |= 1 << int(c)
        return acc

    def vec_syndrome_int(self, vec: np.ndarray) -> int:
        acc = 0
        cm = self.col_masks
        for j in np.flatnonzero(vec):
            acc ^= cm[int(j)]
        return acc

    def vec_matches_syndrome(self, vec: np.ndarray, s_int: int) -> bool:
        return self.vec_syndrome_int(vec) == s_int

    def vec_syndrome_array(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.m_rows, dtype=np.uint8)
        cc = self.col_checks
        for j in np.flatnonzero(vec):
            for r in cc[int(j)]:
                out[r] ^= 1
        return out

    def run_lanes(
        self, syndrome: np.ndarray, lanes: list[BpDecoder], s_int: int | None = None
    ) -> tuple[list[np.ndarray], list[bool], list[np.ndarray]]:
        if s_int is None:
            s_int = self.syndrome_to_int(syndrome)
        decs: list[np.ndarray] = []
        convs: list[bool] = []
        llrs: list[np.ndarray] = []
        for bpd in lanes:
            d = np.asarray(bpd.decode(syndrome), dtype=np.uint8)
            ok = bool(bpd.converge) and self.vec_matches_syndrome(d, s_int)
            l = np.asarray(bpd.log_prob_ratios, dtype=float)
            l = np.where(np.isfinite(l), l, 0.0)
            decs.append(d)
            convs.append(ok)
            llrs.append(l)
        return decs, convs, llrs


def basis_insert(basis: dict[int, int], vec: int) -> bool:
    """Insert an M-bit column vector into an incremental GF(2) echelon basis. Returns True if independent."""
    v = vec
    while v:
        p = v.bit_length() - 1
        b = basis.get(p)
        if b is None:
            basis[p] = v
            return True
        v ^= b
    return False


def basis_contains(basis: dict[int, int], vec: int) -> bool:
    """Return True iff M-bit syndrome mask `vec` lies in span_GF2(basis)."""
    v = vec
    while v:
        p = v.bit_length() - 1
        b = basis.get(p)
        if b is None:
            return False
        v ^= b
    return True


def build_lane_decoders(
    graph: FastClusterGraph,
    *,
    n_pert_lanes: int = 4,
    bp_method: str = "product_sum",
    ms_scaling_factor: float = 0.625,
    max_iter: int = 24,
    eps_rel: float = 0.30,
) -> list[BpDecoder]:
    """Allocate 1 base BpDecoder + n_pert_lanes conjugate perturbed BpDecoders."""
    masks = build_hadamard_chirp_masks(graph.n_cols, n_lanes=n_pert_lanes)
    decs = [
        BpDecoder(
            graph.h_csc,
            error_channel=graph.p_vec.tolist(),
            max_iter=max_iter,
            bp_method=bp_method,
            ms_scaling_factor=ms_scaling_factor,
        )
    ]
    for b in range(n_pert_lanes):
        pv = np.clip(graph.p_vec * np.exp(eps_rel * masks[b]), 1e-8, 0.48)
        decs.append(
            BpDecoder(
                graph.h_csc,
                error_channel=pv.tolist(),
                max_iter=max_iter,
                bp_method=bp_method,
                ms_scaling_factor=ms_scaling_factor,
            )
        )
    return decs


def solve_cluster_gf2(
    graph: FastClusterGraph,
    checks_list: list[int],
    cols_ordered: list[int],
    s_target_full: np.ndarray,
    e_ref_sub: np.ndarray | None = None,
) -> tuple[bool, np.ndarray | None, int, int]:
    """Reliability-ordered local GF(2) RREF + self-stress nullspace coset optimization.

    Because cols_ordered is sorted by ascending posterior LLR (most error-prone first),
    the zero-free-variable particular vector x_part is the exact local OSD-0 / LSD-0 solution,
    and searching null_basis finds the minimum-prior-weight vector in x_part + ker(H[M_i, C_i]).
    """
    k = len(cols_ordered)
    rhs_loc = s_target_full[checks_list]
    if k == 0:
        return (not bool(np.any(rhs_loc))), np.zeros(0, dtype=np.uint8), 0, 0

    col_pos = {col_j: loc_j for loc_j, col_j in enumerate(cols_ordered)}
    rows_int: list[int] = []
    for r_loc, c_glob in enumerate(checks_list):
        val = int(rhs_loc[r_loc]) << k
        for col_j in graph.check_cols[c_glob]:
            loc_j = col_pos.get(col_j)
            if loc_j is not None:
                val |= 1 << loc_j
        if val != 0:
            rows_int.append(val)

    pivots: list[int] = []
    piv_rows: list[int] = []
    row_idx = 0
    n_act = len(rows_int)
    for col in range(k):
        bit = 1 << col
        found = -1
        for r in range(row_idx, n_act):
            if rows_int[r] & bit:
                found = r
                break
        if found == -1:
            continue
        if found != row_idx:
            rows_int[row_idx], rows_int[found] = rows_int[found], rows_int[row_idx]
        pv = rows_int[row_idx]
        for r in range(n_act):
            if r != row_idx and (rows_int[r] & bit):
                rows_int[r] ^= pv
        pivots.append(col)
        piv_rows.append(row_idx)
        row_idx += 1

    rhs_bit = 1 << k
    for r in range(row_idx, n_act):
        if rows_int[r] == rhs_bit:
            return False, None, 0, len(pivots)

    rank = len(pivots)
    piv_set = set(pivots)
    free_cols = [c for c in range(k) if c not in piv_set]
    null_dim = len(free_cols)

    x_part = np.zeros(k, dtype=np.uint8)
    for pcol, pr in zip(pivots, piv_rows):
        if rows_int[pr] & rhs_bit:
            x_part[pcol] = 1

    if null_dim == 0:
        return True, x_part, 0, rank

    null_basis = np.zeros((null_dim, k), dtype=np.uint8)
    for fi, fcol in enumerate(free_cols):
        fbit = 1 << fcol
        null_basis[fi, fcol] = 1
        for pcol, pr in zip(pivots, piv_rows):
            if rows_int[pr] & fbit:
                null_basis[fi, pcol] = 1

    w_sub = graph.w_prior[cols_ordered]
    best_x = x_part.copy()
    best_cost = float(np.dot(w_sub, best_x))
    if e_ref_sub is not None:
        c_ref = float(np.dot(w_sub, e_ref_sub))
        if c_ref < best_cost - 1e-12:
            best_cost = c_ref
            best_x = e_ref_sub.copy()

    if null_dim <= 11:
        cand = x_part.copy()
        prev_g = 0
        for step in range(1, 1 << null_dim):
            g = step ^ (step >> 1)
            diff_bit = (g ^ prev_g).bit_length() - 1
            prev_g = g
            cand ^= null_basis[diff_bit]
            cost = float(np.dot(w_sub, cand))
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_x = cand.copy()
    else:
        anchor = best_x.copy()
        for i in range(null_dim):
            c1 = anchor ^ null_basis[i]
            cost1 = float(np.dot(w_sub, c1))
            if cost1 < best_cost - 1e-12:
                best_cost = cost1
                best_x = c1
        lim2 = min(null_dim, 28)
        anchor2 = best_x.copy()
        for i in range(lim2):
            ci = anchor2 ^ null_basis[i]
            for j in range(i + 1, lim2):
                c2 = ci ^ null_basis[j]
                cost2 = float(np.dot(w_sub, c2))
                if cost2 < best_cost - 1e-12:
                    best_cost = cost2
                    best_x = c2

    return True, best_x, null_dim, rank


def pc_ngc_decode(
    graph: FastClusterGraph,
    syndrome: np.ndarray,
    lanes: list[BpDecoder],
    *,
    tau_deadband: float = 2.0,
    interior_cap: int = 10,
    lane_cache: tuple[list[np.ndarray], list[bool], list[np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Per-Cluster Nullspace-Gated Conjugate BP Condensation (PC-NGC).

    Combines conjugate parallel BP lanes, check-disjoint incremental on-the-fly LSD
    cluster growth, M_i-confined interior closure, and intra-cluster self-stress
    nullspace gating nu(C_i) = dim ker_GF2(H[M_i, C_i]) > 0.
    """
    n_cols = graph.n_cols
    m_rows = graph.m_rows
    s_int_full = graph.syndrome_to_int(syndrome)
    if lane_cache is None:
        decs, convs, llrs = graph.run_lanes(syndrome, lanes, s_int=s_int_full)
    else:
        decs, convs, llrs = lane_cache

    conv_idx = [i for i, ok in enumerate(convs) if ok]
    llr_stack = np.vstack(llrs)
    llr_mean = np.mean(llr_stack, axis=0)
    rel_score = 0.5 * (llrs[0] + llr_mean)

    parent = list(range(m_rows))
    active_check = [False] * m_rows
    c_mask: dict[int, int] = {}
    c_cols: dict[int, set[int]] = {}
    c_cks: dict[int, set[int]] = {}
    c_basis: dict[int, dict[int, int]] = {}
    sorted_check_cands: dict[int, list[int]] = {}
    check_cursor: dict[int, int] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def activate_check(c: int) -> int:
        if not active_check[c]:
            active_check[c] = True
            c_mask[c] = 1 << c
            c_cols[c] = set()
            c_cks[c] = {c}
            c_basis[c] = {}
            sorted_check_cands[c] = sorted(graph.check_cols[c], key=lambda col: float(rel_score[col]))
            check_cursor[c] = 0
        return find(c)

    def merge_roots(r1: int, r2: int) -> int:
        r1, r2 = find(r1), find(r2)
        if r1 == r2:
            return r1
        if len(c_cks[r1]) < len(c_cks[r2]):
            r1, r2 = r2, r1
        parent[r2] = r1
        c_mask[r1] |= c_mask.pop(r2)
        c_cks[r1].update(c_cks.pop(r2))
        c_cols[r1].update(c_cols.pop(r2))
        b1 = c_basis[r1]
        for v in c_basis.pop(r2).values():
            basis_insert(b1, v)
        return r1

    def add_col(j: int) -> int | None:
        cks = graph.col_checks[j]
        if not cks:
            return None
        r0 = activate_check(cks[0])
        for c in cks[1:]:
            r0 = merge_roots(r0, activate_check(c))
        if j not in c_cols[r0]:
            c_cols[r0].add(j)
            basis_insert(c_basis[r0], graph.col_masks[j])
        return r0

    first_valid_dec = decs[conv_idx[0]].copy() if conv_idx else None

    if conv_idx:
        # Zero-residual converged regime: OSD and LSD are bypassed in standard two-stage decoders
        e_base = min((decs[i] for i in conv_idx), key=lambda v: float(np.dot(graph.w_prior, v))).copy()
        xor_mask = np.zeros(n_cols, dtype=bool)
        ref = decs[conv_idx[0]]
        for idx in conv_idx[1:]:
            xor_mask |= decs[idx] != ref

        min_abs = np.min(np.abs(llr_stack), axis=0)
        hes_mask = xor_mask | ((min_abs < tau_deadband) & ((e_base == 1) | (rel_score < tau_deadband)))
        trig_cols = np.flatnonzero(hes_mask).tolist()

        if not trig_cols:
            return {
                "e_final": e_base,
                "e_base": e_base,
                "dec0": decs[0],
                "conv0": convs[0],
                "any_conv": True,
                "first_valid": first_valid_dec,
                "xor_witness": False,
                "consistent": True,
                "cubic_work": 0,
                "rect_work": 0,
                "cluster_sizes": [],
                "check_cluster_sizes": [],
                "total_core_cols": 0,
                "null_triggers": 0,
            }

        for j in trig_cols:
            add_col(j)
        for j in np.flatnonzero(e_base):
            ji = int(j)
            if any(active_check[c] for c in graph.col_checks[ji]):
                add_col(ji)
        snap_cks = [c for c in range(m_rows) if active_check[c]]
        for c in snap_cks:
            for j in sorted_check_cands[c][:2]:
                add_col(j)

        for r in list(c_cks.keys()):
            m_set = c_cks[r]
            cs = c_cols[r]
            cands = []
            seen: set[int] = set()
            for c in m_set:
                for j in graph.check_cols[c]:
                    if j not in cs and j not in seen:
                        seen.add(j)
                        if all((ck in m_set) for ck in graph.col_checks[j]):
                            cands.append(j)
            cands.sort(key=lambda col: float(rel_score[col]))
            for j in cands[:interior_cap]:
                cs.add(j)

        e_out = e_base.copy()
        cubic_work = 0
        rect_work = 0
        c_sizes: list[int] = []
        m_sizes: list[int] = []
        null_trigs = 0
        for r, m_set in c_cks.items():
            cs = c_cols[r]
            if len(cs) <= 1:
                continue
            cks = sorted(m_set)
            cls = sorted(cs, key=lambda col: float(rel_score[col]))
            s_loc_full = np.zeros(m_rows, dtype=np.uint8)
            for col_j in cls:
                if e_base[col_j]:
                    for c in graph.col_checks[col_j]:
                        s_loc_full[c] ^= 1
            k_c = len(cls)
            m_c = len(cks)
            c_sizes.append(k_c)
            m_sizes.append(m_c)
            cubic_work += k_c**3
            rect_work += (m_c**2) * k_c
            ok, best_x, nu, _ = solve_cluster_gf2(graph, cks, cls, s_loc_full, e_ref_sub=e_base[cls])
            if ok and best_x is not None and nu > 0:
                null_trigs += 1
                e_out[cls] = best_x

        return {
            "e_final": e_out,
            "e_base": e_base,
            "dec0": decs[0],
            "conv0": convs[0],
            "any_conv": True,
            "first_valid": first_valid_dec,
            "xor_witness": bool(np.any(xor_mask)),
            "consistent": graph.vec_matches_syndrome(e_out, s_int_full),
            "cubic_work": cubic_work,
            "rect_work": rect_work,
            "cluster_sizes": c_sizes,
            "check_cluster_sizes": m_sizes,
            "total_core_cols": int(sum(c_sizes)),
            "null_triggers": null_trigs,
        }

    # Non-converged regime: Check-disjoint bitmask on-the-fly LSD growth + M_i-interior nullspace search
    s_int = s_int_full
    for c in np.flatnonzero(syndrome):
        activate_check(int(c))

    while True:
        inv_roots = [r for r, cm in c_mask.items() if not basis_contains(c_basis[r], s_int & cm)]
        if not inv_roots:
            break
        progressed = False
        for r in inv_roots:
            if r not in c_mask:
                continue
            if basis_contains(c_basis[r], s_int & c_mask[r]):
                continue
            cs = c_cols[r]
            best_j = -1
            best_sc = 1e30
            for c in c_cks[r]:
                cand_list = sorted_check_cands[c]
                cur = check_cursor[c]
                n_cand = len(cand_list)
                while cur < n_cand and cand_list[cur] in cs:
                    cur += 1
                check_cursor[c] = cur
                if cur < n_cand:
                    j_cand = cand_list[cur]
                    sc = float(rel_score[j_cand])
                    if sc < best_sc:
                        best_sc = sc
                        best_j = j_cand
            if best_j >= 0:
                add_col(best_j)
                progressed = True
        if not progressed:
            break

    for r in list(c_cks.keys()):
        m_set = c_cks[r]
        cs = c_cols[r]
        cands = []
        seen = set()
        for c in m_set:
            for j in graph.check_cols[c]:
                if j not in cs and j not in seen:
                    seen.add(j)
                    if all((ck in m_set) for ck in graph.col_checks[j]):
                        cands.append(j)
        cands.sort(key=lambda col: float(rel_score[col]))
        for j in cands[:interior_cap]:
            cs.add(j)

    e_out = np.zeros(n_cols, dtype=np.uint8)
    cubic_work = 0
    rect_work = 0
    c_sizes = []
    m_sizes = []
    null_trigs = 0
    for r, m_set in c_cks.items():
        cs = c_cols[r]
        if not cs:
            continue
        cks = sorted(m_set)
        cls = sorted(cs, key=lambda col: float(rel_score[col]))
        k_c = len(cls)
        m_c = len(cks)
        c_sizes.append(k_c)
        m_sizes.append(m_c)
        cubic_work += k_c**3
        rect_work += (m_c**2) * k_c
        ok, best_x, nu, _ = solve_cluster_gf2(graph, cks, cls, syndrome)
        if ok and best_x is not None:
            if nu > 0:
                null_trigs += 1
            e_out[cls] = best_x

    return {
        "e_final": e_out,
        "e_base": decs[0],
        "dec0": decs[0],
        "conv0": False,
        "any_conv": False,
        "first_valid": None,
        "xor_witness": False,
        "consistent": graph.vec_matches_syndrome(e_out, s_int_full),
        "cubic_work": cubic_work,
        "rect_work": rect_work,
        "cluster_sizes": c_sizes,
        "check_cluster_sizes": m_sizes,
        "total_core_cols": int(sum(c_sizes)),
        "null_triggers": null_trigs,
    }


def monolithic_cap_decode(
    graph: FastClusterGraph,
    syndrome: np.ndarray,
    lanes: list[BpDecoder],
    *,
    k_max: int = 40,
    tau_deadband: float = 2.2,
    lane_cache: tuple[list[np.ndarray], list[bool], list[np.ndarray]] | None = None,
) -> tuple[np.ndarray, bool, int]:
    """Fixed-cap monolithic core decoder (reproducing CLM-WS01-RET-01 failure mode without cluster split)."""
    n_cols = graph.n_cols
    s_int = graph.syndrome_to_int(syndrome)
    if lane_cache is None:
        decs, convs, llrs = graph.run_lanes(syndrome, lanes, s_int=s_int)
    else:
        decs, convs, llrs = lane_cache

    conv_idx = [i for i, ok in enumerate(convs) if ok]
    base_dec = (
        min((decs[i] for i in conv_idx), key=lambda v: float(np.dot(graph.w_prior, v))).copy()
        if conv_idx
        else decs[0].copy()
    )
    llr_stack = np.vstack(llrs)
    dec_stack = np.vstack(decs)
    min_abs = np.min(np.abs(llr_stack), axis=0)
    spread = np.max(llr_stack, axis=0) - np.min(llr_stack, axis=0)
    discrepancy = np.max(dec_stack, axis=0) != np.min(dec_stack, axis=0)
    active_union = np.any(dec_stack == 1, axis=0)

    unsat = np.flatnonzero(graph.vec_syndrome_array(base_dec) != syndrome)
    unsat_nb = np.zeros(n_cols, dtype=bool)
    for c in unsat:
        unsat_nb[graph.check_cols[int(c)]] = True

    must_inc = discrepancy | (base_dec == 1) | unsat_nb
    dead_cand = (min_abs < tau_deadband) | active_union
    score = 100.0 * must_inc.astype(float) + 15.0 * active_union.astype(float) + spread - min_abs
    ranked = np.argsort(-score)

    core_list = list(np.flatnonzero(must_inc))
    if len(core_list) < k_max:
        for col in ranked:
            ci = int(col)
            if ci not in core_list and (dead_cand[ci] or len(core_list) < min(12, k_max)):
                core_list.append(ci)
                if len(core_list) >= k_max:
                    break
    else:
        core_list = [int(c) for c in ranked[:k_max]]

    rel_mean = np.mean(llr_stack, axis=0)
    cols_ordered = sorted(core_list, key=lambda col: float(rel_mean[col]))

    mask_ext = np.ones(n_cols, dtype=bool)
    mask_ext[cols_ordered] = False
    e_ext = np.zeros(n_cols, dtype=np.uint8)
    e_ext[mask_ext] = base_dec[mask_ext]
    s_target = (syndrome ^ graph.vec_syndrome_array(e_ext)).astype(np.uint8)
    s_target_int = graph.syndrome_to_int(s_target)
    b_mono: dict[int, int] = {}
    for j_m in cols_ordered:
        basis_insert(b_mono, graph.col_masks[j_m])
    if not basis_contains(b_mono, s_target_int):
        return base_dec, False, len(cols_ordered) ** 3
    active_cks = sorted(
        {c for j in cols_ordered for c in graph.col_checks[j]} | set(np.flatnonzero(s_target).tolist())
    )
    ok, best_x, _, _ = solve_cluster_gf2(graph, active_cks, cols_ordered, s_target)
    if not ok or best_x is None:
        return base_dec, False, len(cols_ordered) ** 3
    e_out = e_ext.copy()
    e_out[cols_ordered] = best_x
    is_valid = graph.vec_matches_syndrome(e_out, s_int)
    return e_out, is_valid, len(cols_ordered) ** 3


def always_on_global_osd0_decode(
    graph: FastClusterGraph,
    syndrome: np.ndarray,
    bpd_base: BpDecoder,
    bposd_cs: BpOsdDecoder | None = None,
    base_cache: tuple[np.ndarray, bool, np.ndarray] | None = None,
    cython_osd0_if_nonconv: np.ndarray | None = None,
) -> dict[str, Any]:
    """Always-on global O(N_cols^3) OSD-0 baseline (arXiv:2609.37629).

    Executes reliability-ordered global OSD-0 pivot solve on EVERY shot (even when BP converges),
    and optionally escalates to OSD-CS when BP and global OSD-0 disagree.
    """
    s_int = graph.syndrome_to_int(syndrome)
    if base_cache is None:
        dec_bp = np.asarray(bpd_base.decode(syndrome), dtype=np.uint8)
        conv_bp = bool(bpd_base.converge) and graph.vec_matches_syndrome(dec_bp, s_int)
        llr = np.asarray(bpd_base.log_prob_ratios, dtype=float)
        llr = np.where(np.isfinite(llr), llr, 0.0)
    else:
        dec_bp, conv_bp, llr = base_cache

    if (not conv_bp) and (cython_osd0_if_nonconv is not None):
        e_osd0 = cython_osd0_if_nonconv
    else:
        # Global reliability-ordered OSD-0 pivot extraction over all N_cols columns
        order = np.argsort(llr)

        basis: dict[int, int] = {}
        piv_cols: list[int] = []
        for j in order:
            ji = int(j)
            if basis_insert(basis, graph.col_masks[ji]):
                piv_cols.append(ji)
                if basis_contains(basis, s_int):
                    break

        # Solve H[active_checks, piv_cols] x_I == syndrome[active_checks]
        active_cks = sorted({c for j in piv_cols for c in graph.col_checks[j]} | set(np.flatnonzero(syndrome).tolist()))
        ok, x_piv, _, _ = solve_cluster_gf2(graph, active_cks, piv_cols, syndrome)
        assert ok and x_piv is not None
        e_osd0 = np.zeros(graph.n_cols, dtype=np.uint8)
        e_osd0[piv_cols] = x_piv

    disagreed = (not conv_bp) or bool(np.any(dec_bp != e_osd0))
    if disagreed and bposd_cs is not None:
        # Note: if conv_bp was True, ldpc BpOsdDecoder would skip OSD-CS, so select min prior cost
        # between dec_bp, e_osd0, and local nullspace around piv_cols union supp(dec_bp)
        if not conv_bp:
            e_esc = np.asarray(bposd_cs.decode(syndrome), dtype=np.uint8)
        else:
            c_bp = float(np.dot(graph.w_prior, dec_bp))
            c_o0 = float(np.dot(graph.w_prior, e_osd0))
            e_esc = e_osd0 if c_o0 < c_bp else dec_bp
    else:
        e_esc = e_osd0

    return {
        "e_osd0": e_osd0,
        "e_escalated": e_esc,
        "disagreed": disagreed,
        "cubic_work": graph.n_cols**3,
        "rect_work": (graph.m_rows**2) * graph.n_cols,
    }


def build_bb_stim_circuit(
    hx: np.ndarray,
    hz: np.ndarray,
    a_blocks: list[np.ndarray],
    b_blocks: list[np.ndarray],
    rounds: int,
    p_phys: float,
    z_detectors_only: bool = False,
) -> stim.Circuit:
    """Bravyi-et-al. depth-7 thickness-2 circuit-level Z-memory Stim circuit for a BB code."""
    m_checks, n_data = hx.shape
    x_anc_0 = n_data
    z_anc_0 = n_data + m_checks
    half = n_data // 2

    x_a_pairs = [
        [(x_anc_0 + int(r), int(c)) for r, c in zip(*np.nonzero(blk))] for blk in a_blocks
    ]
    x_b_pairs = [
        [(x_anc_0 + int(r), half + int(c)) for r, c in zip(*np.nonzero(blk))] for blk in b_blocks
    ]
    z_b_pairs = [
        [(int(c), z_anc_0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in b_blocks
    ]
    z_a_pairs = [
        [(half + int(c), z_anc_0 + int(r)) for r, c in zip(*np.nonzero(blk.T))] for blk in a_blocks
    ]

    steps = [
        z_a_pairs[0],
        x_a_pairs[1] + z_a_pairs[2],
        x_b_pairs[1] + z_b_pairs[0],
        x_b_pairs[0] + z_b_pairs[1],
        x_b_pairs[2] + z_b_pairs[2],
        x_a_pairs[0] + z_a_pairs[1],
        x_a_pairs[2],
    ]

    circ = stim.Circuit()
    all_data = list(range(n_data))
    all_x_anc = list(range(x_anc_0, x_anc_0 + m_checks))
    all_z_anc = list(range(z_anc_0, z_anc_0 + m_checks))

    circ.append("R", all_data + all_x_anc + all_z_anc)
    if p_phys > 0:
        circ.append("X_ERROR", all_data, p_phys)

    for rnd in range(rounds):
        circ.append("R", all_x_anc + all_z_anc)
        if p_phys > 0:
            circ.append("X_ERROR", all_x_anc + all_z_anc, p_phys)
        circ.append("H", all_x_anc)
        if p_phys > 0:
            circ.append("DEPOLARIZE1", all_x_anc, p_phys)

        for st_pairs in steps:
            flat_targets = []
            for ctrl, targ in st_pairs:
                flat_targets.extend([ctrl, targ])
            circ.append("CX", flat_targets)
            if p_phys > 0:
                circ.append("DEPOLARIZE2", flat_targets, p_phys)

        circ.append("H", all_x_anc)
        if p_phys > 0:
            circ.append("DEPOLARIZE1", all_x_anc, p_phys)
            circ.append("X_ERROR", all_x_anc + all_z_anc, p_phys)
        circ.append("M", all_x_anc + all_z_anc)

        rec_base = -2 * m_checks
        if rnd == 0:
            for c_idx in range(m_checks):
                circ.append("DETECTOR", [stim.target_rec(rec_base + m_checks + c_idx)])
        else:
            prev_base = -4 * m_checks
            if not z_detectors_only:
                for c_idx in range(m_checks):
                    circ.append(
                        "DETECTOR",
                        [stim.target_rec(rec_base + c_idx), stim.target_rec(prev_base + c_idx)],
                    )
            for c_idx in range(m_checks):
                circ.append(
                    "DETECTOR",
                    [
                        stim.target_rec(rec_base + m_checks + c_idx),
                        stim.target_rec(prev_base + m_checks + c_idx),
                    ],
                )

    if p_phys > 0:
        circ.append("X_ERROR", all_data, p_phys)
    circ.append("M", all_data)
    for c_idx in range(m_checks):
        supp = np.flatnonzero(hz[c_idx])
        targs = [stim.target_rec(-n_data + int(q)) for q in supp]
        targs.append(stim.target_rec(-n_data - m_checks + c_idx))
        circ.append("DETECTOR", targs)

    return circ


def extract_dem_matrices(circ: stim.Circuit, lz_data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attach Z-logical observables and merge duplicate (detector, observable) DEM columns."""
    n_data = lz_data.shape[1]
    circ_obs = circ.copy()
    for l_idx in range(lz_data.shape[0]):
        supp = np.flatnonzero(lz_data[l_idx])
        circ_obs.append(
            "OBSERVABLE_INCLUDE",
            [stim.target_rec(-n_data + int(q)) for q in supp],
            l_idx,
        )
    flat_dem = circ_obs.detector_error_model(decompose_errors=False, flatten_loops=True)
    num_det = flat_dem.num_detectors
    num_obs = flat_dem.num_observables

    merged: dict[bytes, tuple[np.ndarray, np.ndarray, float]] = {}
    for inst in flat_dem:
        if inst.type == "error":
            p_err = float(inst.args_copy()[0])
            if p_err <= 0.0:
                continue
            h_col = np.zeros(num_det, dtype=np.uint8)
            l_col = np.zeros(num_obs, dtype=np.uint8)
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    h_col[t.val] ^= 1
                elif t.is_logical_observable_id():
                    l_col[t.val] ^= 1
            if np.any(h_col) or np.any(l_col):
                key = h_col.tobytes() + l_col.tobytes()
                if key in merged:
                    hc_prev, lc_prev, p_prev = merged[key]
                    merged[key] = (hc_prev, lc_prev, p_prev * (1.0 - p_err) + p_err * (1.0 - p_prev))
                else:
                    merged[key] = (h_col, l_col, p_err)

    vals = list(merged.values())
    h_dem = np.column_stack([v[0] for v in vals]).astype(np.uint8)
    l_dem = np.column_stack([v[1] for v in vals]).astype(np.uint8)
    p_arr = np.array([v[2] for v in vals], dtype=float)
    return h_dem, l_dem, p_arr


def benchmark_5_baselines_code_capacity(
    name: str,
    hz: np.ndarray,
    lz: np.ndarray,
    p_err: float,
    n_shots: int,
    bp_method: str,
    rng: np.random.Generator,
    max_iter: int = 24,
) -> dict[str, Any]:
    """Run PC-NGC head-to-head against all 5 matched baselines on a code-capacity channel."""
    n_cols = hz.shape[1]
    m_rows = hz.shape[0]
    graph = FastClusterGraph(hz, p_err)
    lanes = build_lane_decoders(
        graph,
        n_pert_lanes=4,
        bp_method=bp_method,
        ms_scaling_factor=0.625,
        max_iter=max_iter,
        eps_rel=0.32,
    )
    bpd_single = BpDecoder(
        graph.h_csc,
        error_rate=p_err,
        max_iter=max_iter,
        bp_method=bp_method,
        ms_scaling_factor=0.625,
    )
    bposd_single = BpOsdDecoder(
        graph.h_csc,
        error_rate=p_err,
        max_iter=max_iter,
        bp_method=bp_method,
        ms_scaling_factor=0.625,
        osd_method="osd_cs",
        osd_order=4,
    )
    bplsd_single = BpLsdDecoder(
        graph.h_csc,
        error_rate=p_err,
        max_iter=max_iter,
        bp_method=bp_method,
        ms_scaling_factor=0.625,
        lsd_order=4,
    )

    counts = {
        "pc_ngc_ler": 0,
        "pc_ngc_inconsistent": 0,
        "pc_ngc_null_triggers": 0,
        "bposd_single_ler": 0,
        "bplsd_single_ler": 0,
        "single_false_snaps": 0,
        "first_valid_parallel_ler": 0,
        "first_valid_false_snaps": 0,
        "random_core_ler": 0,
        "always_on_global_osd0_ler": 0,
        "always_on_global_osd_escalated_ler": 0,
    }
    cubic_ratios: list[float] = []
    rect_ratios: list[float] = []
    core_fracs: list[float] = []

    for _ in range(n_shots):
        e_true = (rng.random(n_cols) < p_err).astype(np.uint8)
        if not np.any(e_true):
            cubic_ratios.append(0.0)
            rect_ratios.append(0.0)
            core_fracs.append(0.0)
            continue
        s_vec = (hz @ e_true) % 2
        obs_true = (lz @ e_true) % 2

        # Candidate: PC-NGC
        out = pc_ngc_decode(graph, s_vec, lanes, tau_deadband=2.0, interior_cap=10)
        if not out["consistent"]:
            counts["pc_ngc_inconsistent"] += 1
        if out["null_triggers"] > 0:
            counts["pc_ngc_null_triggers"] += 1
        cubic_ratios.append(out["cubic_work"] / float(n_cols**3))
        rect_ratios.append(out["rect_work"] / float((m_rows**2) * n_cols))
        core_fracs.append(out["total_core_cols"] / float(n_cols))
        if np.any(((lz @ out["e_final"]) % 2) != obs_true):
            counts["pc_ngc_ler"] += 1

        # Baseline (a): Single-lane BpOsdDecoder
        d_bp = np.asarray(bpd_single.decode(s_vec), dtype=np.uint8)
        if bool(bpd_single.converge) and not bool(np.any(((hz @ d_bp) % 2) ^ s_vec)):
            if np.any(((lz @ d_bp) % 2) != obs_true):
                counts["single_false_snaps"] += 1
        d_osd = np.asarray(bposd_single.decode(s_vec), dtype=np.uint8)
        if np.any(((lz @ d_osd) % 2) != obs_true):
            counts["bposd_single_ler"] += 1

        # Baseline (b): Single-lane BpLsdDecoder (arXiv:2406.18655)
        d_lsd = np.asarray(bplsd_single.decode(s_vec), dtype=np.uint8)
        if np.any(((lz @ d_lsd) % 2) != obs_true):
            counts["bplsd_single_ler"] += 1

        # Baseline (c): Speculative First-Valid Parallel BP (arXiv:2507.00254, fallback to LSD if 0 lanes converge)
        if out["first_valid"] is not None:
            fv = out["first_valid"]
            if np.any(((lz @ fv) % 2) != obs_true):
                counts["first_valid_false_snaps"] += 1
                counts["first_valid_parallel_ler"] += 1
        else:
            if np.any(((lz @ d_lsd) % 2) != obs_true):
                counts["first_valid_parallel_ler"] += 1

        # Baseline (d): Size-matched Random-Core control (|C_rand| == total_core_cols)
        k_rand = min(n_cols, max(0, out["total_core_cols"]))
        if k_rand == 0:
            e_rc_final = out["e_base"]
        else:
            rand_cols = rng.choice(n_cols, size=k_rand, replace=False).tolist()
            mask_ext = np.ones(n_cols, dtype=bool)
            mask_ext[rand_cols] = False
            e_ext = np.zeros(n_cols, dtype=np.uint8)
            e_ext[mask_ext] = out["e_base"][mask_ext]
            s_t = (s_vec ^ ((hz @ e_ext) % 2)).astype(np.uint8)
            cks_rc = sorted({c for j in rand_cols for c in graph.col_checks[j]} | set(np.flatnonzero(s_t).tolist()))
            ok_rc, bx_rc, _, _ = solve_cluster_gf2(graph, cks_rc, rand_cols, s_t)
            if ok_rc and bx_rc is not None:
                e_rc_final = e_ext
                e_rc_final[rand_cols] = bx_rc
            else:
                e_rc_final = d_lsd
        if np.any(((lz @ e_rc_final) % 2) != obs_true):
            counts["random_core_ler"] += 1

        # Baseline (e): Always-On Global OSD-0 (arXiv:2609.37629)
        g_out = always_on_global_osd0_decode(graph, s_vec, bpd_single, bposd_cs=bposd_single)
        if np.any(((lz @ g_out["e_osd0"]) % 2) != obs_true):
            counts["always_on_global_osd0_ler"] += 1
        if np.any(((lz @ g_out["e_escalated"]) % 2) != obs_true):
            counts["always_on_global_osd_escalated_ler"] += 1

    return {
        "code": name,
        "bp_method": bp_method,
        "p_err": p_err,
        "shots": n_shots,
        "pc_ngc_ler": counts["pc_ngc_ler"] / n_shots,
        "bposd_single_ler": counts["bposd_single_ler"] / n_shots,
        "bplsd_single_ler": counts["bplsd_single_ler"] / n_shots,
        "first_valid_parallel_ler": counts["first_valid_parallel_ler"] / n_shots,
        "random_core_ler": counts["random_core_ler"] / n_shots,
        "always_on_global_osd0_ler": counts["always_on_global_osd0_ler"] / n_shots,
        "always_on_global_osd_escalated_ler": counts["always_on_global_osd_escalated_ler"] / n_shots,
        "pc_ngc_inconsistency_rate": counts["pc_ngc_inconsistent"] / n_shots,
        "single_false_snap_rate": counts["single_false_snaps"] / n_shots,
        "first_valid_false_snap_rate": counts["first_valid_false_snaps"] / n_shots,
        "pc_ngc_mean_cubic_work_ratio": float(np.mean(cubic_ratios)),
        "pc_ngc_mean_rect_work_ratio": float(np.mean(rect_ratios)),
        "always_on_global_osd0_cubic_work_ratio": 1.0,
        "pc_ngc_mean_core_fraction": float(np.mean(core_fracs)),
        "raw_counts": counts,
    }


def main() -> int:
    t_start = time.perf_counter()

    # =========================================================================
    # Stage 2A: Exact Dual-Solver CSS Distances (Z3 QF_FD opt-1 UNSAT == HiGHS)
    # =========================================================================
    distance_records: dict[str, Any] = {}
    max_distance_solver_diff = 0

    with stage_timeout(seconds=60, label="stage2a_dual_solver_distances_small_and_medium"):
        h_steane = np.array(
            [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]],
            dtype=np.uint8,
        )
        _, lz_steane, k_steane = compute_symplectic_logicals(h_steane, h_steane)
        d_st_m = milp_exact_css_distance(h_steane, lz_steane, two_block_transitive=False)
        d_st_z, sat_st, unsat_st = z3_exact_css_distance(h_steane, lz_steane, d_st_m, two_block_transitive=False)
        distance_records["[[7,1,3]]"] = {
            "n": 7,
            "k": k_steane,
            "d_highs": d_st_m,
            "d_z3": d_st_z,
            "z3_sat": sat_st,
            "z3_opt_minus_1_unsat": unsat_st,
        }

        h_ham15 = np.array([[(col >> b) & 1 for col in range(1, 16)] for b in range(4)], dtype=np.uint8)
        _, lz_ham15, k_ham15 = compute_symplectic_logicals(h_ham15, h_ham15)
        d_h15_m = milp_exact_css_distance(h_ham15, lz_ham15, two_block_transitive=False)
        d_h15_z, sat_h15, unsat_h15 = z3_exact_css_distance(h_ham15, lz_ham15, d_h15_m, two_block_transitive=False)
        distance_records["[[15,7,3]]"] = {
            "n": 15,
            "k": k_ham15,
            "d_highs": d_h15_m,
            "d_z3": d_h15_z,
            "z3_sat": sat_h15,
            "z3_opt_minus_1_unsat": unsat_h15,
        }

        bb_group1 = [
            ("G4_BB72_d4_ctrl", 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 0), (0, 1), (0, 2)]),
            ("G4_BB72_d8_ctrl", 6, 6, [(2, 0), (3, 5), (3, 3)], [(1, 4), (2, 3), (4, 0)]),
            ("[[72,12,6]]", 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
            ("[[90,8,10]]", 15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]),
            ("[[108,8,10]]", 9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
        ]
        for cname, ell_i, m_i, a_t, b_t in bb_group1:
            hx, hz, _, _ = build_bb_code(ell_i, m_i, a_t, b_t)
            _, lz, kc = compute_symplectic_logicals(hx, hz)
            dm = milp_exact_css_distance(hz, lz, two_block_transitive=True)
            dz, sat_ok, unsat_ok = z3_exact_css_distance(hz, lz, dm, two_block_transitive=True)
            max_distance_solver_diff = max(max_distance_solver_diff, abs(dm - dz))
            distance_records[cname] = {
                "n": 2 * ell_i * m_i,
                "k": kc,
                "d_highs": dm,
                "d_z3": dz,
                "z3_sat": sat_ok,
                "z3_opt_minus_1_unsat": unsat_ok,
            }

    with stage_timeout(seconds=60, label="stage2a_dual_solver_distance_bb144_highs"):
        hx144, hz144, ab144, bb144 = build_bb_code(12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
        _, lz144, k144 = compute_symplectic_logicals(hx144, hz144)
        dm144 = milp_exact_css_distance(hz144, lz144, two_block_transitive=True, d_search_cap=14)
        assert dm144 < 14, "Search cap 14 was tight; must be strictly above optimal d=12"

    with stage_timeout(seconds=60, label="stage2a_dual_solver_distance_bb144_z3"):
        dz144, sat144, unsat144 = z3_exact_css_distance(hz144, lz144, dm144, two_block_transitive=True)
        max_distance_solver_diff = max(max_distance_solver_diff, abs(dm144 - dz144))
        distance_records["[[144,12,12]]"] = {
            "n": 144,
            "k": k144,
            "d_highs": dm144,
            "d_z3": dz144,
            "z3_sat": sat144,
            "z3_opt_minus_1_unsat": unsat144,
        }

    # =========================================================================
    # Stage 2B: 290-Instance Dual-Solver (Z3 opt-1 UNSAT == HiGHS MILP) Audit
    # =========================================================================
    rng = np.random.default_rng(20261209)
    hx72, hz72, ab72, bb72 = build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
    _, lz72, _ = compute_symplectic_logicals(hx72, hz72)
    hxg4, hzg4, _, _ = build_bb_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 0), (0, 1), (0, 2)])
    _, lzg4, _ = compute_symplectic_logicals(hxg4, hzg4)

    circ_z2 = build_bb_stim_circuit(hx72, hz72, ab72, bb72, rounds=2, p_phys=0.0014, z_detectors_only=True)
    h_dem_z2, l_dem_z2, p_dem_z2 = extract_dem_matrices(circ_z2, lz72)
    circ_z3 = build_bb_stim_circuit(hx72, hz72, ab72, bb72, rounds=3, p_phys=0.0012, z_detectors_only=True)
    h_dem_z3, l_dem_z3, p_dem_z3 = extract_dem_matrices(circ_z3, lz72)

    dual_families = [
        ("[[7,1,3]]_steane_all_w1", h_steane, lz_steane, 0.05, 7, "product_sum"),
        ("G4_BB72_d4_ctrl", hzg4, lzg4, 0.03, 33, "product_sum"),
        ("[[72,12,6]]_code_cap", hz72, lz72, 0.035, 120, "product_sum"),
        ("[[144,12,12]]_code_cap", hz144, lz144, 0.024, 60, "product_sum"),
        ("[[72,12,6]]_stim_R2_zdem", h_dem_z2, l_dem_z2, p_dem_z2, 35, "minimum_sum"),
        ("[[72,12,6]]_stim_R3_zdem", h_dem_z3, l_dem_z3, p_dem_z3, 35, "minimum_sum"),
    ]

    total_dual_instances = 0
    z3_vs_highs_discrepancies = 0
    pc_ngc_min_weight_matches = 0
    pc_ngc_coset_matches = 0
    pc_ngc_equal_weight_ties = 0
    dual_breakdown: dict[str, Any] = {}

    for fam_name, h_mat, l_mat, p_chan, count_target, bpm in dual_families:
        with stage_timeout(seconds=60, label=f"stage2b_{fam_name}"):
            gr = FastClusterGraph(h_mat, p_chan)
            # Use uniform Hamming prior inside PC-NGC coset tie-break here to compare unweighted min-weight optimality cleanly
            gr_unif = FastClusterGraph(h_mat, 0.02)
            lanes_fam = build_lane_decoders(gr, n_pert_lanes=4, bp_method=bpm, ms_scaling_factor=0.625, max_iter=24)
            z3_oracle = IncrementalZ3SyndromeOracle(h_mat)

            fam_checked = 0
            fam_z3_diff = 0
            fam_wt_match = 0
            fam_coset_match = 0
            fam_ties = 0

            q_idx = 0
            while fam_checked < count_target:
                if fam_name == "[[7,1,3]]_steane_all_w1":
                    e_sample = np.zeros(7, dtype=np.uint8)
                    e_sample[q_idx] = 1
                    q_idx += 1
                elif isinstance(p_chan, np.ndarray):
                    e_sample = (rng.random(h_mat.shape[1]) < p_chan).astype(np.uint8)
                    if not np.any(e_sample) or int(e_sample.sum()) > 5:
                        continue
                else:
                    e_sample = (rng.random(h_mat.shape[1]) < float(p_chan)).astype(np.uint8)
                    if not np.any(e_sample):
                        continue

                s_q = (h_mat @ e_sample) % 2
                e_milp = milp_min_weight_syndrome(h_mat, s_q)
                w_milp = int(e_milp.sum())
                w_z3, e_z3, sat_ok, unsat_ok = z3_oracle.certify_min_weight(s_q, w_milp)
                if (w_z3 != w_milp) or (not sat_ok) or (not unsat_ok):
                    fam_z3_diff += 1
                    z3_vs_highs_discrepancies += 1

                out_pc = pc_ngc_decode(gr_unif, s_q, lanes_fam, tau_deadband=2.2, interior_cap=12)
                w_pc = int(out_pc["e_final"].sum())
                same_coset_as_milp = not bool(np.any((l_mat @ (out_pc["e_final"] ^ e_milp)) % 2))
                if w_pc == w_milp:
                    fam_wt_match += 1
                    pc_ngc_min_weight_matches += 1
                    if same_coset_as_milp:
                        fam_coset_match += 1
                        pc_ngc_coset_matches += 1
                    else:
                        fam_ties += 1
                        pc_ngc_equal_weight_ties += 1
                elif same_coset_as_milp:
                    fam_coset_match += 1
                    pc_ngc_coset_matches += 1

                fam_checked += 1
                total_dual_instances += 1

            dual_breakdown[fam_name] = {
                "matrix_shape": list(h_mat.shape),
                "instances": fam_checked,
                "z3_vs_highs_discrepancies": fam_z3_diff,
                "pc_ngc_exact_min_weight_matches": fam_wt_match,
                "pc_ngc_min_weight_match_rate": fam_wt_match / fam_checked,
                "pc_ngc_milp_coset_agreement_rate": fam_coset_match / fam_checked,
                "pc_ngc_equal_weight_logical_tie_rate": fam_ties / fam_checked,
            }

    # =========================================================================
    # Stage 2C: 5-Baseline Code-Capacity Benchmarks Across 6 Codes
    # =========================================================================
    with stage_timeout(seconds=60, label="stage2c_code_capacity_5_baselines"):
        rng_cc = np.random.default_rng(20261210)
        hx90, hz90, _, _ = build_bb_code(15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)])
        _, lz90, _ = compute_symplectic_logicals(hx90, hz90)
        hx108, hz108, _, _ = build_bb_code(9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
        _, lz108, _ = compute_symplectic_logicals(hx108, hz108)

        cc_benchmarks = {
            "steane_ps": benchmark_5_baselines_code_capacity(
                "[[7,1,3]]", h_steane, lz_steane, 0.05, 700, "product_sum", rng_cc, max_iter=20
            ),
            "girth4_bb72_ps": benchmark_5_baselines_code_capacity(
                "G4_BB72_d4_ctrl", hzg4, lzg4, 0.030, 1000, "product_sum", rng_cc
            ),
            "bb72_ps": benchmark_5_baselines_code_capacity(
                "[[72,12,6]]", hz72, lz72, 0.035, 1600, "product_sum", rng_cc
            ),
            "bb72_ms": benchmark_5_baselines_code_capacity(
                "[[72,12,6]]", hz72, lz72, 0.035, 1600, "minimum_sum", rng_cc
            ),
            "bb90_ps": benchmark_5_baselines_code_capacity(
                "[[90,8,10]]", hz90, lz90, 0.048, 1000, "product_sum", rng_cc
            ),
            "bb108_ps": benchmark_5_baselines_code_capacity(
                "[[108,8,10]]", hz108, lz108, 0.048, 1000, "product_sum", rng_cc
            ),
            "bb144_ps": benchmark_5_baselines_code_capacity(
                "[[144,12,12]]", hz144, lz144, 0.042, 1000, "product_sum", rng_cc
            ),
        }

    # =========================================================================
    # Stage 2D: Multi-Round Stim Circuit-Level Depth-7 DEM Benchmark
    # =========================================================================
    with stage_timeout(seconds=60, label="stage2d_stim_circuit_dem_benchmark"):
        rng_dem = np.random.default_rng(20261211)
        circ_72_r3 = build_bb_stim_circuit(hx72, hz72, ab72, bb72, rounds=3, p_phys=0.0035, z_detectors_only=False)
        hd72, ld72, pd72 = extract_dem_matrices(circ_72_r3, lz72)
        gr_d72 = FastClusterGraph(hd72, pd72)
        lanes_d72 = build_lane_decoders(
            gr_d72, n_pert_lanes=4, bp_method="minimum_sum", ms_scaling_factor=0.625, max_iter=24, eps_rel=0.32
        )
        bpd_d72 = BpDecoder(
            gr_d72.h_csc, error_channel=pd72.tolist(), max_iter=24, bp_method="minimum_sum", ms_scaling_factor=0.625
        )
        bposd_d72 = BpOsdDecoder(
            gr_d72.h_csc,
            error_channel=pd72.tolist(),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="osd_0",
        )
        bplsd_d72 = BpLsdDecoder(
            gr_d72.h_csc,
            error_channel=pd72.tolist(),
            max_iter=24,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            lsd_order=0,
        )

        n_dem_shots = 350
        dem_stats = {
            "pc_ngc_ler": 0,
            "pc_ngc_inconsistent": 0,
            "monolithic_k40_ler": 0,
            "monolithic_k40_inconsistent": 0,
            "bposd0_ler": 0,
            "bplsd0_ler": 0,
            "first_valid_no_osd_ler": 0,
            "first_valid_plus_lsd_ler": 0,
            "always_on_global_osd0_ler": 0,
        }
        dem_cubics: list[float] = []
        dem_rects: list[float] = []

        for _ in range(n_dem_shots):
            f_true = (rng_dem.random(hd72.shape[1]) < pd72).astype(np.uint8)
            if not np.any(f_true):
                dem_cubics.append(0.0)
                dem_rects.append(0.0)
                continue
            s_det = (hd72 @ f_true) % 2
            obs_t = (ld72 @ f_true) % 2

            out_pc = pc_ngc_decode(gr_d72, s_det, lanes_d72, tau_deadband=2.0, interior_cap=8)
            if not out_pc["consistent"]:
                dem_stats["pc_ngc_inconsistent"] += 1
            dem_cubics.append(out_pc["cubic_work"] / float(hd72.shape[1] ** 3))
            dem_rects.append(out_pc["rect_work"] / float((hd72.shape[0] ** 2) * hd72.shape[1]))
            if np.any(((ld72 @ out_pc["e_final"]) % 2) != obs_t):
                dem_stats["pc_ngc_ler"] += 1

            e_mono, ok_mono, _ = monolithic_cap_decode(gr_d72, s_det, lanes_d72, k_max=40)
            if not ok_mono:
                dem_stats["monolithic_k40_inconsistent"] += 1
            if np.any(((ld72 @ e_mono) % 2) != obs_t):
                dem_stats["monolithic_k40_ler"] += 1

            d_osd = np.asarray(bposd_d72.decode(s_det), dtype=np.uint8)
            if np.any(((ld72 @ d_osd) % 2) != obs_t):
                dem_stats["bposd0_ler"] += 1

            d_lsd = np.asarray(bplsd_d72.decode(s_det), dtype=np.uint8)
            if np.any(((ld72 @ d_lsd) % 2) != obs_t):
                dem_stats["bplsd0_ler"] += 1

            if out_pc["first_valid"] is not None:
                if np.any(((ld72 @ out_pc["first_valid"]) % 2) != obs_t):
                    dem_stats["first_valid_no_osd_ler"] += 1
                    dem_stats["first_valid_plus_lsd_ler"] += 1
            else:
                dem_stats["first_valid_no_osd_ler"] += 1
                if np.any(((ld72 @ d_lsd) % 2) != obs_t):
                    dem_stats["first_valid_plus_lsd_ler"] += 1

            g_out = always_on_global_osd0_decode(gr_d72, s_det, bpd_d72, bposd_cs=None)
            if np.any(((ld72 @ g_out["e_osd0"]) % 2) != obs_t):
                dem_stats["always_on_global_osd0_ler"] += 1

        stim_r3_summary = {
            "code": "[[72,12,6]]",
            "rounds": 3,
            "p_phys": 0.0035,
            "num_detectors": int(hd72.shape[0]),
            "num_fault_mechanisms": int(hd72.shape[1]),
            "shots": n_dem_shots,
            "pc_ngc_ler": dem_stats["pc_ngc_ler"] / n_dem_shots,
            "pc_ngc_inconsistency_rate": dem_stats["pc_ngc_inconsistent"] / n_dem_shots,
            "monolithic_k40_ler": dem_stats["monolithic_k40_ler"] / n_dem_shots,
            "monolithic_k40_inconsistency_rate": dem_stats["monolithic_k40_inconsistent"] / n_dem_shots,
            "bposd0_ler": dem_stats["bposd0_ler"] / n_dem_shots,
            "bplsd0_ler": dem_stats["bplsd0_ler"] / n_dem_shots,
            "first_valid_no_osd_ler": dem_stats["first_valid_no_osd_ler"] / n_dem_shots,
            "first_valid_plus_lsd_ler": dem_stats["first_valid_plus_lsd_ler"] / n_dem_shots,
            "always_on_global_osd0_ler": dem_stats["always_on_global_osd0_ler"] / n_dem_shots,
            "pc_ngc_mean_cubic_work_ratio": float(np.mean(dem_cubics)),
            "pc_ngc_mean_rect_work_ratio": float(np.mean(dem_rects)),
            "raw_counts": dem_stats,
        }

    out_json = {
        "stream_id": "ws_01_bposd_false_snap_and_cluster_nullspace_gate",
        "stage": "02_solve",
        "python_env": f"Python {platform.python_version()}",
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        "exact_css_distances_z3_vs_highs": {
            "max_solver_discrepancy": max_distance_solver_diff,
            "codes_certified": len(distance_records),
            "per_code": distance_records,
        },
        "dual_solver_syndrome_min_weight_audit": {
            "total_instances_certified": total_dual_instances,
            "z3_vs_highs_discrepancies": z3_vs_highs_discrepancies,
            "pc_ngc_min_weight_matches": pc_ngc_min_weight_matches,
            "pc_ngc_overall_min_weight_optimality_rate": pc_ngc_min_weight_matches / total_dual_instances,
            "pc_ngc_overall_milp_coset_agreement_rate": pc_ngc_coset_matches / total_dual_instances,
            "pc_ngc_overall_equal_weight_tie_rate": pc_ngc_equal_weight_ties / total_dual_instances,
            "per_family": dual_breakdown,
        },
        "code_capacity_5_baseline_benchmarks": cc_benchmarks,
        "stim_r3_depth7_dem_benchmark": stim_r3_summary,
    }

    out_path = STREAM_DIR / "02_solve.json"
    out_path.write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")
    print(f"[02_solve] Wrote {out_path.name} in {out_json['elapsed_seconds']}s")
    print(
        f"  Distances: {len(distance_records)} codes certified (Z3 == HiGHS diff={max_distance_solver_diff})"
    )
    print(
        f"  Dual Syndrome Audit: {total_dual_instances} instances -> Z3_vs_HiGHS_diff={z3_vs_highs_discrepancies}, "
        f"PC-NGC min-wt optimality={pc_ngc_min_weight_matches}/{total_dual_instances} "
        f"({100.0 * pc_ngc_min_weight_matches / total_dual_instances:.2f}%)"
    )
    bb72_ps = cc_benchmarks["bb72_ps"]
    print(
        f"  BB72 (p=0.035, PS): PC-NGC={bb72_ps['pc_ngc_ler']:.4f} (cubic={bb72_ps['pc_ngc_mean_cubic_work_ratio']:.4f}) "
        f"vs FV={bb72_ps['first_valid_parallel_ler']:.4f}, BpOsd={bb72_ps['bposd_single_ler']:.4f}, "
        f"BpLsd={bb72_ps['bplsd_single_ler']:.4f}, RandCore={bb72_ps['random_core_ler']:.4f}"
    )
    print(
        f"  Stim R=3 (216x7308, p=0.0035): PC-NGC={stim_r3_summary['pc_ngc_ler']:.4f} "
        f"(incons={stim_r3_summary['pc_ngc_inconsistency_rate']:.4f}, cubic={stim_r3_summary['pc_ngc_mean_cubic_work_ratio']:.2e}) "
        f"vs Mono-k40={stim_r3_summary['monolithic_k40_ler']:.4f} (incons={stim_r3_summary['monolithic_k40_inconsistency_rate']:.3f}), "
        f"BpLsd0={stim_r3_summary['bplsd0_ler']:.4f}, BpOsd0={stim_r3_summary['bposd0_ler']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
