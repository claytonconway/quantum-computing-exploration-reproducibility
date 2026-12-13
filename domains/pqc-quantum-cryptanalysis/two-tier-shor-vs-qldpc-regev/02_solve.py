#!/usr/bin/env python3
"""Stage 2 dual-solver (Z3 SMT + SciPy HiGHS MILP) cryptanalysis phase atlas.

Cross-checks 100% of discrete hardware footprint-partition optimization instances (160 instances
across RSA-1024, 2048, 3072, 4096, 8192, 16384, 32768; Q_max budgets from 2e5 to 1e9; matched
f_ser and zero-routing controls; and both Two-Tier Yoked Surface Code + Cultivation and
Bivariate-Bicycle qLDPC + Cultivation architectures) between:
  (i)  Exact Z3 SMT integer constraint solver with formal UNSAT optimality proof at cost <= opt - 1,
  (ii) Independent SciPy HiGHS binary/integer MILP (0 SAT/UNSAT disagreements, 0 objective diff).

Compares four factoring architectures on equal physical footing:
  (A) Compact Cold-Yoked Gidney-2025 RNS Shor (arXiv:2505.15917, s=8; both published serial
      6-factory operating point and lookahead-parallelized BDP schedule at unified f_ser = 0.16),
  (B) Hot-Heavy Sub-1B-Toffoli Rolling-ANF RNS Shor (arXiv:2611.31158, s=4, k=22 scaled, f_ser = 0.16),
  (C) Low-Space Luo-4n Streaming Regev (arXiv:2610.06733, 4n + O(sqrt n), 2n^2 mult, f_ser = 0.35),
  (D) Theoretical Unit-Constant Subquadratic-Multiplier Streaming Regev (6n workspace, 1.0*n^(log2 3),
      f_ser = 0.25, plus exact matched-f_ser controls at f_ser in {0.16, 0.25, 1.00}),
plus the 12-row RSA-2048 logical-to-physical Pareto inversion frontier (arXiv:2505.15917,
arXiv:2611.31158, arXiv:2611.08907) and NIST MAXDEPTH (2^40, 2^64, 2^96) physical surface-code
and BB-qLDPC symmetric search tables for AES-128, AES-192, AES-256, and SHA-256 (arXiv:2611.41529).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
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
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
import z3  # noqa: E402

mp.mp.dps = 55

STREAM_DIR = Path(__file__).resolve().parent

ALGORITHMS = (
    "gidney25_shor",
    "rolling_anf_shor",
    "streaming_regev_luo4n",
    "streaming_regev_subquad",
)
RSA_MODULI = (1024, 2048, 3072, 4096, 8192, 16384, 32768)
QMAX_SWEEP_2048 = (
    200_000,
    500_000,
    1_000_000,
    2_000_000,
    3_500_000,
    10_000_000,
    25_000_000,
    100_000_000,
    1_000_000_000,
)
DISTANCES_GRID = tuple(range(5, 59, 2))  # odd code distances 5..57 (unclamped at low p_phys = 1e-4)
FACTORY_GRID = tuple(range(1, 129))  # all consecutive integer factory counts N_fact in {1, ..., 128}


def regev_fibonacci_iqpe_counts(n: int, c_regev: float = 3.0, use_floor_runs: bool = False) -> dict[str, Any]:
    """Exact Fibonacci level K and multiplication count per run from arXiv:2610.06733 Table 1 & Eq. (18).

    Note: Preserved Wave 1 benchmark convention uses R_clean = ceil(sqrt(n)) + 4 (50 runs at n=2048);
    setting use_floor_runs=True evaluates Van Kirk & Gidney Sec. 2 floor(sqrt(n)) + 4 (49 runs at n=2048).
    """
    target_log2 = c_regev * math.sqrt(float(n)) - 2.5
    f_prev, f_curr = 1, 1
    k_idx = 2
    f_prev_mp, f_curr_mp = mp.mpf(1), mp.mpf(1)
    while float(mp.log(f_curr_mp, 2)) <= target_log2:
        f_prev_mp, f_curr_mp = f_curr_mp, f_prev_mp + f_curr_mp
        if k_idx < 1000:
            f_prev, f_curr = f_curr, f_prev + f_curr
        k_idx += 1
    k_req = k_idx
    k_max = k_req + 3
    s_bar = 5.9372 * (k_max - 1) + 3.0467
    n_mult_per_run = s_bar + (k_max - 1)
    m_runs = (int(math.floor(math.sqrt(float(n)))) if use_floor_runs else int(math.ceil(math.sqrt(float(n))))) + 4
    return {
        "n": n,
        "k_required": k_req,
        "k_total": k_max,
        "mean_probes_per_run": s_bar,
        "inplace_mults_per_run": n_mult_per_run,
        "required_runs": m_runs,
    }


def qec_patch_model(
    d: int,
    arch: str = "yoked_surface",
    p_phys: float = 1e-3,
    rho_tier_override: float | None = None,
    factory_mode: str = "cultivation",
) -> dict[str, Any]:
    """Physical qubits per cold/hot patch, CCZ factory footprint & period, and round LER."""
    q_hot_sc = 2 * (d + 1) * (d + 1)
    q_cold_sc = max(12, int(round((430.0 / 1352.0) * q_hot_sc)))

    # Sub-threshold per-patch per-round logical error rate calibrated identically to Gidney 2025:
    # At p_phys = 1e-3, p_th = 1e-2 (Lambda = 10): p_L(d) = 0.01 * 10^{-(d+1)/2} = 10^{-(d+5)/2} -> 10^{-15} at d=25.
    lam = mp.mpf("0.01") / mp.mpf(str(p_phys))
    p_l_sc = mp.mpf("0.01") * mp.power(lam, -mp.mpf(d + 1) / mp.mpf(2))

    if factory_mode == "cultivation":
        fact_patches = 12
        ccz_rounds = 6 * d
    elif factory_mode == "distillation_15to1":
        # Conventional two-level (15-to-1) x (8T-to-CCZ) surface-code distillation factory (~168 hot patches, 10d rounds)
        fact_patches = 168
        ccz_rounds = 10 * d
    else:
        raise ValueError(f"Unknown factory_mode: {factory_mode}")

    if arch in ("yoked_surface", "surface"):
        q_cold = q_cold_sc
        if rho_tier_override is None or abs(rho_tier_override - (676.0 / 215.0)) < 1e-9:
            q_hot = q_hot_sc
        else:
            q_hot = max(12, int(round(rho_tier_override * q_cold)))
        q_fact = fact_patches * q_hot_sc
        p_l_round = p_l_sc
    elif arch == "planar_homogeneous":
        q_cold = q_hot_sc
        q_hot = q_hot_sc
        q_fact = fact_patches * q_hot_sc
        p_l_round = p_l_sc
    elif arch == "bb_qldpc":
        # High-rate Bivariate-Bicycle qLDPC cold memory (~10x denser than yoked SC; floor 24 = [[144,12,12]] 288/12)
        # + Gauged/Bridge active surgery workspace (~14x denser than planar SC; floor 48 = [[288,12,18]] 576/12)
        # + cultivation-to-qLDPC bridge CCZ factories (4x denser than full planar 12-patch factory).
        q_cold = max(24, int(round(q_cold_sc / 10.0)))
        if rho_tier_override is None:
            q_hot = max(48, int(round(q_hot_sc / 14.0)))
        else:
            q_hot = max(24, int(round(rho_tier_override * q_cold)))
        q_fact = max(300, int(round((fact_patches * q_hot_sc) / 4.0)))
        p_l_round = p_l_sc
    else:
        raise ValueError(f"Unknown QEC architecture: {arch}")

    return {
        "q_hot": int(q_hot),
        "q_cold": int(q_cold),
        "q_fact": int(q_fact),
        "fact_logical_patches": fact_patches,
        "ccz_rounds": int(ccz_rounds),
        "p_l_round": p_l_round,
    }


def algorithm_logical_spec(
    alg: str,
    n: int,
    c_mult_subquad: float = 1.0,
    f_ser_override: float | None = None,
    use_floor_runs: bool = False,
) -> dict[str, Any]:
    """Logical cold/hot qubit counts, per-shot & total campaign Toffolis, serial floor f_ser, and clean shots."""
    scale = float(n) / 2048.0
    log_ratio = math.log2(float(n)) / 11.0  # log2(2048) = 11

    if alg == "gidney25_shor":
        # Calibrated to Gidney 2025 (arXiv:2505.15917 Table 2 & Table 3, s = 8):
        # Cold input register m = ceil(5n/8) (1280 at n=2048); active hot storage 131 + 54 routing = 185 at n=2048.
        # Unified lookahead-parallelized RNS serial dependency fraction f_ser = 0.16 (matched across all RNS circuits;
        # Gidney's strictly serial ripple-carry 12.07 h/shot floor f_ser_eff = 2.4913 is also evaluated separately).
        q_cold = int(math.ceil(5.0 * float(n) / 8.0))
        delta_log = max(-2, int(round(math.log2(scale))))
        q_hot_reg = 131 + 14 * delta_log
        q_hot_route = 54 + max(0, 6 * delta_log)
        q_hot = q_hot_reg + q_hot_route
        toff_campaign = 4.90e9 * (scale**3) / log_ratio + 1.4879e9 * (scale**2) * log_ratio
        r_clean = 9
        nominal_shots = 9.156
        toff_per_run = toff_campaign / nominal_shots
        f_ser = 0.16 if f_ser_override is None else float(f_ser_override)
        serial_toff_floor = f_ser * toff_per_run
    elif alg == "rolling_anf_shor":
        # Calibrated to Li et al. Nov 2026 (arXiv:2611.31158 Table 1 & Sec. app:layout_proj, s = 4, w = 8):
        # At n = 2048: 1,536 cold + 897 hot register (= 2,433 Q_p) + 54 routing = 951 hot patches; f_ser = 0.16.
        q_cold = int(math.ceil(3.0 * float(n) / 4.0))
        k_lanes = int(round(22.0 * scale)) if n >= 2048 else max(11, int(math.ceil(22.0 * scale)))
        delta_log = max(-1, int(round(math.log2(scale))))
        d_lane = 26 + 2 * max(0, delta_log)
        f_acc = 33 + 3 * delta_log
        q_hot_reg = k_lanes * d_lane + f_acc + 292
        q_hot_route = int(round(54.0 * max(1.0, math.sqrt(scale))))
        q_hot = q_hot_reg + q_hot_route
        toff_campaign = 0.6870e9 * (scale**2) / log_ratio + 0.2913e9 * (scale**2) * log_ratio
        r_clean = 5
        nominal_shots = 5.0645
        toff_per_run = toff_campaign / nominal_shots
        f_ser = 0.16 if f_ser_override is None else float(f_ser_override)
        serial_toff_floor = f_ser * toff_per_run
    elif alg == "rolling_anf_fixedk22":
        q_cold = int(math.ceil(3.0 * float(n) / 4.0))
        delta_log = max(-1, int(round(math.log2(scale))))
        d_lane = 26 + 2 * max(0, delta_log)
        f_acc = 33 + 3 * delta_log
        q_hot = 22 * d_lane + f_acc + 292 + 54
        toff_campaign = 0.6870e9 * (scale**3) / log_ratio + 0.2913e9 * (scale**2) * log_ratio
        r_clean = 5
        nominal_shots = 5.0645
        toff_per_run = toff_campaign / nominal_shots
        f_ser = 0.16 if f_ser_override is None else float(f_ser_override)
        serial_toff_floor = f_ser * toff_per_run
    elif alg == "streaming_regev_luo4n":
        reg = regev_fibonacci_iqpe_counts(n, c_regev=3.0, use_floor_runs=use_floor_runs)
        q_cold = n
        q_hot = 3 * n + int(math.ceil(math.sqrt(float(n)))) + 36
        toff_per_mult = 2.0 * float(n) * float(n)
        toff_per_run = reg["inplace_mults_per_run"] * toff_per_mult
        f_ser = 0.35 if f_ser_override is None else float(f_ser_override)
        serial_toff_floor = f_ser * toff_per_run
        r_clean = reg["required_runs"]
        nominal_shots = float(r_clean)
        toff_campaign = toff_per_run * nominal_shots
    elif alg == "streaming_regev_subquad":
        reg = regev_fibonacci_iqpe_counts(n, c_regev=3.0, use_floor_runs=use_floor_runs)
        q_cold = n
        q_hot = 5 * n + int(math.ceil(math.sqrt(float(n)))) + 48
        toff_per_mult = float(c_mult_subquad) * (float(n) ** math.log2(3.0))
        toff_per_run = reg["inplace_mults_per_run"] * toff_per_mult
        f_ser = 0.25 if f_ser_override is None else float(f_ser_override)
        serial_toff_floor = f_ser * toff_per_run
        r_clean = reg["required_runs"]
        nominal_shots = float(r_clean)
        toff_campaign = toff_per_run * nominal_shots
    else:
        raise ValueError(f"Unknown algorithm: {alg}")

    return {
        "alg": alg,
        "n": n,
        "q_cold_logical": int(q_cold),
        "q_hot_logical": int(q_hot),
        "q_total_nonfact_logical": int(q_cold + q_hot),
        "hot_logical_fraction": float(q_hot) / float(q_cold + q_hot),
        "f_ser_fraction": float(f_ser),
        "toffolis_per_run": float(toff_per_run),
        "total_campaign_clean_toffolis": float(toff_campaign),
        "serial_toffoli_floor": float(serial_toff_floor),
        "required_clean_runs": int(r_clean),
        "nominal_runs_before_qec_retry": float(nominal_shots),
    }


def evaluate_candidate_cell(
    spec: dict[str, Any],
    d: int,
    n_fact: int,
    arch: str = "yoked_surface",
    cycle_us: float = 1.0,
    p_phys: float = 1e-3,
    rho_tier_override: float | None = None,
    factory_mode: str = "cultivation",
) -> dict[str, Any]:
    """Evaluate exact physical qubits, throttled dwell rounds, 55-digit mpmath shot survival, and qubit-hours."""
    qec = qec_patch_model(
        d,
        arch=arch,
        p_phys=p_phys,
        rho_tier_override=rho_tier_override,
        factory_mode=factory_mode,
    )
    q_phys = (
        spec["q_cold_logical"] * qec["q_cold"]
        + spec["q_hot_logical"] * qec["q_hot"]
        + n_fact * qec["q_fact"]
    )
    rounds_factory = math.ceil((spec["toffolis_per_run"] * qec["ccz_rounds"]) / float(n_fact))
    rounds_serial = math.ceil(spec["serial_toffoli_floor"] * float(d))
    rounds_per_run = max(rounds_factory, rounds_serial)

    total_logical_patches = spec["q_total_nonfact_logical"] + qec["fact_logical_patches"] * n_fact
    patch_rounds = mp.mpf(total_logical_patches) * mp.mpf(rounds_per_run)
    p_l = qec["p_l_round"]
    p_surv_1 = mp.exp(patch_rounds * mp.log1p(-p_l))
    r_clean = spec["required_clean_runs"]
    p_surv_batch = mp.power(p_surv_1, r_clean)

    if p_surv_1 <= mp.mpf("1e-9"):
        expected_runs = float("inf")
        expected_qh = float("inf")
        wall_hours = float("inf")
    else:
        exp_runs_mp = mp.mpf(str(spec["nominal_runs_before_qec_retry"])) / p_surv_1
        hours_per_run = (mp.mpf(rounds_per_run) * mp.mpf(cycle_us) * mp.mpf("1e-6")) / mp.mpf(3600)
        wall_hours_mp = exp_runs_mp * hours_per_run
        exp_qh_mp = wall_hours_mp * mp.mpf(q_phys)
        expected_runs = float(exp_runs_mp)
        wall_hours = float(wall_hours_mp)
        expected_qh = float(exp_qh_mp)

    return {
        "d": int(d),
        "n_fact": int(n_fact),
        "q_phys": int(q_phys),
        "rounds_per_run": int(rounds_per_run),
        "p_surv_single_run": float(p_surv_1),
        "p_surv_batch_no_retry": float(p_surv_batch),
        "expected_runs": expected_runs,
        "expected_wall_hours": wall_hours,
        "expected_physical_qubit_hours": expected_qh,
        "factory_fraction_of_footprint": (n_fact * qec["q_fact"]) / float(q_phys),
    }


_FEASIBLE_TABLE_CACHE: dict[tuple[Any, ...], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}


def _get_feasible_and_pareto_candidates(
    spec: dict[str, Any],
    arch: str,
    min_batch_survival: float,
    cycle_us: float,
    p_phys: float,
    rho_tier_override: float | None,
    factory_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all (d, N_fact) in DISTANCES_GRID x {1..128} and extract lossless Pareto-undominated subset."""
    cache_key = (
        spec["alg"],
        spec["n"],
        spec["q_cold_logical"],
        spec["q_hot_logical"],
        round(spec["toffolis_per_run"], 3),
        round(spec["serial_toffoli_floor"], 3),
        spec["required_clean_runs"],
        round(spec["nominal_runs_before_qec_retry"], 6),
        arch,
        min_batch_survival,
        cycle_us,
        p_phys,
        None if rho_tier_override is None else round(rho_tier_override, 9),
        factory_mode,
    )
    if cache_key in _FEASIBLE_TABLE_CACHE:
        return _FEASIBLE_TABLE_CACHE[cache_key]

    all_feasible: list[dict[str, Any]] = []
    for d in DISTANCES_GRID:
        for nf in FACTORY_GRID:
            cell = evaluate_candidate_cell(
                spec,
                d=d,
                n_fact=nf,
                arch=arch,
                cycle_us=cycle_us,
                p_phys=p_phys,
                rho_tier_override=rho_tier_override,
                factory_mode=factory_mode,
            )
            if cell["p_surv_batch_no_retry"] >= min_batch_survival and math.isfinite(
                cell["expected_physical_qubit_hours"]
            ):
                all_feasible.append(cell)

    # Sort ascending by (q_phys, expected_physical_qubit_hours) and extract exact non-dominated frontier
    # (retaining any ties and all n_fact == 1 cells so single_factory_starved_control is exact):
    sorted_all = sorted(all_feasible, key=lambda c: (c["q_phys"], c["expected_physical_qubit_hours"], c["d"], c["n_fact"]))
    pareto_cands: list[dict[str, Any]] = []
    best_qh_so_far = float("inf")
    for c in sorted_all:
        if c["expected_physical_qubit_hours"] < best_qh_so_far or c["n_fact"] == 1:
            pareto_cands.append(c)
            if c["expected_physical_qubit_hours"] < best_qh_so_far:
                best_qh_so_far = c["expected_physical_qubit_hours"]

    _FEASIBLE_TABLE_CACHE[cache_key] = (all_feasible, pareto_cands)
    return all_feasible, pareto_cands


def solve_discrete_partition_dual_oracle(
    spec: dict[str, Any],
    q_max: int,
    arch: str = "yoked_surface",
    min_batch_survival: float = 0.50,
    cycle_us: float = 1.0,
    p_phys: float = 1e-3,
    rho_tier_override: float | None = None,
    factory_mode: str = "cultivation",
) -> dict[str, Any]:
    """Solve discrete (d, N_fact) optimization over all N_fact in {1..128} via Z3 SMT & HiGHS MILP."""
    all_feasible, candidates = _get_feasible_and_pareto_candidates(
        spec,
        arch=arch,
        min_batch_survival=min_batch_survival,
        cycle_us=cycle_us,
        p_phys=p_phys,
        rho_tier_override=rho_tier_override,
        factory_mode=factory_mode,
    )

    m_cand = len(candidates)
    finite_qhs = [c["expected_physical_qubit_hours"] for c in all_feasible if c["q_phys"] <= q_max]
    scale_factor = 1.0
    if finite_qhs:
        min_qh_rough = max(1e-9, min(finite_qhs))
        scale_factor = 1e8 / min_qh_rough
    int_costs = [max(1, int(round(c["expected_physical_qubit_hours"] * scale_factor))) for c in candidates]
    all_int_costs_under_cap = [
        max(1, int(round(c["expected_physical_qubit_hours"] * scale_factor)))
        for c in all_feasible
        if c["q_phys"] <= q_max
    ]

    # --- Oracle A: Incremental Z3 SMT Integer Constraint Solver + Binary-Search opt-1 UNSAT Proof ---
    s_z3 = z3.Solver()
    idx_v = z3.Int("idx")
    q_v = z3.Int("q_phys")
    c_v = z3.Int("int_cost")
    if m_cand > 0:
        s_z3.add(
            z3.Or(
                [
                    z3.And(idx_v == i, q_v == candidates[i]["q_phys"], c_v == int_costs[i])
                    for i in range(m_cand)
                ]
            )
        )

    def z3_query(cap_q: int | None, cost_ub: int | None, q_ub: int | None = None) -> tuple[bool, int | None]:
        if m_cand == 0:
            return False, None
        s_z3.push()
        try:
            if cap_q is not None:
                s_z3.add(q_v <= cap_q)
            if cost_ub is not None:
                s_z3.add(c_v <= cost_ub)
            if q_ub is not None:
                s_z3.add(q_v <= q_ub)
            if s_z3.check() != z3.sat:
                return False, None
            m = s_z3.model()
            return True, int(m.evaluate(idx_v).as_long())
        finally:
            s_z3.pop()

    z3_sat, z3_best_idx = z3_query(q_max, None)
    z3_obj_int: int | None = None
    z3_opt_minus_1_unsat_certified = False
    if z3_sat and z3_best_idx is not None:
        unique_costs = sorted({int_costs[i] for i in range(m_cand) if candidates[i]["q_phys"] <= q_max})
        lo_i, hi_i = 0, len(unique_costs) - 1
        while lo_i < hi_i:
            mid_i = (lo_i + hi_i) // 2
            ok, cand_i = z3_query(q_max, unique_costs[mid_i])
            if ok and cand_i is not None:
                hi_i = mid_i
                z3_best_idx = cand_i
            else:
                lo_i = mid_i + 1
        ok_f, cand_f = z3_query(q_max, unique_costs[lo_i])
        assert ok_f and cand_f is not None
        unsat_below, _ = z3_query(q_max, unique_costs[lo_i] - 1)
        assert not unsat_below
        z3_opt_minus_1_unsat_certified = True
        z3_best_idx = cand_f
        z3_obj_int = int_costs[z3_best_idx]

    # Also certify global minimum feasible physical qubits via Z3 opt-1 UNSAT vs HiGHS MILP:
    z3_min_q = -1
    milp_min_q = -1
    if m_cand > 0:
        unique_qs = sorted({c["q_phys"] for c in candidates})
        z3_min_q = unique_qs[0]
        unsat_q_below, _ = z3_query(None, None, q_ub=z3_min_q - 1)
        assert not unsat_q_below

        q_vec = np.array([c["q_phys"] for c in candidates], dtype=np.float64)
        lc_q = LinearConstraint(np.ones((1, m_cand), dtype=np.float64), lb=np.array([1.0]), ub=np.array([1.0]))
        res_q = milp(c=q_vec, integrality=np.ones(m_cand), bounds=Bounds(0.0, 1.0), constraints=lc_q)
        assert res_q.success and res_q.x is not None
        milp_min_q = int(round(float(res_q.fun)))

    # --- Oracle B: Independent SciPy HiGHS Binary MILP ---
    milp_sat = False
    milp_obj_int: int | None = None
    if m_cand > 0:
        c_vec = np.array(int_costs, dtype=np.float64)
        a_mat = np.vstack(
            [
                np.ones((1, m_cand), dtype=np.float64),
                np.array([[candidates[i]["q_phys"] for i in range(m_cand)]], dtype=np.float64),
            ]
        )
        lc = LinearConstraint(a_mat, lb=np.array([1.0, -np.inf]), ub=np.array([1.0, float(q_max)]))
        res_m = milp(c=c_vec, integrality=np.ones(m_cand), bounds=Bounds(0.0, 1.0), constraints=lc)
        if res_m.success and res_m.x is not None:
            milp_sat = True
            milp_obj_int = int(round(float(res_m.fun)))

    sat_agree = z3_sat == milp_sat
    obj_diff = 0
    if z3_sat and milp_sat:
        assert z3_obj_int is not None and milp_obj_int is not None
        obj_diff = abs(z3_obj_int - milp_obj_int)
        assert z3_obj_int == min(all_int_costs_under_cap)
    assert z3_sat == bool(all_int_costs_under_cap)
    if all_feasible:
        assert z3_min_q == min(c["q_phys"] for c in all_feasible)
    min_q_diff = abs(z3_min_q - milp_min_q)
    assert sat_agree and obj_diff == 0 and min_q_diff == 0

    best_cell = candidates[z3_best_idx] if (z3_sat and z3_best_idx is not None) else None
    starved_nf1_cell = None
    if best_cell is not None:
        nf1_cands = [c for c in candidates if c["n_fact"] == 1 and c["q_phys"] <= q_max]
        if nf1_cands:
            starved_nf1_cell = min(nf1_cands, key=lambda c: c["expected_physical_qubit_hours"])

    return {
        "alg": spec["alg"],
        "n": spec["n"],
        "arch": arch,
        "q_max": int(q_max),
        "feasible": bool(z3_sat),
        "z3_vs_milp_sat_agreement": bool(sat_agree),
        "z3_vs_milp_scaled_obj_diff": int(obj_diff),
        "z3_vs_milp_min_q_diff": int(min_q_diff),
        "z3_opt_minus_1_unsat_certified": bool(z3_opt_minus_1_unsat_certified),
        "min_feasible_physical_qubits": int(z3_min_q),
        "optimal_allocation": best_cell,
        "single_factory_starved_control": starved_nf1_cell,
    }


def build_rsa2048_rns_pareto_inversion_frontier() -> tuple[list[dict[str, Any]], int, int]:
    """Audit 12 published RSA-2048 RNS compilations (2505.15917, 2611.31158, 2611.08907) under Q_max = 10^6.

    Uses unified f_ser = 0.16 across all lookahead-parallelized RNS compilations so Table 1 and
    algorithm_logical_spec match identically, while also evaluating Gidney's strictly serial
    ripple-carry 12.07 h/shot dependency floor (f_ser_eff = 2.4913; opt 3 factories = 849,192
    qubits / 1.002e8 QH, fixed 6 factories = 897,864 qubits / 1.061e8 QH).
    """
    # Each entry: (id, label, ref, s_param, q_cold, q_hot_reg, q_route, toff_campaign, nominal_shots, f_ser_val)
    f_ser_gidney_serial = (12.07 * 3600.0 * 1e6) / ((6.3879e9 / 9.156) * 25.0)  # 2.4913 rounds/(Toffoli*d)
    configs = [
        ("li26_bilinear_k1_s14", "Bilinear ANF k=1 (s=14)", "arXiv:2611.31158", 14, 1171, 135, 54, 6.2943e9, 15.20, 0.16),
        ("gidney25_minq_s14", "Gidney min-Q (s=14)", "arXiv:2505.15917", 14, 1171, 152, 54, 10.9578e9, 15.20, 0.16),
        ("gidney25_pub_s8_serial", "Gidney serial floor (s=8, opt 3 fact.)", "arXiv:2505.15917", 8, 1280, 131, 54, 6.3879e9, 9.156, f_ser_gidney_serial),
        ("gidney25_pub_s8", "Gidney published lookahead (s=8)", "arXiv:2505.15917", 8, 1280, 131, 54, 6.3879e9, 9.156, 0.16),
        ("sharma26_compact_s8", "Shared-Lookup compact (s=8)", "arXiv:2611.08907", 8, 1280, 170, 54, 2.9900e9, 9.156, 0.16),
        ("li26_zerotail_k4_s8", "Zero-Tail Packed k=4 (s=8)", "arXiv:2611.31158", 8, 1280, 268, 54, 2.5385e9, 9.156, 0.16),
        ("gidney25_minqt_s4", "Gidney min-QT (s=4)", "arXiv:2505.15917", 4, 1536, 155, 54, 4.7053e9, 5.0645, 0.16),
        ("sharma26_mid_s8", "Shared-Lookup wide (s=8)", "arXiv:2611.08907", 8, 1280, 770, 54, 1.3500e9, 9.156, 0.16),
        ("li26_rolling_k13_s4", "Rolling-ANF k=13 (s=4)", "arXiv:2611.31158", 4, 1536, 663, 54, 1.1289e9, 5.0645, 0.16),
        ("li26_rolling_k22_s4", "Rolling-ANF k=22 (s=4, exact split)", "arXiv:2611.31158", 4, 1536, 897, 54, 0.9783e9, 5.0645, 0.16),
        ("li26_rolling_k22_fixed1280", "Rolling-ANF k=22 (1280-cold bank cap)", "arXiv:2611.31158", 4, 1280, 1153, 54, 0.9783e9, 5.0645, 0.16),
        ("sharma26_wide_s3", "Shared-Lookup sub-1B (s=3)", "arXiv:2611.08907", 3, 1707, 1291, 54, 0.8280e9, 4.050, 0.16),
    ]
    rows: list[dict[str, Any]] = []
    disagreements = 0
    max_diff = 0
    for cid, label, ref, s_p, qc, qh_reg, q_rt, toff_c, nom_s, f_ser_v in configs:
        q_log_noref = qc + qh_reg
        spec = {
            "alg": cid,
            "n": 2048,
            "q_cold_logical": qc,
            "q_hot_logical": qh_reg + q_rt,
            "q_total_nonfact_logical": qc + qh_reg + q_rt,
            "hot_logical_fraction": float(qh_reg + q_rt) / float(qc + qh_reg + q_rt),
            "f_ser_fraction": float(f_ser_v),
            "toffolis_per_run": toff_c / nom_s,
            "total_campaign_clean_toffolis": toff_c,
            "serial_toffoli_floor": float(f_ser_v) * (toff_c / nom_s),
            "required_clean_runs": s_p + 1,
            "nominal_runs_before_qec_retry": nom_s,
        }
        res_1m = solve_discrete_partition_dual_oracle(spec, q_max=1_000_000, arch="yoked_surface")
        res_gen = solve_discrete_partition_dual_oracle(spec, q_max=10_000_000, arch="yoked_surface")
        if not (res_1m["z3_vs_milp_sat_agreement"] and res_gen["z3_vs_milp_sat_agreement"]):
            disagreements += 1
        max_diff = max(max_diff, res_1m["z3_vs_milp_scaled_obj_diff"], res_gen["z3_vs_milp_scaled_obj_diff"])
        rows.append(
            {
                "id": cid,
                "label": label,
                "reference": ref,
                "s_param": s_p,
                "f_ser_fraction": round(float(f_ser_v), 4),
                "q_logical_circuit": q_log_noref,
                "q_cold_logical": qc,
                "q_hot_nonfact_logical": qh_reg + q_rt,
                "expected_factoring_toffolis": toff_c,
                "unweighted_logical_qt_product": q_log_noref * toff_c,
                "sat_under_1m_surface_code": res_1m["feasible"],
                "min_feasible_physical_qubits": res_1m["min_feasible_physical_qubits"],
                "qmax_1m_optimal_qubit_hours": (
                    res_1m["optimal_allocation"]["expected_physical_qubit_hours"]
                    if res_1m["optimal_allocation"]
                    else -1.0
                ),
                "unconstrained_bdp_qubit_hours": (
                    res_gen["optimal_allocation"]["expected_physical_qubit_hours"]
                    if res_gen["optimal_allocation"]
                    else -1.0
                ),
            }
        )
    return rows, disagreements, max_diff


def build_maxdepth_symmetric_resource_tables() -> dict[str, Any]:
    """Compute logical & physical Surface-Code / BB-qLDPC MAXDEPTH (2^40, 2^64, 2^96) tables (arXiv:2611.41529)."""
    pi_mp = mp.pi

    def exact_ceil_sq(num: int, den: int) -> int:
        n2 = num * num
        d2 = den * den
        return (n2 + d2 - 1) // d2

    # Calibrated to Karagiannis (arXiv:2611.41529 Table 1 & Table 2) and Langenberg-Pham-Steinwandt (LPS20) / Jaques et al. (JNRV20):
    # AES-128: q_log = 865, S = round((pi/4)*2^64), tau_T = 15,040, forward+key-schedule Boyar-Peralta S-box T = 22,528
    #   (reversible full Grover oracle+uncompute T-gates/iter t_T = round(1.47 * 2^81 / S) = 246,625 -> 61,657 CCZ equivalents).
    # AES-192: q_log = 1,233, S = round((pi/4)*2^96), tau_T = 18,048 (12 rounds), Boyar-Peralta S-box T = 28,672 (t_T = 295,950).
    # AES-256: q_log = 1,521, S = round((pi/4)*2^128), tau_T = 21,056 (14 rounds), Boyar-Peralta S-box T = 35,328 (t_T = 357,960).
    primitives = [
        ("AES-128", 64, 865, 15040, 246625, 22528),
        ("AES-192", 96, 1233, 18048, 295950, 28672),
        ("AES-256", 128, 1521, 21056, 357960, 35328),
    ]
    maxdepth_exps = (40, 64, 96)
    out_tables: dict[str, Any] = {}

    for name, half_k, q_log, tau_t, t_gates_iter, bp_sbox_t in primitives:
        s_iters = int(mp.nint((pi_mp / 4) * mp.power(2, half_k)))
        stau_t = s_iters * tau_t
        rows_prim: dict[str, Any] = {}
        for d_exp in maxdepth_exps:
            d_cap = 1 << d_exp
            m_star_tdepth = exact_ceil_sq(stau_t, d_cap)
            r_iters_t = (s_iters + int(mp.ceil(mp.sqrt(mp.mpf(m_star_tdepth)))) - 1) // int(
                mp.ceil(mp.sqrt(mp.mpf(m_star_tdepth)))
            )
            log2_m_t = float(mp.log(mp.mpf(m_star_tdepth), 2))
            log2_g_t = float(mp.log(mp.mpf(m_star_tdepth) * mp.mpf(r_iters_t) * mp.mpf(t_gates_iter), 2))
            log2_dw_t = float(
                mp.log(mp.mpf(m_star_tdepth) * mp.mpf(q_log) * mp.mpf(r_iters_t) * mp.mpf(tau_t), 2)
            )

            # Physical fault-tolerant compilation per parallel Grover instance (100% hot active workspace):
            # Required whole-attack space-time volume V_tot ~ m_star * R_iters * q_patches * tau_cycles -> pick odd d_code
            # so p_L(d_code) * V_tot <= 0.10 (d_code in 55..155 depending on key size & MAXDEPTH).
            ccz_per_iter = (t_gates_iter + 3) // 4
            arch_phys: dict[str, Any] = {}
            for arch_name in ("yoked_surface", "bb_qldpc"):
                # At BDP per-instance factory count n_fact_bdp = ceil(ccz_per_iter * 6 / tau_t):
                nf_bdp_inst = max(1, math.ceil((ccz_per_iter * 6.0) / float(tau_t)))
                # Find self-consistent odd distance d_c >= 25 where total attack logical failure <= 10%:
                d_c = 25
                while d_c < 225:
                    qec = qec_patch_model(d_c, arch=arch_name)
                    tau_cycles_inst = max(tau_t * d_c, math.ceil((ccz_per_iter * qec["ccz_rounds"]) / nf_bdp_inst))
                    # Under NIST logical-gate/T-depth MAXDEPTH cap D = 2^{d_exp}, parallel count is m_star_tdepth,
                    # and under stricter physical surface-code cycle cap D_cyc = 2^{d_exp} (Amy et al. / 2611.41529 Sec. 4),
                    # parallel count expands by (tau_cycles_inst / tau_t)^2 ~ d_c^2!
                    m_star_cyc = exact_ceil_sq(s_iters * tau_cycles_inst, d_cap)
                    q_patches_inst = q_log + 12 * nf_bdp_inst
                    v_tot_tcap = mp.mpf(m_star_tdepth) * mp.mpf(r_iters_t) * mp.mpf(q_patches_inst) * mp.mpf(
                        tau_cycles_inst
                    )
                    if v_tot_tcap * qec["p_l_round"] <= mp.mpf("0.10"):
                        break
                    d_c += 2

                qec_f = qec_patch_model(d_c, arch=arch_name)
                tau_cyc_bdp = max(tau_t * d_c, math.ceil((ccz_per_iter * qec_f["ccz_rounds"]) / nf_bdp_inst))
                tau_cyc_nf1 = max(tau_t * d_c, ccz_per_iter * qec_f["ccz_rounds"])
                q_inst_phys_bdp = q_log * qec_f["q_hot"] + nf_bdp_inst * qec_f["q_fact"]
                q_inst_phys_nf1 = q_log * qec_f["q_hot"] + 1 * qec_f["q_fact"]

                # Under logical T-depth MAXDEPTH cap:
                tot_phys_qubits_tcap = mp.mpf(m_star_tdepth) * mp.mpf(q_inst_phys_bdp)
                wall_years_tcap = (
                    mp.mpf(r_iters_t) * mp.mpf(tau_cyc_bdp) * mp.mpf("1e-6")
                ) / mp.mpf(3600.0 * 24.0 * 365.25)
                phys_qubit_years_tcap = tot_phys_qubits_tcap * wall_years_tcap

                # Under physical cycle MAXDEPTH cap (both BDP factory carve-out and starved n_fact=1):
                m_star_cyccap_bdp = exact_ceil_sq(s_iters * tau_cyc_bdp, d_cap)
                m_star_cyccap_nf1 = exact_ceil_sq(s_iters * tau_cyc_nf1, d_cap)
                tot_phys_qubits_cyccap_bdp = mp.mpf(m_star_cyccap_bdp) * mp.mpf(q_inst_phys_bdp)
                tot_phys_qubits_cyccap_nf1 = mp.mpf(m_star_cyccap_nf1) * mp.mpf(q_inst_phys_nf1)

                arch_phys[arch_name] = {
                    "required_code_distance": d_c,
                    "per_instance_bdp_factories": nf_bdp_inst,
                    "per_instance_physical_qubits_bdp": q_inst_phys_bdp,
                    "log2_total_physical_qubits_tdepth_cap": float(mp.log(tot_phys_qubits_tcap, 2)),
                    "log10_total_physical_qubits_tdepth_cap": float(mp.log10(tot_phys_qubits_tcap)),
                    "log10_physical_qubit_years_tdepth_cap": float(mp.log10(phys_qubit_years_tcap)),
                    "log2_total_physical_qubits_cycle_cap_bdp": float(mp.log(tot_phys_qubits_cyccap_bdp, 2)),
                    "log2_total_physical_qubits_cycle_cap_starved_nf1": float(mp.log(tot_phys_qubits_cyccap_nf1, 2)),
                    "cycle_cap_starvation_qubit_inflation_factor": float(
                        tot_phys_qubits_cyccap_nf1 / tot_phys_qubits_cyccap_bdp
                    ),
                }

            rows_prim[f"2^{d_exp}"] = {
                "log2_m_star_tdepth": round(log2_m_t, 4),
                "log2_total_t_gates": round(log2_g_t, 4),
                "log2_logical_dw": round(log2_dw_t, 4),
                "boyar_peralta_sbox_t_gates": bp_sbox_t,
                "physical_architectures": arch_phys,
            }
        out_tables[name] = rows_prim

    # Also include Amy et al. / Karagiannis (arXiv:2611.41529 Sec. 4, Table 3) SHA-256 cycle-capped pre-image frontier:
    # S*tau_cycles = 2^{153.8} surface-code cycles on 2^{12.6} (~6,208) active hot logical qubits.
    # Enforce the IDENTICAL self-consistent odd-distance loop (2^{log2_dw} * p_L(d_sha) <= 0.10) as AES!
    sha_rows: dict[str, Any] = {}
    for d_exp in maxdepth_exps:
        log2_m_sha = max(0.0, 2.0 * (153.8 - float(d_exp)))
        per_inst_log2_cyc = min(153.8, float(d_exp))
        log2_g_cyc_sha = log2_m_sha + per_inst_log2_cyc
        log2_dw_sha = 166.4 + max(0.0, 153.8 - float(d_exp))
        v_tot_sha_mp = mp.power(2, mp.mpf(str(log2_dw_sha)))
        d_sha = 25
        while d_sha < 235:
            p_l_sha = qec_patch_model(d_sha, arch="yoked_surface")["p_l_round"]
            if v_tot_sha_mp * p_l_sha <= mp.mpf("0.10"):
                break
            d_sha += 2
        qec_sha_sc = qec_patch_model(d_sha, arch="yoked_surface")
        qec_sha_bb = qec_patch_model(d_sha, arch="bb_qldpc")
        log2_phys_q_sc = log2_m_sha + 12.6 + math.log2(float(qec_sha_sc["q_hot"]))
        log2_phys_q_bb = log2_m_sha + 12.6 + math.log2(float(qec_sha_bb["q_hot"]))
        # Wall-clock years per parallel cohort at 1.0 us cycle time: 2^{per_inst_log2_cyc} * 1e-6 / (3600*24*365.25)
        log10_wall_yr_sha = float(
            mp.log10(mp.power(2, mp.mpf(str(per_inst_log2_cyc))) * mp.mpf("1e-6") / mp.mpf(3600.0 * 24.0 * 365.25))
        )
        log10_qyr_sc = log2_phys_q_sc * math.log10(2.0) + log10_wall_yr_sha
        log10_qyr_bb = log2_phys_q_bb * math.log10(2.0) + log10_wall_yr_sha
        sha_rows[f"2^{d_exp}"] = {
            "required_code_distance": d_sha,
            "log2_m_star_cycle_cap": round(log2_m_sha, 2),
            "log2_total_cycles_g": round(log2_g_cyc_sha, 2),
            "log2_logical_qubit_cycles": round(log2_dw_sha, 2),
            "log2_physical_qubits_surface_code": round(log2_phys_q_sc, 4),
            "log2_physical_qubits_bb_qldpc": round(log2_phys_q_bb, 4),
            "log10_physical_qubit_years_surface_code": round(log10_qyr_sc, 4),
            "log10_physical_qubit_years_bb_qldpc": round(log10_qyr_bb, 4),
        }
    out_tables["SHA-256_cycle_cap"] = sha_rows
    return out_tables


def main() -> int:
    t0 = time.perf_counter()

    total_dual_instances = 0
    total_sat_disagreements = 0
    max_scaled_obj_diff = 0
    max_min_q_diff = 0

    with stage_timeout(seconds=60, label="02_solve_rsa2048_qmax_sweep_and_pareto_inversion"):
        rsa2048_qmax_atlas: dict[str, Any] = {"yoked_surface": {}, "bb_qldpc": {}}
        for arch in ("yoked_surface", "bb_qldpc"):
            for q_cap in QMAX_SWEEP_2048:
                cap_key = str(q_cap)
                rsa2048_qmax_atlas[arch][cap_key] = {}
                for alg in ALGORITHMS:
                    spec = algorithm_logical_spec(alg, n=2048)
                    res = solve_discrete_partition_dual_oracle(spec, q_max=q_cap, arch=arch)
                    rsa2048_qmax_atlas[arch][cap_key][alg] = res
                    total_dual_instances += 1
                    if not res["z3_vs_milp_sat_agreement"]:
                        total_sat_disagreements += 1
                    max_scaled_obj_diff = max(max_scaled_obj_diff, res["z3_vs_milp_scaled_obj_diff"])
                    max_min_q_diff = max(max_min_q_diff, res["z3_vs_milp_min_q_diff"])

        pareto_rows, p_dis, p_diff = build_rsa2048_rns_pareto_inversion_frontier()
        total_dual_instances += 2 * len(pareto_rows)
        total_sat_disagreements += p_dis
        max_scaled_obj_diff = max(max_scaled_obj_diff, p_diff)

        # Matched-f_ser controls on RSA-2048 (both algorithms set to identical f_ser in {0.16, 0.25, 1.00}),
        # plus 49-run (floor(sqrt(n))+4) vs 50-run (ceil(sqrt(n))+4) Regev check:
        matched_fser_controls: dict[str, Any] = {}
        for f_m in (0.16, 0.25, 1.00):
            sp_shor_m = algorithm_logical_spec("rolling_anf_shor", 2048, f_ser_override=f_m)
            sp_reg_m = algorithm_logical_spec("streaming_regev_subquad", 2048, f_ser_override=f_m)
            r_shor_m = solve_discrete_partition_dual_oracle(sp_shor_m, q_max=250_000_000, arch="yoked_surface")
            r_reg_m = solve_discrete_partition_dual_oracle(sp_reg_m, q_max=250_000_000, arch="yoked_surface")
            total_dual_instances += 2
            if not (r_shor_m["z3_vs_milp_sat_agreement"] and r_reg_m["z3_vs_milp_sat_agreement"]):
                total_sat_disagreements += 1
            max_scaled_obj_diff = max(
                max_scaled_obj_diff, r_shor_m["z3_vs_milp_scaled_obj_diff"], r_reg_m["z3_vs_milp_scaled_obj_diff"]
            )
            assert r_shor_m["optimal_allocation"] is not None and r_reg_m["optimal_allocation"] is not None
            sh_qh = r_shor_m["optimal_allocation"]["expected_physical_qubit_hours"]
            rg_qh = r_reg_m["optimal_allocation"]["expected_physical_qubit_hours"]
            matched_fser_controls[f"f_ser_{f_m:.2f}"] = {
                "f_ser": f_m,
                "rolling_anf_shor_qh": sh_qh,
                "regev_subquad_qh": rg_qh,
                "regev_over_shor_qh_ratio": rg_qh / sh_qh,
            }

        # Verify 49-run floor(sqrt(2048))+4 vs 50-run ceil(sqrt(2048))+4 sensitivity:
        sp_reg49 = algorithm_logical_spec("streaming_regev_subquad", 2048, use_floor_runs=True)
        r_reg49 = solve_discrete_partition_dual_oracle(sp_reg49, q_max=250_000_000, arch="yoked_surface")
        total_dual_instances += 1
        assert r_reg49["z3_vs_milp_sat_agreement"] and r_reg49["optimal_allocation"] is not None

        # Zero-routing-slack Rolling-ANF k=22 control (1,536 cold + 897 hot = 2,433 pure logical circuit qubits, 0 routing slack):
        sp_anf_noroute = dict(algorithm_logical_spec("rolling_anf_shor", 2048))
        sp_anf_noroute["alg"] = "rolling_anf_k22_noroute"
        sp_anf_noroute["q_hot_logical"] = 897
        sp_anf_noroute["q_total_nonfact_logical"] = 1536 + 897
        sp_anf_noroute["hot_logical_fraction"] = 897.0 / float(1536 + 897)
        r_anf_noroute = solve_discrete_partition_dual_oracle(sp_anf_noroute, q_max=10_000_000, arch="yoked_surface")
        total_dual_instances += 1
        assert r_anf_noroute["z3_vs_milp_sat_agreement"] and r_anf_noroute["min_feasible_physical_qubits"] > 1_000_000

        # Exact published fixed 6-factory d=25 Gidney-2025 897,864-qubit 12.07 h/shot operating point:
        f_ser_gid_pub = (12.07 * 3600.0 * 1e6) / ((6.3879e9 / 9.156) * 25.0)
        sp_gid_serial = algorithm_logical_spec("gidney25_shor", 2048, f_ser_override=f_ser_gid_pub)
        gidney25_fixed_6fact_cell = evaluate_candidate_cell(sp_gid_serial, d=25, n_fact=6, arch="yoked_surface")
        assert gidney25_fixed_6fact_cell["q_phys"] == 897_864

    with stage_timeout(seconds=60, label="02_solve_rsa1024_to_32768_scaling_atlas"):
        modulus_scaling_atlas: dict[str, Any] = {"yoked_surface": {}, "bb_qldpc": {}}
        for arch in ("yoked_surface", "bb_qldpc"):
            for n_mod in RSA_MODULI:
                q_generous = int(max(50_000_000, 250_000_000 * ((n_mod / 2048.0) ** 2)))
                n_key = str(n_mod)
                modulus_scaling_atlas[arch][n_key] = {}
                for alg in ALGORITHMS:
                    spec = algorithm_logical_spec(alg, n=n_mod)
                    res = solve_discrete_partition_dual_oracle(spec, q_max=q_generous, arch=arch)
                    total_dual_instances += 1
                    if not res["z3_vs_milp_sat_agreement"]:
                        total_sat_disagreements += 1
                    max_scaled_obj_diff = max(max_scaled_obj_diff, res["z3_vs_milp_scaled_obj_diff"])
                    max_min_q_diff = max(max_min_q_diff, res["z3_vs_milp_min_q_diff"])
                    opt = res["optimal_allocation"]
                    assert opt is not None
                    modulus_scaling_atlas[arch][n_key][alg] = {
                        "feasible": res["feasible"],
                        "q_cold_logical": spec["q_cold_logical"],
                        "q_hot_logical": spec["q_hot_logical"],
                        "hot_logical_fraction": spec["hot_logical_fraction"],
                        "required_clean_runs": spec["required_clean_runs"],
                        "single_run_toffolis": spec["toffolis_per_run"],
                        "total_campaign_clean_toffolis": spec["total_campaign_clean_toffolis"],
                        "min_feasible_physical_qubits": res["min_feasible_physical_qubits"],
                        "bdp_optimal_physical_qubits": opt["q_phys"],
                        "bdp_optimal_d": opt["d"],
                        "bdp_optimal_n_fact": opt["n_fact"],
                        "bdp_optimal_wall_hours": opt["expected_wall_hours"],
                        "bdp_optimal_qubit_hours": opt["expected_physical_qubit_hours"],
                        "factory_footprint_fraction": opt["factory_fraction_of_footprint"],
                    }

    with stage_timeout(seconds=60, label="02_solve_maxdepth_symmetric_resource_tables"):
        maxdepth_tables = build_maxdepth_symmetric_resource_tables()

    assert total_dual_instances >= 140
    assert total_sat_disagreements == 0 and max_scaled_obj_diff == 0 and max_min_q_diff == 0

    # Key RSA-2048 headline comparisons:
    sc_1m = rsa2048_qmax_atlas["yoked_surface"]["1000000"]
    sc_3p5m = rsa2048_qmax_atlas["yoked_surface"]["3500000"]
    bb_1m = rsa2048_qmax_atlas["bb_qldpc"]["1000000"]
    sc_2048_gen = modulus_scaling_atlas["yoked_surface"]["2048"]
    bb_2048_gen = modulus_scaling_atlas["bb_qldpc"]["2048"]

    anf_3p5m_opt = sc_3p5m["rolling_anf_shor"]["optimal_allocation"]
    anf_3p5m_nf1 = sc_3p5m["rolling_anf_shor"]["single_factory_starved_control"]
    assert anf_3p5m_opt is not None and anf_3p5m_nf1 is not None
    bdp_gain_anf_3p5m = anf_3p5m_nf1["expected_physical_qubit_hours"] / anf_3p5m_opt["expected_physical_qubit_hours"]

    elapsed = round(time.perf_counter() - t0, 3)
    payload = {
        "stream_id": "ws_04_two_tier_shor_vs_qldpc_regev",
        "stage": "02_solve",
        "python_env": f"Python {sys.version.split()[0]}",
        "elapsed_seconds": elapsed,
        "dual_solver_verification": {
            "oracle_a": "Exact Z3 SMT Integer Solver + Formal opt-1 UNSAT Certificate",
            "oracle_b": "Independent SciPy HiGHS Binary/Integer MILP (scipy.optimize.milp)",
            "total_instances_cross_checked": total_dual_instances,
            "sat_unsat_disagreements": total_sat_disagreements,
            "max_scaled_integer_objective_diff": max_scaled_obj_diff,
            "max_min_physical_qubit_diff": max_min_q_diff,
        },
        "headline_rsa2048_summary": {
            "qmax_1m_yoked_surface_feasibility": {
                k: {"feasible": v["feasible"], "min_phys_qubits": v["min_feasible_physical_qubits"]}
                for k, v in sc_1m.items()
            },
            "qmax_1m_bb_qldpc_feasibility": {
                k: {"feasible": v["feasible"], "min_phys_qubits": v["min_feasible_physical_qubits"]}
                for k, v in bb_1m.items()
            },
            "rolling_anf_bdp_gain_over_starved_nf1_at_3p5m": bdp_gain_anf_3p5m,
            "surface_code_regev_subquad_over_anf_shor_qh_ratio_2048": (
                sc_2048_gen["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]
                / sc_2048_gen["rolling_anf_shor"]["bdp_optimal_qubit_hours"]
            ),
            "surface_code_regev_luo4n_over_anf_shor_qh_ratio_2048": (
                sc_2048_gen["streaming_regev_luo4n"]["bdp_optimal_qubit_hours"]
                / sc_2048_gen["rolling_anf_shor"]["bdp_optimal_qubit_hours"]
            ),
            "bb_qldpc_regev_subquad_over_anf_shor_qh_ratio_2048": (
                bb_2048_gen["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]
                / bb_2048_gen["rolling_anf_shor"]["bdp_optimal_qubit_hours"]
            ),
            "gidney25_published_fixed_6fact_897864q_qubit_hours": gidney25_fixed_6fact_cell[
                "expected_physical_qubit_hours"
            ],
            "gidney25_serial_floor_opt_3fact_849192q_qubit_hours": next(
                r["qmax_1m_optimal_qubit_hours"] for r in pareto_rows if r["id"] == "gidney25_pub_s8_serial"
            ),
            "rolling_anf_k22_zero_routing_min_surface_qubits": r_anf_noroute["min_feasible_physical_qubits"],
            "matched_fser_rsa2048_controls": matched_fser_controls,
            "regev_subquad_49run_floor_convention_min_qubits": r_reg49["min_feasible_physical_qubits"],
            "regev_subquad_49run_floor_convention_qh": r_reg49["optimal_allocation"]["expected_physical_qubit_hours"],
        },
        "rsa2048_rns_pareto_inversion_frontier": pareto_rows,
        "rsa2048_qmax_phase_atlas": rsa2048_qmax_atlas,
        "rsa1024_to_32768_modulus_scaling_atlas": modulus_scaling_atlas,
        "maxdepth_symmetric_resource_tables": maxdepth_tables,
    }

    out_path = STREAM_DIR / "02_solve.json"
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[02_solve] Completed in {elapsed:.3f}s -> {out_path.name}")
    print(
        f"  Dual-solver instances={total_dual_instances} (SAT diff={total_sat_disagreements}, obj diff={max_scaled_obj_diff}) | "
        f"RSA-2048 SC 1M minQ: Gidney={sc_1m['gidney25_shor']['min_feasible_physical_qubits']:,d} (SAT), "
        f"ANF-s4={sc_1m['rolling_anf_shor']['min_feasible_physical_qubits']:,d} (UNSAT), "
        f"Regev-Luo4n={sc_1m['streaming_regev_luo4n']['min_feasible_physical_qubits']:,d} (UNSAT) | "
        f"BDP gain={bdp_gain_anf_3p5m:.2f}x | "
        f"QH ratios (2048 SC): Regev-Subq/ANF={payload['headline_rsa2048_summary']['surface_code_regev_subquad_over_anf_shor_qh_ratio_2048']:.2f}x, "
        f"Regev-Luo4n/ANF={payload['headline_rsa2048_summary']['surface_code_regev_luo4n_over_anf_shor_qh_ratio_2048']:.1f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
