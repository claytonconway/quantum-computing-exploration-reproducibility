#!/usr/bin/env python3
"""Stage 4 publication figures for two-tier physical footprint partitioning and Shor vs. Regev.

Generates strictly four 300-DPI multi-panel publication figures from the verified JSON
artifacts (01_derive.json, 02_solve.json, 03_kill_tests.json) with zero internal lab tokens
and zero hardcoded host paths.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STREAM_DIR = Path(__file__).resolve().parent
FIG_DIR = STREAM_DIR / "figures"

# Colorblind-safe high-contrast publication palette
COL_NAVY = "#1B365D"
COL_TEAL = "#0072B2"
COL_GREEN = "#009E73"
COL_AMBER = "#E69F00"
COL_CRIMSON = "#C0392B"
COL_SLATE = "#5D6D7E"
COL_PURPLE = "#6C3483"

FORBIDDEN_TOKEN_RE = re.compile(
    r"\b(WS-0[1-6]|KT[1-4]|KT-[0-9A-Z]+|Scout|Track\s*[0-9IVX]+|SPK-[0-9A-Z-]+|CLM-[0-9A-Z-]+|MC[1-4])\b",
    re.IGNORECASE,
)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def assert_zero_lab_tokens(fig: plt.Figure, fig_name: str) -> None:
    """Inspect every text artist in the figure to guarantee zero internal lab tokens."""
    for txt_obj in fig.findobj(matplotlib.text.Text):
        s = txt_obj.get_text()
        if s and FORBIDDEN_TOKEN_RE.search(s):
            raise AssertionError(f"Forbidden internal token in {fig_name}: {s!r}")


def make_fig1(j2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    # Panel (a): RSA-2048 Two-Tier Physical Footprint Inversion on RNS Frontier
    pareto = [
        r
        for r in j2["rsa2048_rns_pareto_inversion_frontier"]
        if r["id"] not in ("li26_rolling_k22_fixed1280", "gidney25_pub_s8_serial")
    ]
    fixed1280 = next(r for r in j2["rsa2048_rns_pareto_inversion_frontier"] if r["id"] == "li26_rolling_k22_fixed1280")

    sat_pts = [r for r in pareto if r["sat_under_1m_surface_code"]]
    unsat_pts = [r for r in pareto if not r["sat_under_1m_surface_code"]]

    ax1.axhspan(0.0, 1.0, color="#E8F8F5", alpha=0.55, zorder=0, label=r"Feasible region ($Q_{\mathrm{phys}} \leq 10^6$)")
    ax1.axhline(1.0, color=COL_CRIMSON, linestyle="--", linewidth=1.8, zorder=2, label=r"Hardware ceiling $Q_{\max} = 10^6$ qubits")

    ax1.scatter(
        [r["unweighted_logical_qt_product"] / 1e12 for r in sat_pts],
        [r["min_feasible_physical_qubits"] / 1e6 for r in sat_pts],
        color=COL_GREEN,
        edgecolor="black",
        linewidths=0.8,
        marker="o",
        s=72,
        zorder=4,
        label="Cold-dominant RNS Shor (Feasible)",
    )
    ax1.scatter(
        [r["unweighted_logical_qt_product"] / 1e12 for r in unsat_pts],
        [r["min_feasible_physical_qubits"] / 1e6 for r in unsat_pts],
        color=COL_CRIMSON,
        edgecolor="black",
        linewidths=0.8,
        marker="^",
        s=78,
        zorder=4,
        label="Hot-heavy batched RNS Shor (Infeasible)",
    )
    ax1.scatter(
        [fixed1280["unweighted_logical_qt_product"] / 1e12],
        [fixed1280["min_feasible_physical_qubits"] / 1e6],
        color=COL_PURPLE,
        edgecolor="black",
        linewidths=0.8,
        marker="D",
        s=66,
        zorder=4,
        label="Rolling-ANF $k=22$ (1,280-cold bank cap)",
    )

    # Callout annotations with dynamic JSON values and carefully separated coordinates
    p_map = {r["id"]: r for r in j2["rsa2048_rns_pareto_inversion_frontier"]}
    annotations = [
        (
            "gidney25_pub_s8",
            f"Gidney (2025)\n$s=8$ (1,411 log., {p_map['gidney25_pub_s8']['min_feasible_physical_qubits']/1e6:.2f}M)",
            (0.55, -0.24),
            COL_NAVY,
        ),
        (
            "li26_zerotail_k4_s8",
            f"Zero-Tail $k=4$ ($s=8$)\n1,548 log. $\\rightarrow$ {p_map['li26_zerotail_k4_s8']['min_feasible_physical_qubits']/1e6:.2f}M (SAT)",
            (-0.05, 0.16),
            COL_GREEN,
        ),
        (
            "gidney25_minqt_s4",
            f"Gidney min-$QT$ ($s=4$)\n1,691 log. $\\rightarrow$ {p_map['gidney25_minqt_s4']['min_feasible_physical_qubits']/1e6:.2f}M (SAT)",
            (1.45, 0.14),
            COL_GREEN,
        ),
        (
            "li26_rolling_k13_s4",
            f"Rolling-ANF $k=13$ ($s=4$)\n2,199 log. $\\rightarrow$ {p_map['li26_rolling_k13_s4']['min_feasible_physical_qubits']/1e6:.2f}M (rank flip)",
            (1.40, -0.22),
            COL_CRIMSON,
        ),
        (
            "sharma26_mid_s8",
            f"Shared-Lookup wide ($s=8$)\n2,050 log. $\\rightarrow$ {p_map['sharma26_mid_s8']['min_feasible_physical_qubits']/1e6:.2f}M (UNSAT)",
            (1.60, 0.03),
            COL_CRIMSON,
        ),
        (
            "li26_rolling_k22_s4",
            f"Rolling-ANF $k=22$ ($s=4$)\n2,433 log. $\\rightarrow$ {p_map['li26_rolling_k22_s4']['min_feasible_physical_qubits']/1e6:.2f}M (UNSAT)",
            (1.45, 0.06),
            COL_CRIMSON,
        ),
        (
            "sharma26_wide_s3",
            f"Shared-Lookup ($s=3$)\n2,998 log. $\\rightarrow$ {p_map['sharma26_wide_s3']['min_feasible_physical_qubits']/1e6:.2f}M (UNSAT)",
            (1.65, 0.02),
            COL_CRIMSON,
        ),
    ]
    for cid, txt, (dx, dy), col in annotations:
        pt = p_map[cid]
        xv = pt["unweighted_logical_qt_product"] / 1e12
        yv = pt["min_feasible_physical_qubits"] / 1e6
        ax1.annotate(
            txt,
            xy=(xv, yv),
            xytext=(xv + dx, yv + dy),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.95},
            fontsize=7.8,
            color=col,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )

    ax1.set_xlabel(r"Unweighted Logical Space-Time $Q_{\mathrm{log}} T_f$ ($10^{12}$ qubit-Toffolis)")
    ax1.set_ylabel(r"Minimum Surface-Code Footprint $Q_{\mathrm{phys,min}}$ ($10^6$ qubits)")
    ax1.set_xlim(1.6, 15.3)
    ax1.set_ylim(0.50, 2.48)
    ax1.set_title("(a) RSA-2048 Two-Tier Physical Footprint Inversion")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.9)

    # Panel (b): Q_max capacity-constrained Pareto curves & BDP factory carve-out (RSA-2048)
    q_caps = sorted(int(k) for k in j2["rsa2048_qmax_phase_atlas"]["yoked_surface"].keys())
    series_cfg = [
        ("yoked_surface", "gidney25_shor", "Gidney-2025 RNS Shor (Yoked SC)", COL_NAVY, "o", "-"),
        ("yoked_surface", "rolling_anf_shor", "Rolling-ANF RNS Shor (Yoked SC, BDP)", COL_GREEN, "s", "-"),
        ("yoked_surface", "streaming_regev_subquad", "Subquadratic Streaming Regev (Yoked SC)", COL_AMBER, "^", "-"),
        ("yoked_surface", "streaming_regev_luo4n", "Luo-$4n$ Streaming Regev (Yoked SC)", COL_CRIMSON, "v", "-"),
        ("bb_qldpc", "rolling_anf_shor", "Rolling-ANF RNS Shor (BB-qLDPC, BDP)", COL_TEAL, "D", "--"),
        ("bb_qldpc", "streaming_regev_subquad", "Subquadratic Streaming Regev (BB-qLDPC)", COL_PURPLE, "P", "--"),
    ]
    for arch_k, alg_k, lbl, col, mk, ls in series_cfg:
        xs, ys = [], []
        for qc in q_caps:
            entry = j2["rsa2048_qmax_phase_atlas"][arch_k][str(qc)][alg_k]
            if entry["feasible"] and entry["optimal_allocation"] is not None:
                xs.append(qc)
                ys.append(entry["optimal_allocation"]["expected_physical_qubit_hours"])
        ax2.plot(xs, ys, color=col, marker=mk, linestyle=ls, linewidth=1.9, markersize=5.6, label=lbl)

    # Overlay N_fact = 1 factory-starved Rolling-ANF Shor point at Q_max = 3.5e6 to show 38.6x BDP gain
    anf_35 = j2["rsa2048_qmax_phase_atlas"]["yoked_surface"]["3500000"]["rolling_anf_shor"]
    qh_opt = anf_35["optimal_allocation"]["expected_physical_qubit_hours"]
    opt_nf = anf_35["optimal_allocation"]["n_fact"]
    qh_nf1 = anf_35["single_factory_starved_control"]["expected_physical_qubit_hours"]
    ax2.scatter([3_500_000], [qh_nf1], color=COL_CRIMSON, marker="X", s=85, zorder=6)
    ax2.annotate(
        "",
        xy=(3_500_000, qh_opt * 1.12),
        xytext=(3_500_000, qh_nf1 * 0.88),
        arrowprops={"arrowstyle": "<->", "color": COL_GREEN, "lw": 1.5},
    )
    ax2.annotate(
        f"BDP Factory\nCarve-Out\n{qh_nf1/qh_opt:.1f}x Speedup\n($N_{{\\mathrm{{fact}}}}=1\\rightarrow {opt_nf}$)",
        xy=(3_500_000, np.sqrt(qh_opt * qh_nf1)),
        xytext=(4_500_000, 1.15e8),
        arrowprops={"arrowstyle": "->", "color": COL_GREEN, "lw": 1.15},
        fontsize=7.9,
        color=COL_GREEN,
        fontweight="bold",
        va="center",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": COL_GREEN, "alpha": 0.92},
        zorder=6,
    )
    ax2.axvline(1_000_000, color=COL_SLATE, linestyle=":", linewidth=1.3)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Hardware Physical Qubit Ceiling $Q_{\max}$")
    ax2.set_ylabel("Optimal Expected Physical Qubit-Hours")
    ax2.set_xlim(1.5e5, 1.4e9)
    ax2.set_ylim(1.2e5, 8.0e11)
    ax2.set_title("(b) RSA-2048 Capacity Phase Curves & Factory Carve-Out")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    assert_zero_lab_tokens(fig, "fig1")
    out = FIG_DIR / "fig1_two_tier_pareto_and_bdp_carveout.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig2(j2: dict, j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    # Panel (a): RSA-1024..32768 Physical Qubit-Hour Scaling (Surface Code & BB-qLDPC)
    moduli = [1024, 2048, 3072, 4096, 8192, 16384, 32768]
    sc_m = j2["rsa1024_to_32768_modulus_scaling_atlas"]["yoked_surface"]
    bb_m = j2["rsa1024_to_32768_modulus_scaling_atlas"]["bb_qldpc"]

    curves_a = [
        (sc_m, "streaming_regev_luo4n", "Luo-$4n$ Streaming Regev (Yoked SC)", COL_CRIMSON, "v", "-"),
        (bb_m, "streaming_regev_luo4n", "Luo-$4n$ Streaming Regev (BB-qLDPC)", COL_CRIMSON, "v", "--"),
        (sc_m, "streaming_regev_subquad", "Unit-Karatsuba Regev (Yoked SC)", COL_AMBER, "^", "-"),
        (sc_m, "gidney25_shor", "Gidney-2025 Unbatched-RNS Shor (Yoked SC)", COL_NAVY, "o", "-"),
        (bb_m, "streaming_regev_subquad", "Unit-Karatsuba Regev (BB-qLDPC)", COL_PURPLE, "P", "--"),
        (sc_m, "rolling_anf_shor", "Rolling-ANF RNS Shor (Yoked SC)", COL_GREEN, "s", "-"),
        (bb_m, "rolling_anf_shor", "Rolling-ANF RNS Shor (BB-qLDPC)", COL_TEAL, "D", "--"),
    ]
    for atlas, alg_k, lbl, col, mk, ls in curves_a:
        ys = [atlas[str(m)][alg_k]["bdp_optimal_qubit_hours"] for m in moduli]
        ax1.plot(moduli, ys, color=col, marker=mk, linestyle=ls, linewidth=1.85, markersize=5.4, label=lbl)

    r2048 = (
        sc_m["2048"]["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]
        / sc_m["2048"]["rolling_anf_shor"]["bdp_optimal_qubit_hours"]
    )
    r32768 = (
        sc_m["32768"]["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]
        / sc_m["32768"]["rolling_anf_shor"]["bdp_optimal_qubit_hours"]
    )
    ax1.annotate(
        f"{r2048:.0f}x gap\n(RSA-2048)",
        xy=(2048, sc_m["2048"]["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]),
        xytext=(2550, 2.2e7),
        arrowprops={"arrowstyle": "->", "color": "#9A6700", "lw": 1.05},
        fontsize=7.9,
        color="#9A6700",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#9A6700", "alpha": 0.92},
        zorder=5,
    )
    ax1.annotate(
        f"{r32768:,.0f}x gap\n(RSA-32768)",
        xy=(32768, sc_m["32768"]["streaming_regev_subquad"]["bdp_optimal_qubit_hours"]),
        xytext=(11200, 1.4e11),
        arrowprops={"arrowstyle": "->", "color": "#9A6700", "lw": 1.05},
        fontsize=7.9,
        color="#9A6700",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#9A6700", "alpha": 0.92},
        zorder=5,
    )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1024, 2048, 4096, 8192, 16384, 32768])
    ax1.set_xticklabels(["1,024", "2,048", "4,096", "8,192", "16,384", "32,768"])
    ax1.set_xlabel("RSA Modulus Bit-Length $n$")
    ax1.set_ylabel("BDP-Optimal Expected Physical Qubit-Hours")
    ax1.set_ylim(2.0e4, 9.0e15)
    ax1.set_title("(a) RSA-1024..32768 Physical Space-Time Scaling")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.5)

    # Panel (b): Exact Asymptotic Crossover Locus n*(c_mult, p_phys) vs Practical Cryptographic Band
    kt3_tab = j3["KT3_asymptotic_crossover_locus"]["crossover_locus_by_cmult_and_pphys"]
    cmults = [r["c_mult"] for r in kt3_tab]

    n_toff_anf = [r["n_star_toffoli_vs_rolling_anf_fixedk22"] for r in kt3_tab]
    n_qh_gid_1e3 = [r["qubit_hour_crossovers_by_p_phys"]["0.001"]["n_star_qh_vs_gidney25_serial_rns"] for r in kt3_tab]
    n_qh_anf_1e4 = [r["qubit_hour_crossovers_by_p_phys"]["0.0001"]["n_star_qh_vs_rolling_anf_fixedk22"] for r in kt3_tab]
    n_qh_anf_1e3 = [r["qubit_hour_crossovers_by_p_phys"]["0.001"]["n_star_qh_vs_rolling_anf_fixedk22"] for r in kt3_tab]
    n_qh_anf_2e3 = [r["qubit_hour_crossovers_by_p_phys"]["0.002"]["n_star_qh_vs_rolling_anf_fixedk22"] for r in kt3_tab]

    ax2.axhspan(1024, 32768, color="#FADBD8", alpha=0.55, zorder=0, label="Practical RSA band ($1,024 \\leq n \\leq 32,768$)")
    ax2.plot(
        cmults,
        n_toff_anf,
        color=COL_TEAL,
        marker="o",
        linestyle="--",
        linewidth=1.9,
        label=r"Toffoli crossover $n^*_{\mathrm{Toff}}$ vs. Fixed-$k{=}22$ ANF",
    )
    ax2.plot(
        cmults,
        n_qh_gid_1e3,
        color=COL_NAVY,
        marker="s",
        linestyle="-.",
        linewidth=1.9,
        label=r"Qubit-hour $n^*_{\mathrm{QH}}$ vs. Unbatched RNS ($p_{\mathrm{phys}}=10^{-3}$)",
    )
    ax2.plot(
        cmults,
        n_qh_anf_1e4,
        color=COL_GREEN,
        marker="^",
        linestyle=":",
        linewidth=1.8,
        label=r"Qubit-hour $n^*_{\mathrm{QH}}$ vs. Fixed-$k{=}22$ ANF ($p_{\mathrm{phys}}=10^{-4}$)",
    )
    ax2.plot(
        cmults,
        n_qh_anf_1e3,
        color=COL_CRIMSON,
        marker="D",
        linestyle="-",
        linewidth=2.1,
        label=r"Qubit-hour $n^*_{\mathrm{QH}}$ vs. Fixed-$k{=}22$ ANF ($p_{\mathrm{phys}}=10^{-3}$)",
    )
    ax2.plot(
        cmults,
        n_qh_anf_2e3,
        color=COL_PURPLE,
        marker="v",
        linestyle="--",
        linewidth=1.8,
        label=r"Qubit-hour $n^*_{\mathrm{QH}}$ vs. Fixed-$k{=}22$ ANF ($p_{\mathrm{phys}}=2\times 10^{-3}$)",
    )

    ax2.text(
        0.97,
        0.24,
        "Against linearly-batched $k(n)\\propto n$ RNS Shor\n"
        "or matched Windowed Karatsuba Shor:\n"
        "$n^* = \\infty$ (Shor wins for all $n \\to \\infty$)",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.1,
        color=COL_NAVY,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F8F9F9", "edgecolor": COL_NAVY, "alpha": 0.94},
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Subquadratic Multiplier Prefactor $c_{\mathrm{mult}}$ ($c_{\mathrm{mult}}\,n^{\log_2 3}$ Toffolis/mult)")
    ax2.set_ylabel(r"Asymptotic Crossover Modulus Bit-Length $n^*$")
    ax2.set_ylim(700, 3.0e14)
    ax2.set_title("(b) Asymptotic Regev-vs.-Fixed-RNS-Shor Crossover Locus")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.4)

    assert_zero_lab_tokens(fig, "fig2")
    out = FIG_DIR / "fig2_rsa_modulus_scaling_and_crossover_phase_diagram.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig3(j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): Corrupted-shot distance-drop cliff & classical lattice dimension inflation (RSA-2048, p_phys = 1e-3, N_fact = 24)
    ladder = sorted(j3["KT2_rv24_corrupted_shot_cliff"]["p_phys_1e3_distance_ladder_nf24"], key=lambda r: r["d"])
    ds = [r["d"] for r in ladder]
    pfails = [100.0 * r["p_fail_per_run"] for r in ladder]

    ax1.axhline(30.0, color=COL_AMBER, linestyle="--", linewidth=1.7, label=r"Corrupted-shot ceiling $\eta_{\max} = 30\%$")
    ax1.axhline(45.0, color=COL_CRIMSON, linestyle=":", linewidth=1.6, label=r"Theoretical filtering limit $\eta_{\max} = 45\%$")
    ax1.plot(
        ds,
        pfails,
        color=COL_NAVY,
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        label=r"Per-run logical failure rate $p_{\mathrm{run}}(d)$ (%)",
    )

    label_offsets = {
        21: (-0.85, -6.5, "top"),
        23: (-0.88, -3.2, "top"),
        25: (-0.35, -3.2, "top"),
        27: (0.18, -3.2, "top"),
    }
    for r in ladder:
        dv = r["d"]
        pf = 100.0 * r["p_fail_per_run"]
        if dv in label_offsets:
            dx, dy, va_mode = label_offsets[dv]
            ax1.text(
                dv + dx,
                pf + dy,
                f"$d={dv}$: {pf:.1f}%" if dv >= 25 else f"$d={dv}$\n{pf:.1f}%",
                ha="center",
                va=va_mode,
                fontsize=7.6,
                color=COL_CRIMSON if pf > 30 else COL_NAVY,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.88},
                zorder=6,
            )

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    rec_rows = [r for r in ladder if r["rv24_eta30_recoverable"]]
    ax1_r.plot(
        [r["d"] for r in rec_rows],
        [r["rv24_expanded_dual_lattice_dim_d_plus_m"] for r in rec_rows],
        color=COL_GREEN,
        marker="s",
        linestyle="-.",
        linewidth=2.0,
        markersize=6.0,
        label=r"Expanded dual lattice dim. $D_{\mathrm{lat}} = R_{\mathrm{tot}} + 45$",
    )
    r25 = next(r for r in ladder if r["d"] == 25)
    r23 = next(r for r in ladder if r["d"] == 23)
    pct_qh_23 = 100.0 * (r23["qubit_hours_majority_lb_eta30"] / r25["qubit_hours_majority_lb_eta30"] - 1.0)
    ax1_r.annotate(
        f"1 net step ($d: 25 \\to 23$):\n"
        f"runs ${r25['majority_lb_eta30_inflated_runs']} \\to {r23['majority_lb_eta30_inflated_runs']}$, "
        f"dim. ${r25['rv24_expanded_dual_lattice_dim_d_plus_m']} \\to {r23['rv24_expanded_dual_lattice_dim_d_plus_m']}$\n"
        f"({r23['classical_lll_ops_inflation_factor']:.1f}x LLL vs. 95-dim base, +{pct_qh_23:.1f}% QH)",
        xy=(23, r23["rv24_expanded_dual_lattice_dim_d_plus_m"]),
        xytext=(24.4, 134),
        arrowprops={"arrowstyle": "->", "color": COL_GREEN, "lw": 1.1},
        fontsize=7.8,
        color=COL_GREEN,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": COL_GREEN, "alpha": 0.92},
    )
    ax1_r.set_ylabel(r"Expanded Dual Lattice Dimension $D_{\mathrm{lat}}$", color=COL_GREEN)
    ax1_r.tick_params(axis="y", labelcolor=COL_GREEN)
    ax1_r.set_ylim(78, 154)

    ax1.set_xticks(ds)
    ax1.set_xlabel(r"Surface-Code Odd Distance $d$ (50-Run RSA-2048 Regev, $N_{\mathrm{fact}}=24$)")
    ax1.set_ylabel("Per-Run Logical Failure Probability (%)")
    ax1.set_ylim(-11, 108)
    ax1.set_title(r"(a) Corrupted-Shot Exponential Cliff ($p_{\mathrm{phys}} = 10^{-3}$)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.93, fontsize=7.8)

    # Panel (b): 36-cell (p_phys, eta_max) heatmap of Regev/Shor qubit-hour deficit & profitable step drops
    cells36 = j3["KT2_rv24_corrupted_shot_cliff"]["grid_36_cells"]
    p_vals = sorted({c["p_phys"] for c in cells36})
    eta_vals = sorted({c["eta_max"] for c in cells36})
    ratio_mat = np.zeros((len(eta_vals), len(p_vals)), dtype=float)
    step_mat = np.zeros((len(eta_vals), len(p_vals)), dtype=int)
    lookup = {(round(c["eta_max"], 4), round(c["p_phys"], 7)): c for c in cells36}
    for i_e, ev in enumerate(eta_vals):
        for j_p, pv in enumerate(p_vals):
            c = lookup[(round(ev, 4), round(pv, 7))]
            ratio_mat[i_e, j_p] = c["rv24_regev_over_shor_qh_ratio"]
            step_mat[i_e, j_p] = c["profitable_net_odd_steps_below_d1run"]

    im = ax2.imshow(ratio_mat, origin="lower", aspect="auto", cmap="YlOrRd", vmin=130, vmax=195)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Best Corrupted-Shot Regev / Matched Shor Qubit-Hour Ratio")

    for i_e in range(len(eta_vals)):
        for j_p in range(len(p_vals)):
            rv = ratio_mat[i_e, j_p]
            sv = step_mat[i_e, j_p]
            tcol = "white" if rv > 176 else "black"
            ax2.text(
                j_p,
                i_e,
                f"{rv:.0f}x\n($\\Delta k={sv}$)",
                ha="center",
                va="center",
                fontsize=7.6,
                color=tcol,
                fontweight="bold",
            )

    ax2.set_xticks(np.arange(len(p_vals)))
    ax2.set_xticklabels(["$10^{-4}$", "$2{\\times}10^{-4}$", "$5{\\times}10^{-4}$", "$10^{-3}$", "$1.5{\\times}10^{-3}$", "$2{\\times}10^{-3}$"], rotation=20, ha="right")
    ax2.set_yticks(np.arange(len(eta_vals)))
    ax2.set_yticklabels([f"{int(round(100*e))}%" for e in eta_vals])
    ax2.set_xlabel(r"Physical Gate Error Rate $p_{\mathrm{phys}}$")
    ax2.set_ylabel(r"Tolerated Corrupted-Run Fraction $\eta_{\max}$")
    ax2.set_title(r"(b) Corrupted-Shot Profitable Steps ($\Delta k \leq 1$) & Shor Deficit")
    ax2.grid(False)

    assert_zero_lab_tokens(fig, "fig3")
    out = FIG_DIR / "fig3_corrupted_shot_cliff_and_lattice_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig4(j2: dict, j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): NIST MAXDEPTH (2^40, 2^64, 2^96) Parallel Grover Physical Qubit Walls vs RSA-2048
    md = j2["maxdepth_symmetric_resource_tables"]
    caps = ["2^40", "2^64", "2^96"]
    x = np.arange(len(caps))
    w = 0.19

    aes128_sc = [md["AES-128"][c]["physical_architectures"]["yoked_surface"]["log2_total_physical_qubits_tdepth_cap"] for c in caps]
    aes128_bb = [md["AES-128"][c]["physical_architectures"]["bb_qldpc"]["log2_total_physical_qubits_tdepth_cap"] for c in caps]
    aes256_sc = [md["AES-256"][c]["physical_architectures"]["yoked_surface"]["log2_total_physical_qubits_tdepth_cap"] for c in caps]
    sha256_sc = [md["SHA-256_cycle_cap"][c]["log2_physical_qubits_surface_code"] for c in caps]

    b1 = ax1.bar(x - 1.5 * w, aes128_bb, width=w, color=COL_TEAL, edgecolor="black", linewidth=0.55, label="AES-128 (BB-qLDPC, $T$-depth cap)")
    b2 = ax1.bar(x - 0.5 * w, aes128_sc, width=w, color=COL_NAVY, edgecolor="black", linewidth=0.55, label="AES-128 (Surface Code, $T$-depth cap)")
    b3 = ax1.bar(x + 0.5 * w, aes256_sc, width=w, color=COL_AMBER, edgecolor="black", linewidth=0.55, label="AES-256 (Surface Code, $T$-depth cap)")
    b4 = ax1.bar(x + 1.5 * w, sha256_sc, width=w, color=COL_CRIMSON, edgecolor="black", linewidth=0.55, label="SHA-256 (Surface Code, cycle cap)")

    for bars, col in ((b1, COL_TEAL), (b2, COL_NAVY), (b3, "#9A6700"), (b4, COL_CRIMSON)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 3.5,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=7.3,
                color=col,
                fontweight="bold",
            )

    rsa2048_log2_q = np.log2(849192.0)
    ax1.axhline(
        rsa2048_log2_q,
        color=COL_GREEN,
        linestyle="--",
        linewidth=1.8,
        label=f"RSA-2048 Gidney-Shor ($2^{{{rsa2048_log2_q:.1f}}} \\approx 8.5\\times 10^5$ qubits)",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([r"$\mathrm{MAXDEPTH}=2^{40}$", r"$\mathrm{MAXDEPTH}=2^{64}$", r"$\mathrm{MAXDEPTH}=2^{96}$"])
    ax1.set_ylabel(r"Required Physical Qubits $\log_2(Q_{\mathrm{phys}})$")
    ax1.set_ylim(0, 305)
    ax1.set_title("(a) Depth-Capped Parallel Grover Physical Footprint Walls")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.6)

    # Panel (b): Stage-(iv) Dyadic RNS CRT Accumulator Precision f(n) & Semiclassical QFT Rotation Threshold
    rot = j3["KT4_coherent_rotation_and_maxdepth_buffer"]["coherent_rotation_accumulator_audit"]
    n_mods = [r["n_bits"] for r in rot]
    f_pub = [r["published_accumulator_bits_f"] for r in rot]
    f_coh = [r["f_min_coherent_1pct_mask_bits"] for r in rot]
    f_rms = [r["f_min_unbiased_rms_1pct_mask_bits"] for r in rot]
    b_qft = [r["semiclassical_qft_b_min_bits"] for r in rot]

    min_sp = min(r["spare_coherent_accumulator_bits"] for r in rot)
    max_sp = max(r["spare_coherent_accumulator_bits"] for r in rot)
    ax2.fill_between(
        n_mods,
        f_coh,
        f_pub,
        color="#D4EFDF",
        alpha=0.70,
        label=f"Coherent CRT mask margin (+{min_sp} to +{max_sp} spare bits)",
    )
    ax2.plot(
        n_mods,
        f_pub,
        color=COL_NAVY,
        marker="o",
        linewidth=2.2,
        markersize=6.0,
        label="Published Stage-(iv) RNS dyadic accumulator $f(n)$",
    )
    ax2.plot(
        n_mods,
        f_coh,
        color=COL_CRIMSON,
        marker="s",
        linestyle="--",
        linewidth=1.9,
        markersize=5.6,
        label=r"Coherent CRT drift floor $f_{\min}^{\mathrm{coh}}(n)$ ($\leq 1\%$ coset mask)",
    )
    ax2.plot(
        n_mods,
        f_rms,
        color=COL_TEAL,
        marker="^",
        linestyle="-.",
        linewidth=1.9,
        markersize=5.6,
        label=r"Unbiased RMS CRT floor $f_{\min}^{\mathrm{RMS}}(n)$ ($\leq 1\%$ coset mask)",
    )
    ax2.plot(
        n_mods,
        b_qft,
        color=COL_PURPLE,
        marker="D",
        linestyle=":",
        linewidth=1.8,
        markersize=5.2,
        label=r"Semiclassical QFT floor $b_{\mathrm{QFT},\min}(n)$ ($\sqrt{\ln n / n}$)",
    )

    r2048 = next(r for r in rot if r["n_bits"] == 2048)
    ax2.annotate(
        f"RSA-2048 ($f=33$, $b_{{\\mathrm{{QFT}}}}=20$):\n"
        f"+{r2048['spare_coherent_accumulator_bits']} coherent CRT spare bits ({r2048['coherent_crt_drift_safety_factor_vs_1pct_mask']:.0f}x)\n"
        f"{r2048['semiclassical_qft_b20_safety_factor_vs_cai_young']:.1e}x QFT synthesis margin",
        xy=(2048, 33),
        xytext=(1080, 41.8),
        arrowprops={"arrowstyle": "->", "color": COL_NAVY, "lw": 1.1},
        fontsize=7.8,
        color=COL_NAVY,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": COL_NAVY, "alpha": 0.94},
        zorder=6,
    )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1024, 2048, 4096, 8192, 16384, 32768])
    ax2.set_xticklabels(["1,024", "2,048", "4,096", "8,192", "16,384", "32,768"])
    ax2.set_xlabel("RSA Modulus Bit-Length $n$")
    ax2.set_ylabel("CRT Accumulator / QFT Synthesis Precision (bits)")
    ax2.set_ylim(-11.5, 53)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.set_title("(b) Stage-(iv) CRT Accumulator & QFT Synthesis Precision")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.2)

    assert_zero_lab_tokens(fig, "fig4")
    out = FIG_DIR / "fig4_maxdepth_grover_and_coherent_rotation_walls.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Remove any stale pngs before generating strictly 4 figures
    for old_p in FIG_DIR.glob("*.png"):
        old_p.unlink()

    configure_style()
    j2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    j3 = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    generated: list[Path] = []
    with stage_timeout(seconds=60, label="fig1_two_tier_pareto_and_bdp_carveout"):
        generated.append(make_fig1(j2))
    with stage_timeout(seconds=60, label="fig2_rsa_modulus_scaling_and_crossover_phase_diagram"):
        generated.append(make_fig2(j2, j3))
    with stage_timeout(seconds=60, label="fig3_corrupted_shot_cliff_and_lattice_tradeoff"):
        generated.append(make_fig3(j3))
    with stage_timeout(seconds=60, label="fig4_maxdepth_grover_and_coherent_rotation_walls"):
        generated.append(make_fig4(j2, j3))

    pngs = sorted(FIG_DIR.glob("*.png"))
    assert len(pngs) == 4, f"Expected strictly 4 PNGs in {FIG_DIR}, found {len(pngs)}"
    for p in generated:
        print(f"[04_figures] Generated {p.relative_to(STREAM_DIR)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
