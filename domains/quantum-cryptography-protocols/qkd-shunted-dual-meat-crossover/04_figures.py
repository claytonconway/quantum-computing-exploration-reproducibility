#!/usr/bin/env python3
"""
WS-05 Publication-Grade 300 DPI Figures.

Reads verified analytical and numerical outputs from:
  - 01_derive.json
  - 02_solve.json
  - 03_kill_tests.json

Generates 4 multi-panel PNG figures in figures/fig1.png .. figures/fig4.png.
Strictly uses relative paths, src.runtime_guard, and clean scientific titles.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

STREAM_DIR = Path(__file__).resolve().parent
_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

enforce_thread_caps(max_threads=2)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def build_fig1(d01: dict, d02: dict, out_path: Path) -> None:
    p1 = d02["protocol_1_pmbb84"]
    sweep = p1["bypass_sweep"]
    zero_ext = p1["zero_extended_eta_sweep"]

    xi = np.array([r["xi_bypass"] for r in sweep], dtype=float)
    sqrt_xi = np.sqrt(xi)
    cutoff_fr = np.array([r["cutoff_fr_lb_bits"] for r in sweep], dtype=float)
    true_ub = np.array([r["true_feasible_attack_ub_bits"] for r in sweep], dtype=float)
    shunted = np.array([r["shunted_dual_clarabel_lb_bits"] for r in sweep], dtype=float)
    bdiag = np.array([r["blockdiag_rail_lb_bits"] for r in sweep], dtype=float)

    etas = np.array([r["eta"] for r in zero_ext], dtype=float)
    ze_min_eig = np.array([r["min_eig_Z_phi_zero_ext_mp50_raw"] for r in zero_ext], dtype=float)
    shunt_min_eig = np.array([r["shunted_dual_min_eig_Z_mp50_raw"] for r in sweep], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"wspace": 0.28})

    # Panel (a): O(sqrt(xi)) collapse and spectral-cutoff FR overshoot
    ax1.plot(sqrt_xi, cutoff_fr, "--", color="#D55E00", lw=2.0, label=r"Cutoff FR ($\tau_{\mathrm{FR}}=2\times 10^{-3}$, unsound)")
    ax1.plot(sqrt_xi, true_ub, "-", color="#003B73", lw=2.2, marker="o", ms=5.0, label="True Feasible Attack UB (mp50)")
    ax1.plot(sqrt_xi, shunted, "-", color="#009E73", lw=1.8, marker="s", ms=4.5, label=r"Un-clamped Fenchel Dual LB ($\xi>0$)")
    ax1.plot(sqrt_xi, bdiag, ":", color="#E69F00", lw=1.8, marker="^", ms=4.5, label="Block-Diagonal Boundary Rail")
    ax1.fill_between(sqrt_xi, true_ub, cutoff_fr, color="#D55E00", alpha=0.14, label="False-clear overshoot (+0.0676 bits)")

    ax1.annotate(
        "+23.4% overshoot\n(+0.0676 bits)",
        xy=(sqrt_xi[-1], 0.5 * (cutoff_fr[-1] + true_ub[-1])),
        xytext=(sqrt_xi[-1] * 0.54, 0.335),
        arrowprops={"arrowstyle": "->", "color": "#B23A00", "lw": 1.1},
        fontsize=8.2,
        color="#8F2D00",
        fontweight="bold",
    )
    ax1.set_xlabel(r"Square-Root Bypass Distinguishability $\sqrt{\xi}$")
    ax1.set_ylabel(r"Unsifted Relative Entropy $f(\rho)$ (bits/round)")
    ax1.set_title(r"(a) Coherent $\mathcal{O}(\sqrt{\xi})$ Collapse vs. Cutoff FR Overshoot")
    ax1.set_ylim(0.282, 0.364)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel (b): Raw 50-digit mpmath dual PSD eigenvalue check
    x_ze = np.arange(len(etas))
    x_sh = np.arange(len(sweep)) + len(etas) + 0.6
    bars_ze = ax2.bar(x_ze, ze_min_eig, width=0.62, color="#D55E00", alpha=0.88, label=r"Zero-Extended Dual ($\lambda_{\min}(\bar{Z}_\phi) < 0$, Fails PSD)")
    # Plot Shunted Dual on twin y-axis on positive micro-scale so both regimes are crystal clear
    ax2.axhline(0.0, color="#222222", lw=1.0)
    ax2.set_ylabel(r"Zero-Extended $\lambda_{\min}(\bar{Z}_\phi)$ (50-digit mpmath)", color="#A84300")
    ax2.tick_params(axis="y", labelcolor="#A84300")
    ax2.set_ylim(-2.45, 2.95)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    bars_sh = ax2_r.bar(
        x_sh,
        shunt_min_eig * 1e7,
        width=0.62,
        color="#009E73",
        alpha=0.90,
        label=r"Fenchel Dual ($\lambda_{\min}(\bar{Z}) > 0$, $\xi>0$)",
    )
    ax2_r.set_ylabel(r"Fenchel Dual $\lambda_{\min}(\bar{Z}) \times 10^{7}$ (mpmath)", color="#006B4E")
    ax2_r.tick_params(axis="y", labelcolor="#006B4E")
    ax2_r.set_ylim(-2.45, 2.95)
    ax2_r.grid(False)

    all_x = np.concatenate([x_ze, x_sh])
    all_labels = [f"$\\eta=10^{{{int(round(math.log10(e)))}}}$" for e in etas] + [
        f"$\\xi={r['xi_bypass']:.0e}$".replace("e-0", "e-") for r in sweep
    ]
    ax2.set_xticks(all_x)
    ax2.set_xticklabels(all_labels, rotation=28, ha="right", fontsize=7.8)
    ax2.axvline(len(etas) - 0.2, color="#666666", ls=":", lw=1.0)
    ax2.set_title("(b) Dual Operator PSD Verification (Un-Clamped 50d mpmath)")

    for rect, val in zip(bars_ze, ze_min_eig):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, val - 0.14, f"{val:.2f}", ha="center", va="top", fontsize=7.3, color="#8F2D00")
    for rect, val in zip(bars_sh, shunt_min_eig):
        ax2_r.text(rect.get_x() + rect.get_width() / 2.0, val * 1e7 + 0.06, f"{val:.1e}", ha="center", va="bottom", fontsize=7.0, color="#005A40")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.suptitle("Sub-Cutoff Trojan Bypass Relative-Entropy Collapse and Dual PSD Restoration (pmBB84)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig2(d02: dict, d03: dict, out_path: Path) -> None:
    amb = d02["protocol_1_pmbb84"]["ambient_dim_scaling_xi1e4"]
    d_amb = np.array([r["d_ambient"] for r in amb], dtype=float)
    gap_sh = np.array([r["shunted_dual_gap_bits"] for r in amb], dtype=float)
    gap_w6 = np.array([r["winick_eps1e6_gap_bits"] for r in amb], dtype=float)
    gap_w8 = np.array([r["winick_eps1e8_gap_bits"] for r in amb], dtype=float)

    qpsk20 = d02["protocol_3_dmcv_qpsk"]["qpsk_fock_ladder_eta040"]
    qpsk30 = d02["protocol_3_dmcv_qpsk"]["qpsk_30km_eta025_nc12"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"wspace": 0.28})

    # Panel (a): Ambient dimension d' scaling
    ax1.loglog(d_amb, gap_w6, "-o", color="#D55E00", lw=2.0, ms=5.5, label=r"Winick Depolarization ($\epsilon = 10^{-6}$)")
    ax1.loglog(d_amb, gap_w8, "-^", color="#E69F00", lw=1.8, ms=5.5, label=r"Winick Depolarization ($\epsilon = 10^{-8}$)")
    ax1.loglog(d_amb, gap_sh, "-s", color="#009E73", lw=2.2, ms=5.5, label="Exposing-Cone Shunted Dual (Invariant)")

    ratio = d03["KT2"]["contrast_ratio_vs_winick_eps1e6"]
    ax1.annotate(
        f"{ratio:.1f}x tighter\nat d' = 128",
        xy=(128, gap_sh[-1]),
        xytext=(38, 1.3e-4),
        arrowprops={"arrowstyle": "->", "color": "#006B4E", "lw": 1.1},
        fontsize=8.2,
        color="#005A40",
        fontweight="bold",
    )
    ax1.text(
        9.2,
        1.7e-5,
        f"Explicit 8->20 embedding shift: {d03['KT2']['explicit_8_to_20_embedding']['invariance_diff_bits']:.2e} bits",
        fontsize=7.6,
        color="#005A40",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#E8F6F2", "edgecolor": "#009E73", "alpha": 0.9},
    )
    ax1.set_xticks(d_amb)
    ax1.set_xticklabels([str(int(d)) for d in d_amb])
    ax1.set_xlabel(r"Ambient Hilbert Dimension $d'$")
    ax1.set_ylabel(r"Primal-Dual Bound Gap $\Delta f$ (bits/round)")
    ax1.set_title(r"(a) Ambient-Dimension Invariance vs. $\Theta(\epsilon d' \log_2(1/\epsilon))$")
    ax1.set_ylim(1e-5, 2.5e-2)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): 4-state QPSK DM-CV-QKD net key rate across Fock cutoffs & 30 km
    labels = [f"$N_c={r['N_c']}$ (20 km)\n$d_G={r['d_G']}$" for r in qpsk20] + [f"$N_c={qpsk30['N_c']}$ (30 km)\n$d_G={qpsk30['d_G']}$"]
    sh_rates = [r["net_keyrate_shunted_bits"] for r in qpsk20] + [qpsk30["net_keyrate_shunted_bits"]]
    w6_raw = [r["net_keyrate_winick_eps1e6_bits"] for r in qpsk20] + [qpsk30["net_keyrate_winick_eps1e6_bits"]]
    w6_rates = [max(0.0, v) for v in w6_raw]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, sh_rates, width=w, color="#009E73", label="Un-clamped Fenchel Dual")
    b2 = ax2.bar(x + w / 2, w6_rates, width=w, color="#D55E00", label=r"Winick Bound ($\epsilon = 10^{-6}$)")

    for rect, val in zip(b1, sh_rates):
        ax2.text(rect.get_x() + rect.get_width() / 2.0, val + 0.0007, f"{val:.4f}", ha="center", va="bottom", fontsize=7.2, color="#005A40")
    for idx_b, (rect, val, raw_v) in enumerate(zip(b2, w6_rates, w6_raw)):
        lbl_txt = f"{val:.4f}" if raw_v >= 0 else "0.0000"
        ax2.text(rect.get_x() + rect.get_width() / 2.0, val + 0.0007, lbl_txt, ha="center", va="bottom", fontsize=7.2, color="#8F2D00")

    ax2.annotate(
        f"100% erasure under Winick\n(raw {w6_raw[-1]:.4f} bits)",
        xy=(x[-1] + w / 2, 0.0022),
        xytext=(2.36, 0.0225),
        arrowprops={"arrowstyle": "->", "color": "#8F2D00", "lw": 1.1},
        fontsize=7.6,
        color="#8F2D00",
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Net Secret Key Rate (bits/round)")
    ax2.set_title(r"(b) 4-State QPSK DM-CV-QKD Across Fock Cutoffs ($d_G=144..208$)")
    ax2.set_ylim(0.0, 0.0445)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle("Dimension-Free Boundary Shunting vs. Global Depolarization Penalties", fontsize=11.5, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig3(d02: dict, d03: dict, out_path: Path) -> None:
    p1 = d02["protocol_1_pmbb84"]
    p2 = d02["protocol_2_leaky_mismatched_bb84"]
    p3 = d02["protocol_3_dmcv_qpsk"]

    leaky = p2["leaky_sweep"]
    deltas = np.array([r["delta_rx_leak"] for r in leaky], dtype=float)
    r_sh = np.array([r["net_keyrate_shunted_bits"] for r in leaky], dtype=float)
    r_ks = np.array([r["ks_2404_clarabel_lb_bits"] - r["ec_leak_bits"] for r in leaky], dtype=float)
    r_w32 = np.array([r["net_keyrate_winick_d32_eps1e6_bits"] for r in leaky], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"wspace": 0.30})

    # Panel (a): Leaky Asymmetric BB84 (eta_1 = 0.70, p_z = 0.70, d = 12)
    xg = np.arange(len(deltas))
    w = 0.25
    ax1.bar(xg - w, r_sh, width=w, color="#009E73", label="Un-clamped Fenchel Dual")
    ax1.bar(xg, r_ks, width=w, color="#0072B2", label="Koßmann\u2013Schwonnek (arXiv:2404.17016)")
    ax1.bar(xg + w, r_w32, width=w, color="#D55E00", label=r"Winick ($\epsilon=10^{-6}$, external $d_G=32$ ref.)")

    for i in range(len(xg)):
        ax1.text(xg[i] - w, r_sh[i] - 0.00025, f"{r_sh[i]:.5f}", ha="center", va="top", fontsize=7.0, color="white", fontweight="bold", rotation=90)
        ax1.text(xg[i], r_ks[i] - 0.00025, f"{r_ks[i]:.5f}", ha="center", va="top", fontsize=7.0, color="white", fontweight="bold", rotation=90)
        ax1.text(xg[i] + w, r_w32[i] - 0.00025, f"{r_w32[i]:.5f}", ha="center", va="top", fontsize=7.0, color="white", fontweight="bold", rotation=90)
    ax1.set_xticks(xg)
    ax1.set_xticklabels([f"$\\delta={g:g}$" for g in deltas])
    ax1.set_xlabel(r"Receiver Dephasing Leakage $\delta_{\mathrm{leak}} = 1 - \gamma$")
    ax1.set_ylabel("Net Secret Key Rate (bits/round)")
    ax1.set_title(r"(a) Leaky Mismatched BB84 ($\eta_1=0.70, p_z=0.70, d=12$)")
    ax1.set_ylim(0.1955, 0.2022)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (b): Multi-protocol solver closure and conservation residuals
    res_labels = [
        "pmBB84\nCLARABEL vs SCS",
        "Leaky BB84\nCLARABEL vs SCS",
        "DM-CV QPSK\nCLARABEL vs SCS",
        "8->20 Isometric\nEmbedding Diff",
        "Ideal Shunted\nvs Analytic",
        "Max Euler 1-Homog.\nResidual (mp50)",
    ]
    res_vals = [
        p1["max_clarabel_scs_diff"],
        p2["max_clarabel_scs_diff"],
        p3["max_clarabel_scs_diff"],
        d03["KT2"]["explicit_8_to_20_embedding"]["invariance_diff_bits"],
        abs(p1["ideal_full8_shunted_clarabel_bits"] - p1["analytic_unsifted_relent_bits"]),
        max(
            [r["shunted_euler_residual"] for r in p1["bypass_sweep"]]
            + [r["euler_residual"] for r in p2["leaky_sweep"]]
            + [r["euler_homogeneity_residual"] for r in p3["qpsk_fock_ladder_eta040"]]
            + [p3["qpsk_30km_eta025_nc12"]["euler_homogeneity_residual"]]
        ),
    ]
    y_pos = np.arange(len(res_labels))
    colors = ["#0072B2", "#0072B2", "#0072B2", "#009E73", "#56B4E9", "#009E73"]
    bars = ax2.barh(y_pos, res_vals, color=colors, alpha=0.88, height=0.58)
    ax2.axvline(1e-6, color="#D55E00", ls="--", lw=1.6, label=r"Verification Ceiling ($10^{-6}$)")
    ax2.set_xscale("log")
    ax2.set_xlim(1e-17, 2e-5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(res_labels, fontsize=8.0)
    ax2.invert_yaxis()
    for rect, val in zip(bars, res_vals):
        if val >= 1e-8:
            ax2.text(val * 0.55, rect.get_y() + rect.get_height() / 2.0, f"{val:.2e}", va="center", ha="right", fontsize=7.6, color="white", fontweight="bold")
        else:
            ax2.text(val * 1.6, rect.get_y() + rect.get_height() / 2.0, f"{val:.2e}", va="center", ha="left", fontsize=7.6, color="#222222")
    ax2.set_xlabel("Absolute Discrepancy / Residual (log scale)")
    ax2.set_title("(b) Cross-Solver & Homogeneity Verification Closure")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle("Multi-Protocol Independent Solver Agreement Across Discrete and Continuous-Variable QKD", fontsize=11.5, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig4(d01: dict, d02: dict, out_path: Path) -> None:
    p4 = d02["protocol_4_meat_phase_grid"]
    pgrid = p4["phase_grid"]
    fiber = p4["fiber_loss_regimes_N1e7"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"wspace": 0.28})

    # Panel (a): Finite-key rate R_MEAT(N, l_c) vs memory span l_c
    lc_by_N = {b["N_total"]: b["l_c_star"] for b in pgrid}
    palette = {
        100000: ("#D55E00", rf"$N = 10^5$ ($l_c^*={lc_by_N[100000]}$)"),
        1000000: ("#E69F00", rf"$N = 10^6$ ($l_c^*={lc_by_N[1000000]}$)"),
        10000000: ("#009E73", rf"$N = 10^7$ ($l_c^*={lc_by_N[10000000]}$)"),
        100000000: ("#0072B2", r"$N = 10^8$"),
        10000000000: ("#003B73", r"$N = 10^{10}$"),
    }
    r_unscaled_1e6 = 0.0
    for block in pgrid:
        Nt = block["N_total"]
        if Nt not in palette:
            continue
        col, lbl = palette[Nt]
        lc = np.array([c["l_c"] for c in block["curves"]], dtype=float)
        rm = np.array([c["meat_L_scaled_bits"] for c in block["curves"]], dtype=float)
        ax1.plot(lc, rm, "-o", color=col, lw=1.8, ms=3.8, label=lbl)
        if Nt == 1000000:
            ru = np.array([c["unscaled_L1_bits"] for c in block["curves"]], dtype=float)
            r_unscaled_1e6 = float(ru[0])
            ax1.plot(lc, ru, "--", color="#A84300", lw=1.7, label=r"Unscaled $L=1$ MEAT ($N=10^6$)")

    ax1.axhline(p4["base_single_round_rate_xi1e4_bits"], color="#555555", ls=":", lw=1.2, label=rf"Asymptotic $r_\infty = {p4['base_single_round_rate_xi1e4_bits']:.4f}$")
    ax1.annotate(
        rf"MEAT $= 0$ at $l_c \geq {lc_by_N[1000000]}$" + f"\n(L=1 claims {r_unscaled_1e6:.4f})",
        xy=(40, 0.002),
        xytext=(42, 0.026),
        arrowprops={"arrowstyle": "->", "color": "#8F2D00", "lw": 1.1},
        fontsize=7.2,
        color="#8F2D00",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF5EE", "edgecolor": "#D55E00", "alpha": 0.92},
    )
    ax1.set_xscale("symlog", linthresh=2.0)
    ax1.set_xlim(-0.2, 600)
    ax1.set_ylim(-0.008, 0.220)
    ax1.set_xlabel(r"Source Correlation Memory Span $l_c$ (pulses)")
    ax1.set_ylabel(r"Finite-Key Rate $R(N, l_c)$ (bits/round)")
    ax1.set_title(r"(a) $L$-Scaled MEAT Turn-Off vs. Unscaled $L=1$ Accounting")
    ax1.legend(bbox_to_anchor=(0.5, -0.17), loc="upper center", frameon=True, framealpha=0.92, fontsize=7.3, ncol=2)

    # Panel (b): Closed-form critical span L*(N) - 1 across fiber distances (exact Theorem 3 root)
    N_dense = np.logspace(5, 10, 120)
    c2 = d01["theorem_3"]["c2_renyi_qubit_mp50"]
    A_pa = d01["theorem_3"]["A_PA_eps1e12_bits_mp50"]
    Lam = d01["theorem_3"]["Lambda_EV_eps1e12_bits_mp50"]

    def l_star_closed(N_arr: np.ndarray, r_inf: float) -> np.ndarray:
        rad_arg = c2 + r_inf - Lam / N_arr
        out = np.full_like(N_arr, np.nan, dtype=float)
        valid = rad_arg > c2
        out[valid] = (N_arr[valid] / A_pa) * (np.sqrt(rad_arg[valid]) - math.sqrt(c2)) ** 2 - 1.0
        return out

    fiber_styles = [
        (0.0, 1.0, "#003B73", "-"),
        (25.0, 10 ** (-0.2 * 25.0 / 10.0), "#009E73", "-"),
        (50.0, 10 ** (-0.2 * 50.0 / 10.0), "#D55E00", "-"),
    ]
    r_base = p4["base_single_round_rate_xi1e4_bits"]
    for dist_km, eta_ch, col, ls in fiber_styles:
        lc_curve = l_star_closed(N_dense, r_base * eta_ch)
        mask = np.isfinite(lc_curve) & (lc_curve > 0.2)
        lbl_fc = f"{dist_km:.0f} km, fixed-$c_2$ ($\\eta={eta_ch:.2g}$)" if dist_km > 0 else "0 km lossless ($\\eta=1.0$)"
        ax2.loglog(N_dense[mask], lc_curve[mask], ls, color=col, lw=2.0, label=lbl_fc)
        if dist_km > 0:
            lc_cc = l_star_closed(eta_ch * N_dense, r_base)
            mask_cc = np.isfinite(lc_cc) & (lc_cc > 0.2)
            ax2.loglog(N_dense[mask_cc], lc_cc[mask_cc], "--", color=col, lw=2.0, alpha=0.95, zorder=4, label=f"{dist_km:.0f} km, click-cond. ($N_{{\\det}}=\\eta N$)")

    # Plot verified continuous threshold L*(N) - 1 on the 0 km curve
    grid_N = np.array([b["N_total"] for b in pgrid], dtype=float)
    grid_lc = np.array([b["L_star_real"] - 1.0 for b in pgrid], dtype=float)
    ax2.loglog(grid_N, grid_lc, "o", color="#003B73", ms=4.8, mfc="white", mew=1.4, label=r"Verified $L^*(N)-1$ (0 km)")

    label_configs = {
        0.0: ((2.6e6, 450.0), "right"),
        25.0: ((4.2e7, 4.2), "left"),
        50.0: ((1.8e7, 1.05), "left"),
    }
    for row in fiber:
        cont_val = row["N_1e7_L_star_real"] - 1.0
        ax2.loglog(1e7, cont_val, "s", color="#222222", ms=5.0, zorder=5)
        (tx, ty), ha_align = label_configs[row["distance_km"]]
        ax2.annotate(
            f"$l_c^*={row['N_1e7_l_c_star']}$ ({row['distance_km']:.0f} km)",
            xy=(1e7, cont_val),
            xytext=(tx, ty),
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
            fontsize=7.3,
            color="#222222",
            ha=ha_align,
            va="center",
        )

    ax2.set_xlabel(r"Total Transmitted Pulses $N$")
    ax2.set_ylabel(r"Continuous Threshold $L^*(N) - 1$ (pulses)")
    ax2.set_title(r"(b) Critical Memory Span: Click-Conditioned vs. Fixed-$c_2$")
    ax2.set_xlim(8e4, 1.3e10)
    ax2.set_ylim(0.5, 1e6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9, ncol=1)

    fig.suptitle("Correlated-Source MEAT Finite-Key Phase Diagram and Critical Memory Span Scaling", fontsize=11.5, fontweight="bold", y=1.02)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_style()
    d01 = json.loads((STREAM_DIR / "01_derive.json").read_text(encoding="utf-8"))
    d02 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    d03 = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    fig_dir = STREAM_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with stage_timeout(seconds=60, label="ws05_04_figures"):
        build_fig1(d01, d02, fig_dir / "fig1.png")
        build_fig2(d02, d03, fig_dir / "fig2.png")
        build_fig3(d02, d03, fig_dir / "fig3.png")
        build_fig4(d01, d02, fig_dir / "fig4.png")

    print("[WS-05 04_figures] Generated figures/fig1.png .. figures/fig4.png (300 DPI)")


if __name__ == "__main__":
    main()
