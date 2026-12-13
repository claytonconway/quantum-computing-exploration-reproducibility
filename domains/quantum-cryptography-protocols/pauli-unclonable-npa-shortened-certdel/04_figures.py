#!/usr/bin/env python3
"""Stage 4 Publication Figures for Stream ws_06.

Generates strictly four 300-DPI two-panel publication figures from the verified JSON
artifacts (01_derive.json, 02_solve.json, 03_kill_tests.json) with zero internal lab
tokens and zero hardcoded host paths:
  - figures/fig1_operator_npa_primal_dual_closure.png
  - figures/fig2_photonic_loss_cliff_and_heralded_reach.png
  - figures/fig3_projective_shortened_hamming_thresholds.png
  - figures/fig4_finite_blocklength_microcanonical_certdel.png
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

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

# Colorblind-safe Okabe-Ito / publication palette
COL_NAVY = "#1B365D"
COL_TEAL = "#0072B2"
COL_GREEN = "#009E73"
COL_AMBER = "#D9822B"
COL_CRIMSON = "#C0392B"
COL_PURPLE = "#6C3483"
COL_SLATE = "#5D6D7E"

FORBIDDEN_TOKEN_RE = re.compile(
    r"\b(WS-0[1-6]|KT[1-4]|KT-[0-9A-Z]+|Scout|Track\s*[0-9IVX]+|SPK-[0-9A-Z-]+|CLM-[0-9A-Z-]+|MC[1-4])\b",
    re.IGNORECASE,
)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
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


def make_fig1(j1: dict[str, Any], j2: dict[str, Any], j3: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): K = 2..7 Pairwise Anticommuting Reflection Primal-Dual Closure
    t1 = j1["theorem1_operator_npa_and_pauli_tightness"]
    op2 = j2["operator_npa_and_cloners"]
    k67 = j3["KT1"]["k6_k7_anticommuting_primal_dual_closure"]

    ks = [row["K_anticommuting_reflections"] for row in t1["anticommuting_k_ladder"]]
    k_dense = np.linspace(1.85, 7.25, 250)
    ax1.plot(
        k_dense,
        0.5 + 0.5 / np.sqrt(k_dense),
        color=COL_NAVY,
        linewidth=2.2,
        zorder=2,
        label=r"Exact SOS / Level-1 NPA law $\frac{1}{2} + \frac{1}{2\sqrt{K}}$",
    )

    npa_ubs = [
        op2["n1_bb84_k2"]["clarabel_level1plusBC"]["npa_ub"],
        op2["n1_all_pauli_k3"]["clarabel_level1plusBC"]["npa_ub"],
        op2["n2_anticommuting_k4"]["clarabel_level1"]["level1_npa_ub"],
        op2["n2_anticommuting_k5"]["clarabel_level1"]["level1_npa_ub"],
        k67["K6"]["clarabel_level1_ub"],
        k67["K7"]["clarabel_level1_ub"],
    ]
    iso_lbs = [
        op2["n1_bb84_k2"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        op2["n1_all_pauli_k3"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        op2["n2_anticommuting_k4"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        op2["n2_anticommuting_k5"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        k67["K6"]["explicit_isometry_lb"],
        k67["K7"]["explicit_isometry_lb"],
    ]

    ax1.scatter(
        ks,
        npa_ubs,
        s=92,
        facecolors="none",
        edgecolors=COL_TEAL,
        linewidths=2.0,
        marker="o",
        zorder=4,
        label="Operator-valued NPA upper bound (CLARABEL & SCS)",
    )
    ax1.scatter(
        ks,
        iso_lbs,
        s=48,
        color=COL_GREEN,
        marker="^",
        zorder=5,
        label="Equi-angular projection-broadcast lower bound ($D=0$)",
    )

    # n=1 K=3 Schur-resolvent UB & Werner symmetric cloner markers:
    schur_n1 = op2["n1_all_pauli_k3"]["schur_resolvent_ub_2607_21551"]
    werner_n1 = op2["n1_all_pauli_k3"]["werner_symmetric_coherent_cloner_win"]
    ax1.scatter(
        [3],
        [schur_n1],
        s=85,
        color=COL_CRIMSON,
        marker="D",
        edgecolor="black",
        linewidths=0.7,
        zorder=5,
        label=r"Schur-resolvent bound ($n=1$, $\frac{1}{2}+\frac{1}{2}\sqrt{2/3}$)",
    )
    ax1.scatter(
        [3],
        [werner_n1],
        s=80,
        color=COL_PURPLE,
        marker="s",
        edgecolor="black",
        linewidths=0.7,
        zorder=5,
        label=r"Symmetric $1\rightarrow 2$ coherent cloner ($2/3$ at $n=1$)",
    )
    ax1.annotate(
        "",
        xy=(3.0, iso_lbs[1] + 0.004),
        xytext=(3.0, schur_n1 - 0.004),
        arrowprops={"arrowstyle": "<->", "color": COL_CRIMSON, "lw": 1.6},
    )
    ax1.text(
        2.86,
        0.900,
        f"Schur slack = {schur_n1 - iso_lbs[1]:.4f}\n($\\sqrt{{2}}$ bias factor)",
        fontsize=8.3,
        color=COL_CRIMSON,
        ha="right",
        va="center",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FDEDEC", "ec": COL_CRIMSON, "lw": 0.8},
    )
    ax1.axhline(0.5, color=COL_SLATE, linestyle=":", linewidth=1.3, label="Random-guess floor ($0.50$)")

    ax1.set_title("(a) Anticommuting Reflection Primal-Dual Tightness")
    ax1.set_xlabel("Number of Pairwise Anticommuting Pauli Reflections $K$")
    ax1.set_ylabel("Simultaneous Winning Probability $p_{\\mathrm{win}}^*$")
    ax1.set_xticks(ks)
    ax1.set_xlim(1.70, 7.35)
    ax1.set_ylim(0.47, 0.965)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Multi-Qubit n = 1, 2, 3 Pauli Ensemble Structural Dichotomy
    gen_n = {row["n_qubits"]: row for row in t1["general_n_all_pauli_comparison"]}
    tp9_d = op2["n2_tensor_pauli_m9"]
    f15_d = op2["n2_full_pauli_m15_5mubs"]

    categories = [
        "$n=1$ All-Pauli\n($M=3$)",
        "$n=2$ Tensor-Pauli\n($\\{X,Y,Z\\}^{\\otimes 2}, M=9$)",
        "$n=2$ Full Pauli\n(5 MUBs, $M=15$)",
        "$n=3$ Full Pauli\n($M=63$)",
    ]
    x_idx = np.arange(len(categories))
    w_bar = 0.20

    prod_vals = [
        op2["n1_all_pauli_k3"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        tp9_d["unentangled_product_octahedral_isometry"]["explicit_isometry_lb"],
        f15_d["product_octahedral_isometry"]["explicit_isometry_lb"],
        gen_n[3]["product_octahedral_broadcast_lb"],
    ]
    best_lb_vals = [
        op2["n1_all_pauli_k3"]["explicit_isometry_cloner"]["explicit_isometry_lb"],
        tp9_d["maximally_entangled_bell_basis_isometry"]["explicit_isometry_lb"],
        f15_d["product_octahedral_isometry"]["explicit_isometry_lb"],
        gen_n[3]["product_octahedral_broadcast_lb"],
    ]
    npa1_vals = [
        gen_n[1]["level1_operator_npa_analytical_ub"],
        tp9_d["clarabel_level1"]["level1_npa_ub"],
        gen_n[2]["level1_operator_npa_analytical_ub"],
        gen_n[3]["level1_operator_npa_analytical_ub"],
    ]
    schur_vals = [
        gen_n[1]["schur_resolvent_ub_2607_21551"],
        tp9_d["subset_schur_resolvent_ub_2607_21811"],
        gen_n[2]["schur_resolvent_ub_2607_21551"],
        gen_n[3]["schur_resolvent_ub_2607_21551"],
    ]

    ax2.bar(
        x_idx - 1.5 * w_bar,
        prod_vals,
        width=w_bar,
        color=COL_SLATE,
        edgecolor="black",
        linewidth=0.6,
        label="Unentangled product-octahedral broadcast",
    )
    ax2.bar(
        x_idx - 0.5 * w_bar,
        best_lb_vals,
        width=w_bar,
        color=COL_GREEN,
        edgecolor="black",
        linewidth=0.6,
        label="Optimal projective broadcast (entangled on $M=9$)",
    )
    ax2.bar(
        x_idx + 0.5 * w_bar,
        npa1_vals,
        width=w_bar,
        color=COL_TEAL,
        edgecolor="black",
        linewidth=0.6,
        label="Level-1 operator-valued NPA upper bound",
    )
    ax2.bar(
        x_idx + 1.5 * w_bar,
        schur_vals,
        width=w_bar,
        color=COL_CRIMSON,
        edgecolor="black",
        linewidth=0.6,
        label="Schur-resolvent upper bound (full & subset)",
    )

    # Annotate +1/9 entanglement jump on M=9 and 0.0081 bracket on M=15:
    ax2.annotate(
        f"+1/9 entangled\nbasis jump\n({best_lb_vals[1]:.4f})",
        xy=(x_idx[1] - 0.5 * w_bar, best_lb_vals[1] + 0.005),
        xytext=(x_idx[1] - 0.08, 0.890),
        fontsize=8.1,
        color=COL_NAVY,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": COL_NAVY, "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#EBF5FB", "ec": COL_TEAL, "lw": 0.8},
    )
    ax2.text(
        x_idx[2] + 0.0,
        npa1_vals[2] + 0.015,
        f"[{best_lb_vals[2]:.4f},\n {npa1_vals[2]:.4f}]",
        fontsize=8.0,
        ha="center",
        color=COL_NAVY,
        fontweight="bold",
    )
    ax2.axhline(0.5, color=COL_SLATE, linestyle=":", linewidth=1.2)
    ax2.set_title("(b) Multi-Qubit Pauli Ensembles ($n = 1, 2, 3$)")
    ax2.set_ylabel("Simultaneous Winning Probability")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(categories)
    ax2.set_ylim(0.45, 1.01)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)

    out = FIG_DIR / "fig1_operator_npa_primal_dual_closure.png"
    assert_zero_lab_tokens(fig, out.name)
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2(j2: dict[str, Any], j3: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): Unheralded Photonic Loss-Splitting Phase Curve vs Transmittance eta
    atlas = j2["unheralded_loss_phase_atlas"]
    eta_dense = np.linspace(0.10, 1.00, 360)

    def closed_unheralded(K: int, eta_arr: np.ndarray, gam: float) -> np.ndarray:
        p_int = 1.0 - gam
        p_cl = 0.5 + (1.0 - 2.0 * gam) / (2.0 * math.sqrt(K))
        return np.where(eta_arr <= 0.5, p_int, ((1.0 - eta_arr) * p_int + (2.0 * eta_arr - 1.0) * p_cl) / eta_arr)

    ax1.axvspan(0.10, 0.50, color="#FADBD8", alpha=0.45, zorder=0, label=r"Unheralded collapse ($\eta \leq 0.50$, $\geq 3.01$ dB)")
    ax1.axvline(0.50, color=COL_CRIMSON, linestyle="--", linewidth=1.6, zorder=2)

    ax1.plot(
        eta_dense,
        closed_unheralded(2, eta_dense, 0.0),
        color=COL_AMBER,
        linewidth=2.1,
        label="Unheralded BB84 ($K=2$, $\\gamma=0$)",
    )
    ax1.plot(
        eta_dense,
        closed_unheralded(3, eta_dense, 0.0),
        color=COL_NAVY,
        linewidth=2.3,
        label="Unheralded All-Pauli ($K=3$, $\\gamma=0$)",
    )
    ax1.plot(
        eta_dense,
        closed_unheralded(3, eta_dense, 0.05),
        color=COL_TEAL,
        linestyle="-.",
        linewidth=2.0,
        label="Unheralded All-Pauli ($K=3$, $\\gamma=0.05$)",
    )

    pts_g0 = [r for r in atlas if r["gamma"] == 0.0]
    ax1.scatter(
        [r["eta"] for r in pts_g0],
        [r["all_pauli_k3_p_win_clarabel"] for r in pts_g0],
        color=COL_NAVY,
        s=34,
        zorder=4,
    )
    ax1.scatter(
        [r["eta"] for r in pts_g0],
        [r["bb84_k2_p_win_clarabel"] for r in pts_g0],
        color=COL_AMBER,
        marker="s",
        s=32,
        zorder=4,
    )

    p_herald_k3 = 0.5 + 0.5 / math.sqrt(3.0)
    ax1.axhline(
        p_herald_k3,
        color=COL_GREEN,
        linestyle="--",
        linewidth=2.0,
        label=f"Pre-challenge heralded All-Pauli ({p_herald_k3:.4f})",
    )
    ax1.text(
        0.30,
        0.878,
        "3.01 dB Beam-Splitting Wall\n($15.05$ km at $0.20$ dB/km):\n50/50 intact routing gives\n$p_{\\mathrm{win}}^* = 1 - \\gamma$",
        fontsize=8.4,
        ha="center",
        color=COL_CRIMSON,
        bbox={"boxstyle": "round,pad=0.26", "fc": "white", "ec": COL_CRIMSON, "lw": 0.9},
    )

    ax1.set_title("(a) Unheralded Loss-Postselected Beam-Splitting Cliff")
    ax1.set_xlabel("Single-Photon Channel Transmittance $\\eta$")
    ax1.set_ylabel("Simultaneous Per-Click Winning Probability")
    ax1.set_xlim(0.10, 1.02)
    ax1.set_ylim(0.685, 1.025)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94)

    # Panel (b): Pre-Challenge Heralded Maximum Telecom Fiber Reach vs Dark-Count Rate p_dark
    kt2 = j3["KT2"]
    grid_g01 = sorted(
        [c for c in kt2["heralded_dark_count_reach_grid"] if c["gamma_0"] == 0.01],
        key=lambda r: r["p_dark"],
    )
    pds = [c["p_dark"] for c in grid_g01]

    ax2.plot(
        pds,
        [c["all_pauli_k3_agree_moe_L_max_km"] for c in grid_g01],
        color=COL_NAVY,
        marker="o",
        linewidth=2.2,
        label="All-Pauli MoE ($K=3$, identical answer, $21.13\\%$)",
    )
    ax2.plot(
        pds,
        [c["bb84_k2_agree_moe_L_max_km"] for c in grid_g01],
        color=COL_AMBER,
        marker="s",
        linewidth=2.0,
        label="BB84 MoE ($K=2$, identical answer, $14.64\\%$)",
    )
    ax2.plot(
        pds,
        [c["all_pauli_k3_nonident_moe_L_max_km"] for c in grid_g01],
        color=COL_TEAL,
        marker="^",
        linestyle="--",
        linewidth=2.0,
        label="All-Pauli MoE ($K=3$, non-identical $\\gamma_*/2$, $10.57\\%$)",
    )
    ax2.plot(
        pds,
        [c["all_pauli_k3_syndrome_ue_tfkw_L_max_km"] for c in grid_g01],
        color=COL_GREEN,
        marker="D",
        linestyle="-.",
        linewidth=2.0,
        label="1sDI key extraction / asym. UE ($D(\\gamma\\parallel\\gamma_*)>h_2(\\gamma)$, $2.83\\%$)",
    )

    cliff_km = kt2["unheralded_cliff_km_at_0p2db"]
    ax2.axhline(
        cliff_km,
        color=COL_CRIMSON,
        linestyle=":",
        linewidth=2.1,
        label=f"Unheralded 3.01-dB loss cliff ({cliff_km:.2f} km)",
    )
    l_snspd = kt2["heralded_k3_agree_L_max_km_g0_0p01_pdark_1e7"]
    l_ue_tfkw = kt2["heralded_k3_syndrome_ue_tfkw_L_max_km_g0_0p01_pdark_1e7"]
    ratio_snspd = kt2["metric_heralded_to_unheralded_fiber_reach_ratio_snspd"]
    ax2.annotate(
        f"SNSPD ($p_{{\\mathrm{{dark}}}}=10^{{-7}}$):\nMoE: {l_snspd:.1f} km ({ratio_snspd:.1f}x cliff)\n1sDI / asym. UE: {l_ue_tfkw:.1f} km",
        xy=(1e-7, l_ue_tfkw - 6.0),
        xytext=(1.08e-7, 132.0),
        fontsize=8.2,
        color=COL_NAVY,
        arrowprops={"arrowstyle": "->", "color": COL_NAVY, "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.24", "fc": "#EBF5FB", "ec": COL_NAVY, "lw": 0.8},
    )

    ax2.set_xscale("log")
    ax2.set_title("(b) Pre-Challenge Heralded Telecom Reach ($\\gamma_0 = 1\\%,\\; 0.20$ dB/km)")
    ax2.set_xlabel("Per-Detector Dark-Count Probability $p_{\\mathrm{dark}}$")
    ax2.set_ylabel("Maximum Secure Fiber Distance $L_{\\max}$ (km)")
    ax2.set_ylim(0.0, 365.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)

    out = FIG_DIR / "fig2_photonic_loss_cliff_and_heralded_reach.png"
    assert_zero_lab_tokens(fig, out.name)
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3(j1: dict[str, Any], j2: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): PG(r - 1, F_2) Shortened Hamming Rank-Deficit Probability & Double-Exponential Law
    t3 = j1["theorem3_projective_shortened_hamming"]
    ham_rows = [r for r in t3["hamming_family_closed_form"] if r["r"] in (3, 4, 5)]

    # Bar chart of rank-deficit probabilities P(rank == r - d_def) for d_def in {0, 1, 2, 3} on log scale:
    deficits = [0, 1, 2, 3]
    x_d = np.arange(len(deficits))
    w_b = 0.25
    colors_r = {3: COL_GREEN, 4: COL_TEAL, 5: COL_NAVY}

    for idx_r, row in enumerate(ham_rows):
        r_val = row["r"]
        tot_pat = float(row["total_patterns"])
        probs = []
        for d_def in deficits:
            s_rank = r_val - d_def
            cnt = row["rank_counts_c_rs"].get(str(s_rank), 0)
            probs.append(max(1e-11, cnt / tot_pat))
        ax1.bar(
            x_d + (idx_r - 1) * w_b,
            probs,
            width=w_b,
            color=colors_r[r_val],
            edgecolor="black",
            linewidth=0.6,
            label=(
                f"$r={r_val}$ {row['code']}: $\\bar{{s}}_{r_val} = {row['mean_syndrome_rank_float']:.4f}$ "
                f"(deficit ${row['rank_deficit_float']:.5f}$)"
            ),
        )

    r3_row = ham_rows[0]
    ax1.annotate(
        f"$r=3$ [7,4,3] ($\\epsilon=0.5$):\n$\\bar{{s}}_3 = 339/128 = 2.6484$ bits/blk\n"
        f"({r3_row['rank_deficient_count']}/128 = {100*r3_row['rank_deficient_fraction']:.3f}% rank-deficient)",
        xy=(1 - w_b, r3_row["rank_counts_c_rs"]["2"] / 128.0),
        xytext=(1.92, 6.5e-2),
        fontsize=8.1,
        color=COL_NAVY,
        va="bottom",
        arrowprops={"arrowstyle": "->", "color": COL_GREEN, "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.24", "fc": "#E8F8F5", "ec": COL_GREEN, "lw": 0.9},
    )

    ax1.set_yscale("log")
    ax1.set_title("(a) $\\mathrm{PG}(r-1,\\mathbb{F}_2)$ Shortened Hamming Rank-Deficit Census")
    ax1.set_xlabel("Syndrome Rank Deficit $r - \\mathrm{rank}_{\\mathbb{F}_2}(H_r[:,\\bar{\\mathcal{I}}(\\theta)])$ (bits/block)")
    ax1.set_ylabel("Single-Block Probability Mass at $\\epsilon = 0.50$ (log scale)")
    ax1.set_xticks(x_d)
    ax1.set_xticklabels(["$0$ (Full rank $r$)", "$1$ (Hyperplane)", "$2$ (Codim-2 flat)", "$3$ (Codim-3 flat)"])
    ax1.set_ylim(2e-10, 800.0)
    ax1.set_yticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1.0])
    ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93)

    # Panel (b): Asymptotic Certified-Deletion Noise Threshold delta_r*(eps) vs Hadamard Check Fraction eps
    eps_sw = j2["shortened_hamming_and_cauchy"]["hadamard_fraction_eps_sweep"]
    eps_x = [r["eps_hadamard_fraction"] for r in eps_sw]

    ax2.plot(
        eps_x,
        [100.0 * r["r3_delta_typical"] for r in eps_sw],
        color=COL_GREEN,
        marker="o",
        linewidth=2.3,
        label="[7,4,3] Typicality-sliced shortened syndrome (exact)",
    )
    ax2.plot(
        eps_x,
        [100.0 * r["r3_delta_coarse"] for r in eps_sw],
        color=COL_CRIMSON,
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="[7,4,3] Coarse full-code bound (Xu & Takeuchi 2026)",
    )
    ax2.plot(
        eps_x,
        [100.0 * r["r4_delta_typical"] for r in eps_sw],
        color=COL_TEAL,
        marker="^",
        linewidth=2.0,
        label="[15,11,3] Typicality-sliced shortened syndrome",
    )
    ax2.plot(
        eps_x,
        [100.0 * r["r4_delta_coarse"] for r in eps_sw],
        color=COL_SLATE,
        linestyle=":",
        linewidth=1.8,
        label="[15,11,3] Coarse full-code bound",
    )

    d_c_05 = 100.0 * r3_row["eps_0p5_delta_star_coarse"]
    d_t_05 = 100.0 * r3_row["eps_0p5_delta_star_typical"]
    gain_05 = r3_row["eps_0p5_delta_star_gain_ratio"]
    resc = t3["boundary_rescue_r3_eps_4_over_7"]
    d_resc = 100.0 * resc["typical_delta_star_rescued"]

    ax2.annotate(
        f"$\\epsilon = 0.50$: {d_c_05:.2f}% $\\rightarrow$ {d_t_05:.2f}%\n({gain_05:.3f}x threshold doubling)",
        xy=(0.50, d_t_05),
        xytext=(0.105, 4.5),
        fontsize=8.3,
        color=COL_NAVY,
        arrowprops={"arrowstyle": "->", "color": COL_GREEN, "lw": 1.3},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#E8F8F5", "ec": COL_GREEN, "lw": 0.9},
    )
    ax2.annotate(
        f"$\\epsilon = 4/7$: coarse $0\\% \\rightarrow$ {d_resc:.2f}%\n(rescues zero-rate boundary)",
        xy=(4.0 / 7.0, d_resc),
        xytext=(0.105, 0.7),
        fontsize=8.2,
        color=COL_CRIMSON,
        arrowprops={"arrowstyle": "->", "color": COL_CRIMSON, "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FDEDEC", "ec": COL_CRIMSON, "lw": 0.8},
    )

    ax2.set_title("(b) Certified-Deletion Noise Threshold vs. Check Fraction $\\epsilon$")
    ax2.set_xlabel("Hadamard Verification Check Fraction $\\epsilon = \\mathrm{wt}(\\theta) / L_{\\mathrm{out}}$")
    ax2.set_ylabel("Tolerable Verification Error Threshold $\\delta_r^*(\\epsilon)$ (%)")
    ax2.set_xlim(0.08, 0.635)
    ax2.set_ylim(-0.4, 21.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93)

    out = FIG_DIR / "fig3_projective_shortened_hamming_thresholds.png"
    assert_zero_lab_tokens(fig, out.name)
    fig.savefig(out)
    plt.close(fig)
    return out


def compute_exact_r3_microcanonical_pmf(n_blocks: int) -> tuple[list[float], list[float]]:
    """Recompute exact rational microcanonical PMF for [7,4,3] at n_blocks in < 5ms for plotting."""
    from importlib import import_module

    if str(STREAM_DIR) not in sys.path:
        sys.path.insert(0, str(STREAM_DIR))
    d01 = import_module("01_derive")
    poly3: dict[tuple[int, int], int] = {}
    for m in range(8):
        for s in range(4):
            c = d01.pg_bivariate_count(3, m, s)
            if c > 0:
                poly3[(7 - m, s)] = c
    W = (7 * n_blocks) // 2
    dp: dict[tuple[int, int], int] = {(0, 0): 1}
    for _ in range(n_blocks):
        nxt: dict[tuple[int, int], int] = {}
        for (w0, r0), c0 in dp.items():
            for (wb, rb), cb in poly3.items():
                nw = w0 + wb
                if nw <= W:
                    nr = r0 + rb
                    nxt[(nw, nr)] = nxt.get((nw, nr), 0) + c0 * cb
        dp = nxt
    tot = math.comb(7 * n_blocks, W)
    xs = []
    ys = []
    for (wf, rf), cnt in sorted(dp.items()):
        if wf == W and cnt > 0:
            p_val = float(Fraction(cnt, tot))
            if p_val > 0.0:
                xs.append(rf / float(n_blocks))
                ys.append(p_val)
    return xs, ys


def make_fig4(j2: dict[str, Any], j3: dict[str, Any]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), constrained_layout=True)

    # Panel (a): Microcanonical Fixed-Weight Syndrome Concentration (N_blk = 16, 32, 64)
    max_c_diff = j2["summary_discrepancies"]["max_cauchy_mpmath60_vs_fraction_diff"]
    palette_nb = {16: COL_AMBER, 32: COL_TEAL, 64: COL_NAVY}
    markers_nb = {16: "s", 32: "^", 64: "o"}

    for nb in (16, 32, 64):
        xs, ys = compute_exact_r3_microcanonical_pmf(nb)
        ax1.plot(
            xs,
            ys,
            color=palette_nb[nb],
            linewidth=1.9,
            label=f"$N_{{\\mathrm{{blk}}}} = {nb}$ ($L_{{\\mathrm{{out}}}}={7*nb}$, Fraction & Cauchy)",
        )
        # Subsample markers cleanly
        step_m = 1 if nb == 16 else (2 if nb == 32 else 3)
        ax1.scatter(xs[::step_m], ys[::step_m], color=palette_nb[nb], marker=markers_nb[nb], s=26, zorder=4)

    y_ref_bot, y_ref_top = 1e-19, 0.75
    ax1.plot([339.0 / 128.0, 339.0 / 128.0], [y_ref_bot, y_ref_top], color=COL_GREEN, linestyle="--", linewidth=1.8, label="Exact mean $339/128 = 2.6484$")
    ax1.plot([2.85, 2.85], [y_ref_bot, y_ref_top], color=COL_PURPLE, linestyle="-.", linewidth=1.6, label="Typicality slice $s_{\\mathrm{cap}} = 2.85$")
    ax1.plot([3.00, 3.00], [y_ref_bot, y_ref_top], color=COL_CRIMSON, linestyle=":", linewidth=1.9, label="Worst-case full rank $r = 3.00$")

    ax1.text(
        1.76,
        1.5e-1,
        f"Exact Fraction GF vs.\n60-digit 2D Cauchy contour:\nmax diff = {max_c_diff:.2e}\n\nWorst-case point $3.00$:\nrealized at $192/192$ ($N_{{\\mathrm{{blk}}}}=64$)",
        fontsize=8.1,
        color=COL_NAVY,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F8F9F9", "ec": COL_SLATE, "lw": 0.8},
    )

    ax1.set_yscale("log")
    ax1.set_title("(a) Microcanonical Fixed-Weight Syndrome Concentration ([7,4,3])")
    ax1.set_xlabel("Realized Shortened Syndrome Rank per Block $S(\\theta) / N_{\\mathrm{blk}}$ (bits/block)")
    ax1.set_ylabel("Exact Fixed-Weight Probability Mass (log scale)")
    ax1.set_xlim(1.74, 3.06)
    ax1.set_ylim(1e-19, 3.0e4)
    ax1.set_yticks([1e-18, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0])
    ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=7.6, ncol=2)

    # Panel (b): Exact 3-Term Coupled Finite-Blocklength Certified-Deletion Threshold delta*(N_blk, eps_del)
    curves = j3["KT3"]["coupled_end_to_end_nblk_threshold_curves"]
    sec_styles = [
        ("eps_2_minus_40", COL_GREEN, "o", "$\\varepsilon_{\\mathrm{del}} = 2^{-40}$"),
        ("eps_2_minus_80", COL_TEAL, "s", "$\\varepsilon_{\\mathrm{del}} = 2^{-80}$"),
        ("eps_2_minus_128", COL_NAVY, "^", "$\\varepsilon_{\\mathrm{del}} = 2^{-128}$"),
    ]

    for key_s, col_s, mk_s, lbl_s in sec_styles:
        rows_s = curves[key_s]
        nbs = [r["n_blocks"] for r in rows_s]
        ax2.plot(
            nbs,
            [100.0 * r["delta_typical_sliced_coupled"] for r in rows_s],
            color=col_s,
            marker=mk_s,
            linewidth=2.1,
            label=f"Typicality-sliced shortened ({lbl_s})",
        )
        ax2.plot(
            nbs,
            [100.0 * r["delta_coarse_coupled"] for r in rows_s],
            color=col_s,
            linestyle="--",
            linewidth=1.5,
            alpha=0.78,
            label=f"Coarse full-syndrome ({lbl_s})",
        )

    d_asym_typ = 100.0 * j2["shortened_hamming_and_cauchy"]["r3_controls"]["delta_star_typical_shortened"]
    d_asym_crs = 100.0 * j2["shortened_hamming_and_cauchy"]["r3_controls"]["delta_star_coarse_2607_02989"]
    ax2.axhline(d_asym_typ, color=COL_GREEN, linestyle=":", linewidth=1.3)
    ax2.axhline(d_asym_crs, color=COL_CRIMSON, linestyle=":", linewidth=1.3)
    ax2.text(4600, d_asym_typ + 0.08, f"Asymptotic shortened limit ({d_asym_typ:.2f}%)", fontsize=8.0, color=COL_GREEN)
    ax2.text(4600, d_asym_crs + 0.08, f"Asymptotic coarse limit ({d_asym_crs:.2f}%)", fontsize=8.0, color=COL_CRIMSON)

    ax2.set_xscale("log", base=2)
    ax2.set_title("(b) Exact 3-Term Coupled Finite-Blocklength Thresholds ([7,4,3])")
    ax2.set_xlabel("Concatenated Hamming Block Count $N_{\\mathrm{blk}}$ ($L_{\\mathrm{out}} = 7 N_{\\mathrm{blk}}$ qubits)")
    ax2.set_ylabel("Certified End-to-End Error Threshold $\\delta^*(N_{\\mathrm{blk}}, \\varepsilon_{\\mathrm{del}})$ (%)")
    ax2.set_ylim(-0.18, 5.45)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6, ncol=2)

    out = FIG_DIR / "fig4_finite_blocklength_microcanonical_certdel.png"
    assert_zero_lab_tokens(fig, out.name)
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    j1 = json.loads((STREAM_DIR / "01_derive.json").read_text(encoding="utf-8"))
    j2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    j3 = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(seconds=60, label="ws06_04_figures_render"):
        f1 = make_fig1(j1, j2, j3)
        f2 = make_fig2(j2, j3)
        f3 = make_fig3(j1, j2)
        f4 = make_fig4(j2, j3)

    pngs = sorted(FIG_DIR.glob("*.png"))
    assert len(pngs) == 4, f"Expected strictly 4 PNG figures, found {len(pngs)}: {[p.name for p in pngs]}"
    print("[ws_06/04_figures] Rendered strictly 4 300-DPI publication figures:")
    for p in (f1, f2, f3, f4):
        print(f"  - {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
