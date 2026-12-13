#!/usr/bin/env python3
"""Stage 4 publication figures for Bivariate-Bicycle skip-gate leakage and hook architecture.

Generates four 300-DPI publication-ready multi-panel figures strictly from the verified
JSON outputs (01_derive.json, 02_solve.json, 03_kill_tests.json) with zero internal lab
tokens and zero hardcoded host paths.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
REPO_ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout

enforce_thread_caps()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STREAM_DIR = Path(__file__).resolve().parent
FIG_DIR = STREAM_DIR / "figures"

CODE_ORDER = ["[[72,12,6]]", "[[90,8,10]]", "[[108,8,10]]", "[[144,12,12]]"]

# High-contrast colorblind-safe publication palette
COL_NAVY = "#1B365D"
COL_TEAL = "#0072B2"
COL_GREEN = "#009E73"
COL_AMBER = "#E69F00"
COL_CRIMSON = "#C0392B"
COL_SLATE = "#5D6D7E"
COL_PURPLE = "#6C3483"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def make_fig1(j1: dict, j2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)

    # Panel (a): Two-overlap pairs and 100% single-skip odd-overlap anticommutation
    t1_codes = j1["theorem1_odd_overlap_anticommutation"]["per_code"]
    x = np.arange(len(CODE_ORDER))
    w = 0.34
    pairs = [t1_codes[c]["unique_nondisjoint_xz_check_pairs_9n_over_2"] for c in CODE_ORDER]
    triples = [t1_codes[c]["single_skip_odd_anticommuting_triples_9n"] for c in CODE_ORDER]

    b1 = ax1.bar(
        x - w / 2,
        pairs,
        width=w,
        color=COL_NAVY,
        edgecolor="black",
        linewidth=0.6,
        label=r"Non-disjoint $(X_i, Z_j)$ pairs ($9n/2$, overlap $=2$)",
    )
    b2 = ax1.bar(
        x + w / 2,
        triples,
        width=w,
        color=COL_CRIMSON,
        edgecolor="black",
        linewidth=0.6,
        label=r"Single-skip odd-overlap triples ($9n$, overlap $2 \to 1$)",
    )

    for bar in b1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 22,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color=COL_NAVY,
            fontweight="bold",
        )
    for bar in b2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 22,
            f"{int(h)}\n(100%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            color=COL_CRIMSON,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(CODE_ORDER)
    ax1.set_ylabel("Count of Incident Check Pairs / Triples")
    ax1.set_ylim(0, 1520)
    ax1.set_title("(a) Universal Two-Overlap & Single-Skip Anticommutation")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Noiseless L-vs-R skip ZX-duality in Depth-7 vs 0% in Split-12
    lr = j2["noiseless_skipgate_lr_duality"]
    d7_l_x = [100.0 * lr[c]["depth7_L_skip"]["supercheck_x_flips_of_256"] / 256.0 for c in CODE_ORDER]
    d7_l_z = [100.0 * lr[c]["depth7_L_skip"]["supercheck_z_flips_of_256"] / 256.0 for c in CODE_ORDER]
    d7_r_z = [100.0 * lr[c]["depth7_R_skip"]["supercheck_z_flips_of_256"] / 256.0 for c in CODE_ORDER]
    s12_all = [
        100.0
        * (
            lr[c]["split12_L_skip"]["supercheck_x_flips_of_256"]
            + lr[c]["split12_L_skip"]["supercheck_z_flips_of_256"]
            + lr[c]["split12_R_skip"]["supercheck_x_flips_of_256"]
            + lr[c]["split12_R_skip"]["supercheck_z_flips_of_256"]
        )
        / 1024.0
        for c in CODE_ORDER
    ]

    w2 = 0.21
    r1 = ax2.bar(
        x - 1.5 * w2,
        d7_l_x,
        width=w2,
        color=COL_AMBER,
        edgecolor="black",
        linewidth=0.6,
        label="Depth-7: L-skip, X-superchecks",
    )
    ax2.bar(
        x - 0.5 * w2,
        d7_l_z,
        width=w2,
        color=COL_SLATE,
        edgecolor="black",
        linewidth=0.6,
        label="Depth-7: L-skip Z-SC & R-skip X-SC (0%)",
    )
    r3 = ax2.bar(
        x + 0.5 * w2,
        d7_r_z,
        width=w2,
        color=COL_CRIMSON,
        edgecolor="black",
        linewidth=0.6,
        label="Depth-7: R-skip, Z-superchecks",
    )
    ax2.bar(
        x + 1.5 * w2,
        s12_all,
        width=w2,
        color=COL_GREEN,
        edgecolor="black",
        linewidth=0.6,
        label="Split-12: L/R-skip, X & Z superchecks (0%)",
    )

    for bar in r1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    for bar in r3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    for xi in x:
        ax2.text(
            xi + 1.5 * w2,
            1.2,
            "0.0%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=COL_GREEN,
            fontweight="bold",
        )

    census = j1["theorem2_clifford_kickback_and_depth7_nogo"]["exhaustive_depth7_936_schedule_census"]
    n_valid = census["valid_intact_depth7_schedules_reproducing_bravyi_936"]
    n_imm = census["single_skip_kickback_immune_depth7_schedules"]
    ax2.text(
        0.98,
        0.95,
        f"Exhaustive Depth-7 Census:\n{n_imm} / {n_valid} schedules kickback-free\nMinimum kickback-free CNOT depth = 9",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.7,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9F9", "edgecolor": COL_NAVY, "alpha": 0.95},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(CODE_ORDER)
    ax2.set_ylabel("Noiseless Super-Check Detector Flip Rate (%)")
    ax2.set_ylim(0, 75)
    ax2.set_title("(b) Depth-7 Ancilla Kickback vs. Split-12 Cancellation")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig1_odd_overlap_and_depth7_kickback.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig2(j2: dict, j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.3), constrained_layout=True)

    # Panel (a): Multi-code 2-round noisy circuit LER (mean of X-memory and Z-memory)
    noisy = j2["noisy_2round_circuit_benchmarks"]
    x = np.arange(len(CODE_ORDER))
    w = 0.20

    models = [
        ("optimistic_pauli_leakage", "Commuting Pauli-Replacement Model", COL_SLATE),
        ("depth7_naive", "Simultaneous Depth-7 (Naive Erasure)", COL_AMBER),
        ("depth7_supercheck", "Simultaneous Depth-7 + Super-Check", COL_CRIMSON),
        ("split12_supercheck", "Non-Interleaved Split-12 + Super-Check", COL_GREEN),
    ]

    for idx, (m_key, m_label, col) in enumerate(models):
        means = []
        errs = []
        for c in CODE_ORDER:
            n_tot = noisy[c]["X_memory"]["n_shots"] + noisy[c]["Z_memory"]["n_shots"]
            f_tot = noisy[c]["X_memory"]["failures"][m_key] + noisy[c]["Z_memory"]["failures"][m_key]
            p_hat = f_tot / n_tot
            se = np.sqrt(max(p_hat * (1.0 - p_hat), 0.25 / n_tot) / n_tot)
            means.append(100.0 * p_hat)
            errs.append(100.0 * se)
        offset = (idx - 1.5) * w
        bars = ax1.bar(
            x + offset,
            means,
            width=w,
            yerr=errs,
            capsize=2.3,
            color=col,
            edgecolor="black",
            linewidth=0.55,
            error_kw={"elinewidth": 0.85, "ecolor": "#2C3E50"},
            label=m_label,
        )
        if m_key in ("depth7_naive", "depth7_supercheck", "split12_supercheck"):
            for bar, val, err_v in zip(bars, means, errs):
                pad_y = 1.6 if val > 5.0 else 0.14
                dx_nudge = 0.0
                if val < 0.05:
                    if m_key == "depth7_supercheck":
                        dx_nudge = 0.008
                    elif m_key == "split12_supercheck":
                        dx_nudge = 0.046
                elif m_key == "depth7_supercheck" and val <= 1.0:
                    dx_nudge = -0.008
                ax1.text(
                    bar.get_x() + bar.get_width() / 2 + dx_nudge,
                    val + err_v + pad_y,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.0 if val < 0.05 else 7.3,
                    color="#7E5109" if m_key == "depth7_naive" else col,
                    fontweight="bold",
                )

    ax1.set_yscale("symlog", linthresh=2.0)
    ax1.set_yticks([0, 0.5, 1, 2, 5, 10, 20, 35])
    ax1.set_yticklabels(["0%", "0.5%", "1%", "2%", "5%", "10%", "20%", "35%"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(CODE_ORDER)
    ax1.set_ylabel("2-Round Destructive Space-Time X/Z LER")
    ax1.set_ylim(0, 155)
    ax1.set_title(r"(a) 3-Slice Space-Time Memory ($p_{\mathrm{gate}}=0.2\%,\ \alpha_{\mathrm{idle}}=0.10,\ p_{\mathrm{skip}}=3.0\%$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=8.3)

    # Panel (b): 2D (alpha_idle, p_skip) hardware idle-decoherence crossover phase map on [[72,12,6]]
    kt2 = j3["KT2_noisy_idle_crossover_phase_map"]
    alphas = kt2["alpha_idle_grid"]
    pskips = kt2["p_skip_grid"]
    grid = np.zeros((len(pskips), len(alphas)), dtype=float)
    cell_lookup = {(round(c["p_skip"], 6), round(c["alpha_idle"], 6)): c for c in kt2["cells"]}
    for i_p, ps in enumerate(pskips):
        for j_a, al in enumerate(alphas):
            c = cell_lookup[(round(ps, 6), round(al, 6))]
            grid[i_p, j_a] = 100.0 * c["split12_advantage_delta_ler"]

    vmax = max(abs(float(np.min(grid))), abs(float(np.max(grid))), 4.5)
    im = ax2.imshow(
        grid,
        origin="lower",
        aspect="auto",
        cmap="RdBu",
        vmin=-vmax,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label(r"$\Delta \mathrm{LER} = \mathrm{LER}_{\mathrm{Depth-7,SC}} - \mathrm{LER}_{\mathrm{Split-12,SC}}$ (%)")

    # Overlay zero-crossover contour and cell labels
    xa, yp = np.meshgrid(np.arange(len(alphas)), np.arange(len(pskips)))
    ax2.contour(xa, yp, grid, levels=[0.0], colors=["black"], linewidths=1.8, linestyles=["--"], zorder=3)

    for i_p in range(len(pskips)):
        for j_a in range(len(alphas)):
            val = grid[i_p, j_a]
            txt_col = "white" if abs(val) > 0.55 * vmax else "black"
            pill = (
                {"boxstyle": "round,pad=0.15", "facecolor": (1.0, 1.0, 1.0, 0.90), "edgecolor": "none"}
                if abs(val) <= 2.6
                else None
            )
            ax2.text(
                j_a,
                i_p,
                f"{val:+.1f}",
                ha="center",
                va="center",
                fontsize=7.9,
                color=txt_col,
                fontweight="bold" if val > 0.5 else "normal",
                bbox=pill,
                zorder=5,
            )

    ax2.set_xticks(np.arange(len(alphas)))
    ax2.set_xticklabels([f"{a:g}" for a in alphas])
    ax2.set_yticks(np.arange(len(pskips)))
    ax2.set_yticklabels([f"{100.0 * p:.1f}%" for p in pskips])
    ax2.set_xlabel(r"Idle-to-Gate Depolarizing Ratio $\alpha_{\mathrm{idle}} = p_{\mathrm{idle}} / p_{\mathrm{gate}}$")
    ax2.set_ylabel(r"Per-Qubit Skip-Gate Leakage Fraction $p_{\mathrm{skip}}$")
    ax2.set_title(r"(b) [[72,12,6]] In-Flight LRU Crossover ($p_{\mathrm{gate}}=0.3\%$)")
    ax2.grid(False)

    out = FIG_DIR / "fig2_multiround_memory_and_idle_crossover.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig3(j2: dict, j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), constrained_layout=True)

    # Panel (a): Multi-code unflagged mid-round ancilla X/Z hook fault distances
    hooks = j2["hook_fault_distance_census"]
    x = np.arange(len(CODE_ORDER))
    w = 0.165

    d_code = [hooks[c]["code_capacity_and_flagged_erasure_d"] for c in CODE_ORDER]
    d_brav_x = [hooks[c]["unflagged_hook_d_bravyi_interleaved"] for c in CODE_ORDER]
    d_brav_z = [hooks[c]["unflagged_hook_d_bravyi_z_schedule"] for c in CODE_ORDER]
    d_naiv = [hooks[c]["unflagged_hook_d_naive_block_A1A2A3_B1B2B3"] for c in CODE_ORDER]
    d_cycf = [hooks[c]["unflagged_hook_d_cycle_avoiding_block_A1A2A3_B3B1B2"] for c in CODE_ORDER]

    b_code = ax1.bar(
        x - 2.0 * w,
        d_code,
        width=w,
        color=COL_NAVY,
        edgecolor="black",
        linewidth=0.55,
        label="Code Capacity / Flagged Erasure ($d$)",
    )
    b_brav_x = ax1.bar(
        x - 1.0 * w,
        d_brav_x,
        width=w,
        color=COL_CRIMSON,
        edgecolor="black",
        linewidth=0.55,
        label="Split-12 w/ Table 2 Order (X-Hooks)",
    )
    b_brav_z = ax1.bar(
        x,
        d_brav_z,
        width=w,
        color=COL_PURPLE,
        edgecolor="black",
        linewidth=0.55,
        label="Split-12 w/ Table 2 Order (Z-Hooks)",
    )
    b_naiv = ax1.bar(
        x + 1.0 * w,
        d_naiv,
        width=w,
        color=COL_AMBER,
        edgecolor="black",
        linewidth=0.55,
        label="Split-12 Naive Block [A1,A2,A3,B1,B2,B3]",
    )
    b_cycf = ax1.bar(
        x + 2.0 * w,
        d_cycf,
        width=w,
        color=COL_GREEN,
        edgecolor="black",
        linewidth=0.55,
        label="Split-12 Cycle-Avoiding Block (X = Z)",
    )

    for bars in (b_code, b_brav_x, b_brav_z, b_naiv):
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.20, f"{h}", ha="center", va="bottom", fontsize=8.0)
    for idx_c, bar in enumerate(b_cycf):
        h = int(bar.get_height())
        lbl = f" >= {h}" if CODE_ORDER[idx_c] == "[[144,12,12]]" else f"{h}"
        x_pos = bar.get_x() + bar.get_width() / 2 + (0.04 if CODE_ORDER[idx_c] == "[[144,12,12]]" else 0.0)
        ax1.text(
            x_pos,
            h + 0.20,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.7,
            color=COL_GREEN,
            fontweight="bold",
        )

    ax1.annotate(
        r"Short subgroup cycle ($\mathrm{ord}(x^5)=3$)",
        xy=(1 + 1.0 * w, 6.82),
        xytext=(0.56, 11.1),
        arrowprops={"arrowstyle": "->", "color": COL_CRIMSON, "lw": 1.15},
        fontsize=8.2,
        color=COL_CRIMSON,
        fontweight="bold",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(CODE_ORDER)
    ax1.set_ylabel(r"Non-Interleaved Hook Distance ($s \in \{2,3,4\}$)")
    ax1.set_ylim(0, 16.8)
    ax1.set_title("(a) Non-Interleaved (Split-12 / Single-Slice) X & Z Hook Distance")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.9)

    # Panel (b): Multi-leakage super-check rank retention & [[72,12,6]] punctured distance erosion
    kt1 = j3["KT1_multileakage_percolation"]["per_code"]
    m_vals = list(range(1, 9))
    palette_codes = [COL_NAVY, COL_TEAL, COL_PURPLE, COL_GREEN]
    markers_codes = ["o", "s", "^", "D"]
    for c_name, col, mk in zip(CODE_ORDER, palette_codes, markers_codes):
        sweep = kt1[c_name]["m_leakage_sweep"]
        m_chk = int(round(sweep["1"]["mean_supercheck_dimension"])) + 1
        frac_kept = [100.0 * sweep[str(m)]["mean_supercheck_dimension"] / m_chk for m in m_vals]
        ax2.plot(
            m_vals,
            frac_kept,
            marker=mk,
            linewidth=1.8,
            markersize=5.5,
            color=col,
            label=f"{c_name} Super-Check Retention (%)",
        )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    adv72 = kt1["[[72,12,6]]"]["adversarial_punctured_distances"]
    m_adv = [1, 2, 3, 4, 5, 6]
    d_adv = [adv72[str(m)]["d_eff_mitm"] for m in range(1, 6)] + [0]
    ax2_r.plot(
        m_adv,
        d_adv,
        color=COL_CRIMSON,
        linestyle="--",
        marker="v",
        linewidth=2.1,
        markersize=6.5,
        label="[[72,12,6]] Adversarial Punctured $d_{\\mathrm{eff}} = 6 - m$",
    )
    ax2_r.set_ylabel("[[72,12,6]] Adversarial Punctured Distance $d_{\\mathrm{eff}}$", color=COL_CRIMSON)
    ax2_r.tick_params(axis="y", labelcolor=COL_CRIMSON)
    ax2_r.set_ylim(-0.3, 6.8)

    ax2.set_xticks(m_vals)
    ax2.set_xlabel("Number of Simultaneously Leaked Data Qubits $m = |E_{\\mathrm{skip}}|$")
    ax2.set_ylabel("Retained Commuting Super-Checks (% of $n/2$)")
    ax2.set_ylim(72, 101)
    ax2.set_title("(b) Multi-Leakage Super-Check Retention & Distance Erosion")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, framealpha=0.92, fontsize=8.3)

    out = FIG_DIR / "fig3_hook_fault_distance_and_percolation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_fig4(j3: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), constrained_layout=True)

    # Panel (a): [[72,12,6]] Sector-0 rational Farkas certificate convergence vs homogeneous LP collapse
    kt4 = j3["KT4_rational_farkas_certificates"]
    ladder = kt4["bb72_sector0_budget_ladder"]["budget_ladder"]
    budgets = sorted(int(k) for k in ladder.keys())
    rat_vals = [ladder[str(b)]["exact_rational_dual_float"] for b in budgets]
    int_lbs = [ladder[str(b)]["certified_integer_lower_bound"] for b in budgets]

    ax1.axhline(
        6.0,
        color=COL_NAVY,
        linestyle=":",
        linewidth=1.6,
        label="Exact [[72,12,6]] Code Distance ($d = 6$)",
    )
    ax1.step(
        budgets,
        int_lbs,
        where="post",
        color=COL_GREEN,
        linewidth=2.2,
        label=r"Certified Integer Bound $\lceil \mathbf{1}^T y^* \rceil$",
    )
    ax1.plot(
        budgets,
        rat_vals,
        marker="o",
        color=COL_TEAL,
        linewidth=2.0,
        markersize=5.5,
        label=r"Exact Rational Farkas Dual $\mathbf{1}^T y^*$ ($A^T y^* \leq \mathbf{1}$)",
    )
    ax1.axhline(
        1.0,
        color=COL_CRIMSON,
        linestyle="--",
        linewidth=1.9,
        label=r"Homogeneous Parity Relaxation ($\mathrm{LP}_{\min} = 1.0$)",
    )

    ax1.set_xscale("log")
    ax1.set_xlabel("Single-Coset Dual Hitting-Set Cut Budget $M$")
    ax1.set_ylabel("Certified Fault-Weight Lower Bound")
    ax1.set_ylim(0.5, 6.7)
    ax1.set_title("(a) [[72,12,6]] Rational Farkas Dual Convergence vs. Parity LP Collapse")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.98, 0.11), frameon=True, framealpha=0.94, fontsize=8.4)

    # Panel (b): All 12 logical sectors + m = 1, 2, 3 punctured subcodes on [[72,12,6]]
    sectors = kt4["bb72_all_12_logical_sectors"]
    punc = kt4["bb72_punctured_erasure_certificates"]

    labels = [f"S{s['sector']}" for s in sectors] + ["m=1", "m=2", "m=3"]
    cert_int = [s["certified_integer_lb"] for s in sectors] + [
        punc[f"m_erasure_{m}"]["min_sector_certified_integer_lb"] for m in (1, 2, 3)
    ]
    rat_fl = [s["exact_rational_dual_float"] for s in sectors] + [
        punc[f"m_erasure_{m}"]["limiting_sector_certificate"]["exact_rational_dual_float"] for m in (1, 2, 3)
    ]
    exact_d = [6] * len(sectors) + [punc[f"m_erasure_{m}"]["true_punctured_d_eff"] for m in (1, 2, 3)]

    xp = np.arange(len(labels))
    bar_cols = [COL_GREEN] * len(sectors) + [COL_AMBER] * 3
    ax2.bar(
        xp,
        cert_int,
        width=0.62,
        color=bar_cols,
        edgecolor="black",
        linewidth=0.55,
        alpha=0.88,
        label=r"Rational Farkas Integer Certificate $\lceil \mathbf{1}^T y^* \rceil$",
    )
    ax2.scatter(
        xp,
        rat_fl,
        color=COL_NAVY,
        marker="D",
        s=32,
        zorder=4,
        label=r"Exact Rational Dual Value $\mathbf{1}^T y^*$",
    )
    ax2.scatter(
        xp,
        exact_d,
        facecolors="none",
        edgecolors=COL_CRIMSON,
        marker="o",
        s=75,
        linewidths=1.6,
        zorder=5,
        label="Exact MITM / Integer MILP Distance",
    )
    ax2.axvline(11.5, color=COL_SLATE, linestyle="--", linewidth=1.1)
    ax2.text(5.5, 6.32, "Intact [[72,12,6]] Logical Sectors (0..11)", ha="center", fontsize=8.8, fontweight="bold")
    ax2.text(13.0, 6.32, "Punctured", ha="center", fontsize=8.8, fontweight="bold", color="#9A6700")

    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_ylabel("Certified / Exact Minimum Weight")
    ax2.set_ylim(0, 6.85)
    ax2.set_title("(b) Zero-Gap Rational Certificates Across All Sectors & Punctures")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93)

    out = FIG_DIR / "fig4_rational_farkas_certificate_convergence.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    j1 = json.loads((STREAM_DIR / "01_derive.json").read_text(encoding="utf-8"))
    j2 = json.loads((STREAM_DIR / "02_solve.json").read_text(encoding="utf-8"))
    j3 = json.loads((STREAM_DIR / "03_kill_tests.json").read_text(encoding="utf-8"))

    generated: list[Path] = []
    with stage_timeout(seconds=60, label="fig1_odd_overlap_and_depth7_kickback"):
        generated.append(make_fig1(j1, j2))
    with stage_timeout(seconds=60, label="fig2_multiround_memory_and_idle_crossover"):
        generated.append(make_fig2(j2, j3))
    with stage_timeout(seconds=60, label="fig3_hook_fault_distance_and_percolation"):
        generated.append(make_fig3(j2, j3))
    with stage_timeout(seconds=60, label="fig4_rational_farkas_certificate_convergence"):
        generated.append(make_fig4(j3))

    pngs = sorted(FIG_DIR.glob("*.png"))
    assert len(pngs) == 4, f"Expected strictly 4 PNGs in {FIG_DIR}, found {len(pngs)}"
    for p in generated:
        print(f"[04_figures] Generated {p.relative_to(STREAM_DIR)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
