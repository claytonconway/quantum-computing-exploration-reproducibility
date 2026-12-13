#!/usr/bin/env python3
"""Stage 4 Publication Figures (300 DPI) for WS-03."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "src" / "runtime_guard.py").is_file() else next((p for p in _HERE.parents if (p / "src" / "runtime_guard.py").is_file()), _HERE)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_guard import enforce_thread_caps, stage_timeout  # noqa: E402

enforce_thread_caps(max_threads=2)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def make_fig1(solve_data: dict, fig_dir: Path) -> None:
    """Fig 1: Bivariate GF vs. 55-digit Cauchy contour & HQC-128 multiplicity spectrum."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ladder = solve_data["bivariate_dual_solver"]["saddle_ladder"]
    s_vals = [r["s_thr"] for r in ladder]
    cop_ex = [r["coprime_log2_exact"] for r in ladder]
    cop_sp = [r["coprime_log2_saddlepoint_ub"] for r in ladder]
    ap3_ex = [r["ap3_log2_exact"] for r in ladder]
    ap3_sp = [r["ap3_log2_saddlepoint_ub"] for r in ladder]

    ax1.plot(s_vals, ap3_ex, "o-", color="#b91c1c", lw=2.0, label="AP-3Blk Exact GF & 55d Cauchy")
    ax1.plot(s_vals, ap3_sp, "o--", color="#ef4444", lw=1.5, label="AP-3Blk 2D Saddlepoint UB")
    ax1.plot(s_vals, cop_ex, "s-", color="#1d4ed8", lw=2.0, label="Coprime-7 Exact GF & 55d Cauchy")
    ax1.plot(s_vals, cop_sp, "s--", color="#60a5fa", lw=1.5, label="Coprime-7 2D Saddlepoint UB")
    ax1.set_xticks(s_vals)
    ax1.set_xlabel("3-Block Hit Threshold $s$")
    ax1.set_ylabel(r"$\log_2 \Pr[S_M \geq s]$ (bits)")
    ax1.set_title("(a) Dual-Solver Tail Parity & 2D Saddlepoint Slack ($n=36, W=5$)")
    ax1.annotate(
        f"Exact vs 55d Cauchy\nmax diff = {solve_data['bivariate_dual_solver']['max_contour_vs_fraction_diff']:.2e}",
        xy=(19, -7.30),
        xytext=(16.15, -7.2),
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f8fafc", "ec": "#94a3b8"},
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.0},
    )
    ax1.set_ylim(-13.6, 4.2)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True)

    # Panel (b): HQC-128 16-block slot multiplicity histogram for dispersed vs partial vs AP-locked
    n = 17669
    n2 = 384
    w = 66
    m_fail = 16
    rng = np.random.default_rng(20261208)
    e_disp = sorted(rng.choice(n, size=w, replace=False).tolist())
    e_ap = [b * n2 + st * 23 for b in range(m_fail) for st in range(4)] + [16 * n2 + 5, 17 * n2 + 5]
    e_half = e_ap[:32]
    avail = [i for i in range(n) if i not in set(e_half)]
    e_half = sorted(e_half + rng.choice(avail, size=w - len(e_half), replace=False).tolist())

    target_set = set(range(m_fail * n2))
    g_disp = [sum(1 for u in e_disp if (j + u) % n in target_set) for j in range(n)]
    g_half = [sum(1 for u in e_half if (j + u) % n in target_set) for j in range(n)]
    g_ap = [sum(1 for u in e_ap if (j + u) % n in target_set) for j in range(n)]

    bins = np.arange(0, 68, 2)
    ax2.hist(g_disp, bins=bins, histtype="step", lw=2.0, color="#1d4ed8", label=f"Dispersed ($G_{{\\max}}={max(g_disp)}$)")
    ax2.hist(g_half, bins=bins, histtype="step", lw=1.8, linestyle="--", color="#d97706", label=f"Partial-AP ($G_{{\\max}}={max(g_half)}$)")
    ax2.hist(g_ap, bins=bins, histtype="step", lw=2.0, color="#b91c1c", label=f"Locked-AP ($G_{{\\max}}={max(g_ap)}$)")
    ax2.set_yscale("log")
    ax2.set_xlabel(r"Input-Slot Multiplicity $G_j(M)$ over 16 Blocks")
    ax2.set_ylabel(r"Slot Count $n_\mu(M)$ (log scale)")
    ax2.set_title("(b) Schur-Convex Slot Multiplicity Broadening (HQC-128 Scale)")
    ax2.set_ylim(0.5, 20000)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_bivariate_gf_and_saddlepoint_slack.png")
    plt.close(fig)


def make_fig2(derive_data: dict, solve_data: dict, fig_dir: Path) -> None:
    """Fig 2: Exhaustive GF(2) rare-tail sign-reversal & bulk-median crossover."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    gf2 = solve_data["exhaustive_gf2_census"]
    rand_rows = gf2["random_32_keys"]
    ratios = [r["ratio_true_over_iid"] for r in rand_rows]
    ap6_ratio = gf2["ap6_tail"]["ratio_true_over_own_iid"]
    cop_ratio = gf2["coprime_tail"]["ratio_true_over_own_iid"]

    x_idx = np.arange(len(ratios))
    colors = ["#dc2626" if r > 1.0 else "#2563eb" for r in ratios]
    ax1.bar(x_idx, ratios, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.5)
    ax1.axhline(1.0, color="#0f172a", ls="--", lw=1.4, label=r"$i.i.d.$-Block Binomial Baseline (1.0x)")
    ax1.axhline(gf2["random_32_summary"]["mean_ratio"], color="#0d9488", ls="-.", lw=1.6,
                label=f"32-Key Random Mean Ratio ({gf2['random_32_summary']['mean_ratio']:.4f}x)")
    ax1.scatter([34.5], [ap6_ratio], color="#991b1b", s=85, zorder=5, marker="D",
                label=f"Block-Stride AP6 ({ap6_ratio:.2f}x own i.i.d.; 22.86x rand)")
    ax1.scatter([34.5], [cop_ratio], color="#d97706", s=70, zorder=5, marker="^",
                label=f"Coprime-7 Control ({cop_ratio:.2f}x own i.i.d.)")
    ax1.set_xticks([0, 7, 15, 23, 31, 34.5])
    ax1.set_xticklabels(["K1", "K8", "K16", "K24", "K32", "AP/Cop"])
    ax1.set_xlim(-0.8, 36.4)
    ax1.set_xlabel("Exhaustively Enumerated Weight-6 Key ($376,992$ vectors/key)")
    ax1.set_ylabel(r"True $\mathrm{GF}(2)$ DFR / Own $i.i.d.$ Binomial Ratio")
    ax1.set_title("(a) Random-Key Suppression (27/32 < 1) vs. Weak-Key Amplification")
    ax1.set_ylim(0, 5.8)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel (b): Exact B_tail(p) vs p crossover curve + exhaustive AP6 points
    p_grid = np.linspace(0.005, 0.85, 300)
    from math import comb
    b_tail = np.array([sum(comb(6, k) * (pv**k) * ((1 - pv) ** (6 - k)) for k in range(3, 7)) for pv in p_grid])
    ratio_curve = p_grid / b_tail
    p_cross = derive_data["theorem_2"]["binomial_median_crossovers"]["scaled_n6_m3"]["p_cross"]

    ax2.semilogy(p_grid, ratio_curve, "-", color="#1d4ed8", lw=2.2, label=r"Locked-Block Ratio $p_{\mathrm{blk}} / B_{\mathrm{tail}}(p_{\mathrm{blk}})$")
    ax2.axhline(1.0, color="#0f172a", ls="--", lw=1.2)
    ax2.axvline(p_cross, color="#7c3aed", ls=":", lw=1.6, label=f"Exact Crossover $p_{{\\mathrm{{cross}}}} = {p_cross:.4f}$")

    sweep = gf2["crossover_sweep"]
    ap_p = [r["ap6_p_blk"] for r in sweep]
    ap_rat = [r["ap6_ratio_true_over_iid"] for r in sweep]
    ax2.scatter(ap_p, ap_rat, color="#b91c1c", s=55, zorder=6, label="Exhaustive GF(2) AP6 Census ($W \\in \\{5,6\\}, \\tau \\in \\{3,4,5\\}$)")
    for row in sweep:
        if row["tau_blk_fail"] == 5 and row["W"] == 6:
            ax2.annotate(f"92.0x (W=6, $\\tau$=5)", xy=(row["ap6_p_blk"], row["ap6_ratio_true_over_iid"]),
                         xytext=(0.12, 70.0), fontsize=8.0, arrowprops={"arrowstyle": "->", "lw": 0.9})
        elif row["tau_blk_fail"] == 4 and row["W"] == 6:
            ax2.annotate(f"0.80x Bulk (W=6, $\\tau$=4)", xy=(row["ap6_p_blk"], row["ap6_ratio_true_over_iid"]),
                         xytext=(0.48, 1.8), fontsize=8.0, arrowprops={"arrowstyle": "->", "lw": 0.9})

    ax2.set_xlabel(r"Single-Block Failure Probability $p_{\mathrm{blk}}$")
    ax2.set_ylabel(r"Joint-to-$i.i.d.$ Ratio $\mathrm{DFR}_{\mathrm{joint}} / B_{\mathrm{tail}}(p_{\mathrm{blk}})$")
    ax2.set_title("(b) Rare-Tail Amplification vs. Bulk-Median Inversion")
    ax2.set_xlim(0.0, 0.85)
    ax2.set_ylim(0.5, 220.0)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_gf2_sign_reversal_and_bulk_crossover.png")
    plt.close(fig)


def make_fig3(derive_data: dict, solve_data: dict, fig_dir: Path) -> None:
    """Fig 3: Ideal-codimension KL divergence excess & omega convergence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    rows = solve_data["ideal_codimension_kl_suite"]["rows"]
    labels = [r["name"].replace("_noninv_", "\n").replace("_inv", "\ninv") for r in rows]
    x = np.arange(len(rows))
    w_bar = 0.36
    kl_inv = [r["kl_thm_deptR_bits"] for r in rows]
    kl_excess = [max(0.0, r["excess_fiber_entropy_bits"]) for r in rows]
    kl_exact = [r["kl_exact_bits"] for r in rows]

    ax1.bar(x - w_bar / 2, kl_inv, width=w_bar, color="#3b82f6", label=r"Bombar et al. Thm. 3.1 ($D_{\mathrm{inv}}$)")
    ax1.bar(x + w_bar / 2, kl_inv, width=w_bar, color="#93c5fd")
    ax1.bar(x + w_bar / 2, kl_excess, bottom=kl_inv, width=w_bar, color="#dc2626",
            label=r"Exact Kernel Fiber Entropy $H(R \mid tR)$")
    for idx, val in enumerate(kl_exact):
        ax1.text(idx + w_bar / 2, val + 0.12, f"d={rows[idx]['d_gcd']}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("KL Divergence $D(tR \\parallel I)$ (bits)")
    ax1.set_title("(a) Invertible Recovery vs. Ideal-Codimension Excess (0.0 Marginal Err)")
    ax1.set_ylim(0, 6.8)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): omega sweep for n=7 d_gcd=3 and n=11 d_gcd=1
    cases = derive_data["theorem_3"]["cases"]
    n7_cases = [c for c in cases if c["n"] == 7 and c["d_gcd"] == 3]
    n11_cases = [c for c in cases if c["n"] == 11 and c["d_gcd"] == 1]

    w7 = [c["omega"] for c in n7_cases]
    kl7 = [c["kl_direct_bits"] for c in n7_cases]
    inv7 = [c["kl_inv_formula_bits"] for c in n7_cases]
    lb7 = [c["lower_bound_bits"] for c in n7_cases]
    ub7 = [c["upper_bound_bits"] for c in n7_cases]

    w11 = [c["omega"] for c in n11_cases]
    kl11 = [c["kl_direct_bits"] for c in n11_cases]
    inv11 = [c["kl_inv_formula_bits"] for c in n11_cases]

    ax2.plot(w7, kl7, "o-", color="#b91c1c", lw=2.0, label=r"$n=7, d_{\gcd}=3$ Exact $D(tR \parallel I)$")
    ax2.fill_between(w7, lb7, ub7, color="#fca5a5", alpha=0.30, label=r"Theorem 3 Envelope ($n=7, d_{\gcd}=3$)")
    ax2.plot(w7, inv7, "o--", color="#64748b", lw=1.4, label=r"$n=7$ Thm. 3.1 $D_{\mathrm{inv}}$ ($d_{\gcd}=0$ form.)")
    ax2.plot(w11, kl11, "s-", color="#1d4ed8", lw=2.0, label=r"$n=11, d_{\gcd}=1$ Exact $D(tR \parallel I)$")
    ax2.plot(w11, inv11, "s--", color="#93c5fd", lw=1.4, label=r"$n=11$ Thm. 3.1 $D_{\mathrm{inv}}$ ($d_{\gcd}=0$ form.)")
    ax2.axhline(3.0, color="#991b1b", ls=":", lw=1.1)
    ax2.axhline(1.0, color="#1e40af", ls=":", lw=1.1)
    ax2.set_xlabel(r"Bernoulli Noise Bias Parameter $\omega$")
    ax2.set_ylabel("KL Divergence (bits)")
    ax2.set_title(r"(b) Convergence to Ideal Codimension $d_{\gcd}$ as $\omega \to \infty$")
    ax2.set_ylim(-0.1, 4.6)
    ax2.legend(loc="center right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ideal_codimension_kl_excess.png")
    plt.close(fig)


def make_fig4(solve_data: dict, kt_data: dict, fig_dir: Path) -> None:
    """Fig 4: HQC-128/192/256 2D saddlepoint separation & QROM FO / filter margins."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    lvls = solve_data["hqc_nist_round4_suite"]["levels"]
    names = ["HQC-128", "HQC-192", "HQC-256"]
    x = np.arange(len(names))
    w_bar = 0.24

    sp_disp = [lvls[n]["log2_sp_dispersed"] for n in names]
    sp_part = [lvls[n]["log2_sp_partial_ap"] for n in names]
    sp_lock = [lvls[n]["log2_sp_ap_locked"] for n in names]

    ax1.bar(x - w_bar, sp_disp, width=w_bar, color="#1d4ed8", label="Dispersed Key (2D Saddlepoint)")
    ax1.bar(x, sp_part, width=w_bar, color="#d97706", label="Partial-AP Key (2D Saddlepoint)")
    ax1.bar(x + w_bar, sp_lock, width=w_bar, color="#b91c1c", label="Locked-AP Weak Key (2D Saddlepoint)")
    for idx, n in enumerate(names):
        lbl_target = "NIST Target ($-\\lambda$ bits)" if idx == 0 else None
        ax1.axhline(-lvls[n]["security_bits"], xmin=idx / 3.0 + 0.04, xmax=(idx + 1) / 3.0 - 0.04,
                    color="#0f172a", ls="--", lw=1.3, label=lbl_target)
        if n == "HQC-192":
            ax1.text(idx + 0.06, -260, f"gap:\n+{lvls[n]['ap_vs_dispersed_log2_gap']:.1f}b",
                     ha="left", va="center", fontsize=8.0, color="#1e293b", fontweight="bold")
        else:
            ax1.text(idx, sp_disp[idx] - 22, f"gap:\n+{lvls[n]['ap_vs_dispersed_log2_gap']:.1f}b",
                     ha="center", va="top", fontsize=8.0, color="#1e293b", fontweight="bold")

    ax1.axhline(0.0, color="#475569", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names)
    ax1.set_ylabel(r"2D Saddlepoint Tail Bound $\log_2 \mathrm{UB}$ (bits)")
    ax1.set_title("(a) NIST Round-4 HQC 2D Saddlepoint Tail Separation")
    ax1.set_ylim(-505, 45)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel (b): QROM FO sqrt(delta) margins & KeyGen rejection filter rates
    meas = kt_data["kt4_weak_key_measures"]
    sqrt_iid = [-lvls[n]["qrom_fo_sqrt_delta_log2_iid"] for n in names]
    sqrt_lock = [-lvls[n]["qrom_fo_sqrt_delta_log2_locked"] for n in names]
    filt_bits = [-meas[n]["filter_combined_false_rejection_log2"] for n in names]

    ax2.bar(x - w_bar, sqrt_iid, width=w_bar, color="#0d9488", label=r"Avg-Key QROM $\sqrt{\delta_{\mathrm{ik}}}$ Margin ($-\log_2$)")
    ax2.bar(x, sqrt_lock, width=w_bar, color="#dc2626", label=r"Idealized Period-Locked Proxy $\sqrt{p_{\mathrm{blk}}}$ ($-\log_2$)")
    ax2.bar(x + w_bar, filt_bits, width=w_bar, color="#4f46e5", label=r"Two-Tier Filter False-Rej ($-\log_2$)")
    for idx, n in enumerate(names):
        ax2.text(idx - w_bar, sqrt_iid[idx] + 2.5, f"{sqrt_iid[idx]:.1f}b", ha="center", va="bottom", fontsize=7.8)
        ax2.text(idx, sqrt_lock[idx] + 2.5, f"{sqrt_lock[idx]:.1f}b", ha="center", va="bottom", fontsize=7.8)
        ax2.text(idx + w_bar, filt_bits[idx] + 2.5, f"{filt_bits[idx]:.1f}b", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylabel(r"Security Margin / Filter Rarity ($-\log_2$ bits)")
    ax2.set_title("(b) QROM FO Margins & $O(n(w+n_1))$ Filter Overhead")
    ax2.set_ylim(0, 152)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_hqc_suite_saddlepoint_and_qrom_filter.png")
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    stream_dir = Path(__file__).resolve().parent
    fig_dir = stream_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    derive_data = json.loads((stream_dir / "01_derive.json").read_text(encoding="utf-8"))
    solve_data = json.loads((stream_dir / "02_solve.json").read_text(encoding="utf-8"))
    kt_data = json.loads((stream_dir / "03_kill_tests.json").read_text(encoding="utf-8"))

    with stage_timeout(60, label="ws03_generate_figures"):
        make_fig1(solve_data, fig_dir)
        make_fig2(derive_data, solve_data, fig_dir)
        make_fig3(derive_data, solve_data, fig_dir)
        make_fig4(solve_data, kt_data, fig_dir)

    print(f"[04_figures] Generated 4 PNGs (300 DPI) in {time.perf_counter() - t0:.2f}s -> {fig_dir.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
