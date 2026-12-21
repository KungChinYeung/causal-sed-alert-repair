#!/usr/bin/env python3
"""Build all publication-grade vector PDF figures and verified LaTeX tables for the
Applied Acoustics full-length manuscript (papers/applied_acoustics_deployment_v1/).

Reads strictly from verified TRAIN-val / phase7c / aa_deployment_v1 CSV/JSON outputs
and sealed SPL v2 LaTeX tables (ZERO reads of step5_dev_locked / step6_test_locked).
All chart values are parsed directly from verified files (no unverified hardcoding).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path("/home/kungchinyeung/research/sed-alert-lab").resolve()
PAPER = ROOT / "papers/applied_acoustics_deployment_v1"
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"
for d in (FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

EXP_AA = ROOT / "experiments/aa_deployment_v1"
EXP_CODEX = EXP_AA / "codex_review_ablations"
EXP_V2 = ROOT / "experiments/spl_upgrade_v2"
EXP_7C = ROOT / "experiments/phase7c_extensions"
SPL_DATA = ROOT / "papers/ieee_spl_streaming_alert_v2/data"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#138D75"
C_ORANGE = "#D35400"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_GOLD = "#B7950B"
C_GRAY = "#566573"


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_supp_layerwise() -> dict[str, tuple[float, float, float, float, float]]:
    """Parse verified values from papers/ieee_spl_streaming_alert_v2/data/supp_tab_layerwise.tex."""
    out = {}
    for line in (SPL_DATA / "supp_tab_layerwise.tex").read_text(encoding="utf-8").splitlines():
        if "&" not in line:
            continue
        parts = [p.strip() for p in line.rstrip("\\").split("&")]
        if len(parts) < 9:
            continue
        label = re.sub(r"\\textbf\{([^}]*)\}", r"\1", parts[0])
        label = label.replace("\\texttt{", "").replace("}", "").replace("\\_", "_").replace("\\ ", " ")
        label = re.sub(r"\s+", " ", label).strip()
        wt = float(parts[1])
        strict = float(parts[3])
        excl1 = float(parts[4])
        unp = float(parts[5])
        epf = float(parts[6])
        out[label] = (wt, strict, excl1, unp, epf)
    return out


def parse_supp_4strat() -> list[tuple[str, float, float, float, float]]:
    """Parse locked TEST strict drift triplets (IF, II-Uncon, II-Repair) & delta from supp_tab_4strat_utility.tex."""
    rows = []
    for line in (SPL_DATA / "supp_tab_4strat_utility.tex").read_text(encoding="utf-8").splitlines():
        if "&" not in line or "\\midrule" in line or "\\bottomrule" in line:
            continue
        parts = [p.strip() for p in line.rstrip("\\").split("&")]
        if len(parts) < 10:
            continue
        label = re.sub(r"\\textbf\{([^}]*)\}", r"\1", parts[0]).replace("\\ ", " ")
        trip = [float(x) for x in parts[5].split("/")]  # IF / II-Uncon / II-Repair
        delta = float(parts[9])
        rows.append((label, trip[0], trip[2], trip[1], delta))  # (label, IF, II-Repair, II-Uncon, delta)
    return rows


# ==============================================================================
# FIGURE 1: Stateful Notifier N1, Exact-Comparison Illustrative Sim, 3-Stage Flow
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(8.0, 5.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], width_ratios=[1.02, 1.14], hspace=0.38, wspace=0.28)

    # Panel (a): Stateful Notifier N1 FSM
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.set_title("(a) Stateful notifier $\\mathcal{N}_1$ (per class $c$)", loc="left", pad=6)

    idle_box = FancyBboxPatch((0.25, 3.0), 3.35, 2.0, boxstyle="round,pad=0.14,rounding_size=0.22",
                              facecolor="#EBF5FB", edgecolor=C_NAVY, linewidth=1.4)
    occ_box = FancyBboxPatch((5.35, 2.95), 4.55, 2.1, boxstyle="round,pad=0.14,rounding_size=0.22",
                             facecolor="#FEF5E7", edgecolor=C_ORANGE, linewidth=1.4)
    ax.add_patch(idle_box)
    ax.add_patch(occ_box)

    ax.text(1.92, 4.35, "Idle ($o = 0$)", ha="center", va="center", fontweight="bold", fontsize=8.8, color=C_NAVY)
    ax.text(1.92, 3.62, "Ready to notify\n($\\beta$ unset)", ha="center", va="center", fontsize=7.6, color="#2C3E50")

    ax.text(7.62, 4.50, "Occupied ($o = 1$)", ha="center", va="center", fontweight="bold", fontsize=8.6, color=C_ORANGE)
    ax.text(7.62, 3.58, "Tracks $\\ell$ and low-run $\\beta$\n$p \\geq \\theta_c$: clear $\\beta$\n$p < \\theta_c$: set/hold $\\beta$",
            ha="center", va="center", fontsize=7.4, color="#4A235A")

    arr1 = FancyArrowPatch((3.72, 4.65), (5.22, 4.65), connectionstyle="arc3,rad=-0.22",
                           arrowstyle="-|>", mutation_scale=12, color=C_NAVY, linewidth=1.35)
    ax.add_patch(arr1)
    ax.text(4.50, 5.62, "$p_{t,c} \\geq \\theta_c$: emit alert\n$\\ell \\leftarrow a_t$, clear $\\beta$",
            ha="center", va="center", fontsize=7.4, color=C_NAVY, fontweight="bold")

    arr2 = FancyArrowPatch((5.22, 3.25), (3.72, 3.25), connectionstyle="arc3,rad=-0.22",
                           arrowstyle="-|>", mutation_scale=12, color=C_TEAL, linewidth=1.35)
    ax.add_patch(arr2)
    ax.text(4.55, 1.98, "Before scoring frame $t$:\n$\\beta$ set $\\wedge$ $a_t - \\ell \\geq T_{\\mathrm{ref}}$\n$\\wedge$ $a_t - \\beta \\geq T_{\\mathrm{rel}}$",
            ha="center", va="center", fontsize=7.3, color=C_TEAL, fontweight="bold")

    ax.text(5.0, 0.42, "Defaults: $T_{\\mathrm{ref}}=10\\,\\mathrm{s}$, $T_{\\mathrm{rel}}=1\\,\\mathrm{s}$\n(release & retrigger may share frame $t$).",
            ha="center", va="center", fontsize=7.2, style="italic", color=C_GRAY)

    # Panel (b): Illustrative 15 s simulation matching exact float64 C N1 decoder (no eps tolerance)
    ax2 = fig.add_subplot(gs[0, 1])
    t = np.arange(1, 376, dtype=np.float64) * 0.04  # exact 0.04 s .. 15.00 s availability times
    th = 0.54

    fp = (0.18
          + 0.66 * np.exp(-0.5 * ((t - 1.48) / 0.42) ** 2)
          + 0.44 * np.exp(-0.5 * ((t - 5.00) / 0.45) ** 2)
          + 0.32 * np.exp(-0.5 * ((t - 10.60) / 0.28) ** 2)
          + 0.32 * np.exp(-0.5 * ((t - 13.60) / 0.30) ** 2))
    q = fp.copy()
    q += -0.055 * np.exp(-0.5 * ((t - 1.12) / 0.14) ** 2)
    q += -0.150 * np.exp(-0.5 * ((t - 5.00) / 0.30) ** 2)
    q += +0.095 * np.exp(-0.5 * ((t - 10.60) / 0.20) ** 2)
    q += +0.105 * np.exp(-0.5 * ((t - 13.60) / 0.22) ** 2)

    def sim_n1_exact_c(p_arr, theta, t_arr, t_ref=10.0, t_rel=1.0):
        """Matches _n1_states_fast.c exact float64 comparison (no tolerance) & pre-scoring state."""
        occ = 0
        ell = 0.0
        has_beta = 0
        beta = 0.0
        alerts = []
        pre_states = np.zeros(len(p_arr), dtype=int)
        rel_times = []
        for idx, (pt, at) in enumerate(zip(p_arr, t_arr)):
            if occ and has_beta and (at - ell) >= t_ref and (at - beta) >= t_rel:
                occ = 0
                has_beta = 0
                rel_times.append(float(at))
            pre_states[idx] = occ
            if not occ:
                if pt >= theta:
                    alerts.append(float(at))
                    occ = 1
                    ell = float(at)
                    has_beta = 0
            else:
                if pt >= theta:
                    has_beta = 0
                elif not has_beta:
                    has_beta = 1
                    beta = float(at)
        return alerts, pre_states, rel_times

    fp_alerts, _, fp_rels = sim_n1_exact_c(fp, th, t)
    q_alerts, _, q_rels = sim_n1_exact_c(q, th, t)
    assert len(fp_alerts) == 1 and len(q_alerts) == 2, f"{fp_alerts} vs {q_alerts}"
    assert round((q_alerts[0] - fp_alerts[0]) / 0.04) == 1
    assert len(fp_rels) == 1 and len(q_rels) == 1 and q_rels[0] > fp_rels[0] + 0.5
    assert q_alerts[1] > q_rels[0] + 1.0

    ax2.axvspan(fp_alerts[0], fp_rels[0], color="#FEF5E7", alpha=0.85, zorder=0)
    ax2.axvspan(fp_rels[0], q_rels[0], color="#F5EEF8", alpha=0.85, zorder=0)
    ax2.axvline(fp_rels[0], color=C_TEAL, linestyle=":", linewidth=1.0, alpha=0.85)
    ax2.axvline(q_rels[0], color=C_PURPLE, linestyle=":", linewidth=1.0, alpha=0.85)
    ax2.axhline(th, color=C_GRAY, linestyle=":", linewidth=1.15)
    ax2.plot(t, fp, color=C_NAVY, linewidth=1.7, label="FP32 score $p_{t,c}$")
    ax2.plot(t, q, color=C_ORANGE, linewidth=1.45, linestyle="--", label="INT8 score $p'_{t,c}$")

    ax2.scatter(fp_alerts, [th] * len(fp_alerts), marker="^", s=40, color=C_NAVY, zorder=6, label="FP32 alert")
    ax2.scatter(q_alerts, [th] * len(q_alerts), marker="v", s=40, color=C_RED, zorder=6, label="INT8 alert")

    ax2.annotate("$+1$-hop\nshift", xy=(q_alerts[0], th + 0.025), xytext=(2.25, 0.80),
                 fontsize=7.0, fontweight="bold", color=C_BLUE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))
    ax2.annotate("Absorbed\n(occupied)", xy=(5.0, 0.47), xytext=(3.15, 0.06),
                 fontsize=7.0, fontweight="bold", color=C_TEAL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax2.annotate("Release-reset\n(clears $\\beta$)", xy=(10.60, 0.595), xytext=(8.65, 0.80),
                 fontsize=7.0, fontweight="bold", color=C_PURPLE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0))
    ax2.annotate("Idle-trigger\n(new alert)", xy=(q_alerts[1], th + 0.03), xytext=(13.45, 0.80),
                 fontsize=7.0, fontweight="bold", color=C_RED, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0))

    ax2.text(6.0, 0.96, f"FP32 occupied ({fp_alerts[0]:.2f}–{fp_rels[0]:.2f} s)", ha="center", fontsize=7.0, color=C_ORANGE, fontweight="bold")
    ax2.text(0.18, th + 0.03, "$\\theta_c$", fontsize=8.2, color=C_GRAY, fontweight="bold")
    ax2.set_xlim(0, 15.0)
    ax2.set_xticks([0, 3, 6, 9, 12, 15])
    ax2.set_ylim(0.02, 1.06)
    ax2.set_xlabel("Streaming time (s; 40 ms hops)")
    ax2.set_ylabel("Frame score")
    ax2.set_title("(b) Illustrative $\\mathcal{N}_1$ simulation ($T_{\\mathrm{ref}}=10\\,$s, $T_{\\mathrm{rel}}=1\\,$s)", loc="left", pad=6)
    ax2.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.94, fontsize=6.1, columnspacing=0.65, handlelength=1.3, borderpad=0.35)

    # Panel (c): 3-Stage Deployment Reliability Pipeline
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_xlim(0, 12.6)
    ax3.set_ylim(0, 2.8)
    ax3.axis("off")
    ax3.set_title("(c) Three-stage post-training reliability framework for frozen causal detectors", loc="left", pad=2)

    stages = [
        (0.15, "#EBF5FB", C_NAVY, "Stage 1: Budget Calibration",
         "Bounded-quota DP-P ($2q$) +\n5-fold source-group GCV-UCB\n$\\rightarrow$ FP32 anchor $\\mathbf{j}^{\\mathrm{ref}}$"),
        (4.45, "#F5EEF8", C_PURPLE, "Stage 2: Margin & INT8 Audit",
         "Layerwise INT8 + $2\\times 2$ Conv2d +\nSemi-analytical margin-to-drift\n($\\hat{\\sigma}_{\\mathrm{loc}}, \\tilde{\\rho}_c \\rightarrow$ flips & proxy)"),
        (8.75, "#E8F8F5", C_TEAL, "Stage 3: Anchored Repair",
         "Logit-$L_1$ / Sens-Logit-$L_1$ exact DP\nRestores cal.-set feasibility (100%),\ncurbs drift; 0 newly silenced classes"),
    ]
    for x, fc, ec, title, body in stages:
        box = FancyBboxPatch((x, 0.30), 3.70, 2.15, boxstyle="round,pad=0.10,rounding_size=0.18",
                             facecolor=fc, edgecolor=ec, linewidth=1.4)
        ax3.add_patch(box)
        ax3.text(x + 1.85, 2.08, title, ha="center", va="center", fontweight="bold", fontsize=7.8, color=ec)
        ax3.text(x + 1.85, 1.08, body, ha="center", va="center", fontsize=7.3, color="#212F3C", linespacing=1.32)

    for x_start in (3.97, 8.27):
        arr = FancyArrowPatch((x_start, 1.38), (x_start + 0.36, 1.38), arrowstyle="-|>",
                              mutation_scale=13, color=C_GRAY, linewidth=1.6)
        ax3.add_patch(arr)

    fig.savefig(FIG_DIR / "fig1_notifier_workflow.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIGURE 2: Unified Safe-Endpoint B1 Calibration Benchmark (Zero Fallbacks)
# ==============================================================================
def make_fig2():
    b1_folds = read_csv(EXP_CODEX / "b1_clean_per_fold.csv")
    b1_sum = read_csv(EXP_CODEX / "b1_clean_summary.csv")
    budgets = [10, 15, 20, 30, 45, 60]

    def get_over_curve(arch, method):
        vals = []
        for B in budgets:
            sub = [int(r["over"]) for r in b1_folds if r["arch"] == arch and r["method"] == method and int(r["B"]) == B]
            vals.append(100.0 * float(np.mean(sub)))
        return vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.65), gridspec_kw={"wspace": 0.28})

    # Panel (a): Exceedance vs target budget B under unified safe-endpoint DP-P (2q)
    ax1.plot(budgets, get_over_curve("CausalGRU", "Nominal"), "-o", color=C_RED, lw=1.6, ms=4.5, label="Nominal (GRU)")
    ax1.plot(budgets, get_over_curve("CausalCRNN", "Nominal"), "--s", color=C_ORANGE, lw=1.6, ms=4.5, label="Nominal (CRNN)")
    ax1.plot(budgets, get_over_curve("CausalCRNN", "Fixed_0.65B"), "--^", color=C_PURPLE, lw=1.4, ms=4.5, label="Fixed $0.65B$ (CRNN)")
    ax1.plot(budgets, get_over_curve("CausalCRNN", "SafeCRC-3B_70_30"), "--d", color=C_GOLD, lw=1.5, ms=4.5, label="SafeCRC-$3B$ 70/30 (CRNN)")
    ax1.plot(budgets, get_over_curve("CausalGRU", "GCV-UCB95"), "-v", color=C_TEAL, lw=1.9, ms=5.2, label="GCV-UCB95 (GRU)")
    ax1.plot(budgets, get_over_curve("CausalCRNN", "GCV-UCB95"), "--P", color=C_BLUE, lw=1.9, ms=5.5, label="GCV-UCB95 (CRNN)")

    ax1.set_xticks(budgets)
    ax1.set_ylim(-4, 108)
    ax1.set_xlabel("Target false-alarm budget $B$ (FA/h)")
    ax1.set_ylabel("Observed exceedance (%)")
    ax1.set_title("(a) Exceedance vs. $B$ (unified safe DP)", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.8, frameon=True, framealpha=0.94)

    # Panel (b): Recall vs Exceedance frontier across all 6 budgets (unified safe-endpoint)
    all_b = [r for r in b1_sum if r["subset"] == "All_B10_60"]
    plot_methods = [
        ("Nominal", "Nominal ($1.00B$)", "o", C_RED),
        ("Fixed_0.75B", "Fixed $0.75B$", "s", C_ORANGE),
        ("Fixed_0.65B", "Fixed $0.65B$", "^", C_PURPLE),
        ("Fixed_0.55B", "Fixed $0.55B$", "v", "#8E44AD"),
        ("SafeCRC-3B_70_30", "SafeCRC-$3B$ (70/30)", "D", C_GOLD),
        ("SafeHoldout-UCB95-Refit_70_30", "SafeHoldout Refit", "X", C_GRAY),
        ("GCV-UCB90", "GCV-UCB90", "P", C_BLUE),
        ("GCV-UCB95", "GCV-UCB95 (ours)", "*", C_TEAL),
    ]

    for arch in ("CausalCRNN", "CausalGRU"):
        for mkey, mlab, mk, col in plot_methods:
            hit = [r for r in all_b if r["arch"] == arch and r["method"] == mkey]
            if not hit:
                continue
            ov = float(hit[0]["over_pct"])
            r1 = float(hit[0]["R1_pct"])
            ms = 9.5 if mkey == "GCV-UCB95" else 5.8
            ax2.scatter([ov], [r1], marker=mk, color=col, s=ms ** 2, zorder=4,
                        edgecolors="black" if mkey == "GCV-UCB95" else "none", linewidths=0.7,
                        label=mlab if arch == "CausalCRNN" else None)

    gcv_crnn = [r for r in all_b if r["arch"] == "CausalCRNN" and r["method"] == "GCV-UCB95"][0]
    ref_crnn = [r for r in all_b if r["arch"] == "CausalCRNN" and r["method"] == "SafeHoldout-UCB95-Refit_70_30"][0]
    gcv_gru = [r for r in all_b if r["arch"] == "CausalGRU" and r["method"] == "GCV-UCB95"][0]
    ref_gru = [r for r in all_b if r["arch"] == "CausalGRU" and r["method"] == "SafeHoldout-UCB95-Refit_70_30"][0]
    dr_gru = float(ref_gru["R1_pct"]) - float(gcv_gru["R1_pct"])
    dr_crnn = float(ref_crnn["R1_pct"]) - float(gcv_crnn["R1_pct"])

    ax2.text(56, 25.5, "CausalCRNN (6 models)", fontsize=7.6, fontweight="bold", color=C_NAVY, ha="center")
    ax2.text(68, 12.2, "CausalGRU (12 models)", fontsize=7.6, fontweight="bold", color=C_GRAY, ha="center")
    ax2.annotate("GCV-UCB95\n(favorable trade-off)", xy=(float(gcv_crnn["over_pct"]), float(gcv_crnn["R1_pct"])), xytext=(28, 17.5),
                 fontsize=7.0, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax2.annotate(f"SafeHoldout Refit:\n${dr_gru:.1f}$ to ${dr_crnn:.1f}$ pp",
                 xy=(float(ref_crnn["over_pct"]), float(ref_crnn["R1_pct"])), xytext=(22, 15.1),
                 fontsize=6.6, color=C_GRAY, va="bottom",
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.9))

    ax2.set_xlim(-3, 98)
    ax2.set_ylim(6.5, 26.8)
    ax2.set_xlabel("Pooled exceedance across $B \\in \\{10,15,20,30,45,60\\}$ (%)")
    ax2.set_ylabel("Mean timely recall $R@1\\,\\mathrm{s}$ (%)")
    ax2.set_title("(b) Recall–exceedance frontier (zero fallback)", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.7, frameon=True, framealpha=0.94)

    fig.savefig(FIG_DIR / "fig2_budget_conformal.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIGURE 3: Layerwise INT8 Sensitivity (parsed from sealed tex) & Full 2x2 Conv2d
# ==============================================================================
def make_fig3():
    lw = parse_supp_layerwise()
    p9 = json.loads((EXP_V2 / "step9_conv_intervention/p9_conv2d_intervention_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw={"width_ratios": [1.32, 1.18], "wspace": 0.28})

    sel_lw = [
        ("GRU Dyn. proj_head", "GRU\nD.pr+hd"),
        ("GRU Dyn. gru_body", "GRU\nD.body"),
        ("GRU Dyn. full", "GRU\nD.full"),
        ("GRU S64-Pct head_only", "GRU\nS.head"),
        ("GRU S64-Pct full", "GRU\nS.full"),
        ("CRNN Dyn. gru_only", "CRNN\nD.gru"),
        ("CRNN Dyn. no_head", "CRNN\nD.nohd"),
        ("CRNN S64-Pct full", "CRNN\nS.full"),
    ]
    items = []
    for key, short_lbl in sel_lw:
        wt, st, ex1, unp, epf = lw[key]
        items.append((f"{short_lbl}\n({wt:.1f}%)", st, ex1, unp, epf))

    x = np.arange(len(items))
    w = 0.20
    ax1.bar(x - 1.5 * w, [v[1] for v in items], w, color=C_NAVY, label="Strict drift")
    ax1.bar(x - 0.5 * w, [v[2] for v in items], w, color=C_BLUE, label="Excl. $\\pm 1$-hop")
    ax1.bar(x + 0.5 * w, [v[3] for v in items], w, color=C_ORANGE, label="Unpaired (>1 s)")
    ax1.bar(x + 1.5 * w, [v[4] for v in items], w, color=C_TEAL, label="EpFlip")

    for i, v in enumerate(items):
        ax1.text(i - 1.5 * w, v[1] + 1.8, f"{v[1]:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)

    crnn_ratio = lw["CRNN Dyn. no_head"][1] / lw["CRNN Dyn. gru_only"][1]
    head_ratio_pct = 100.0 * lw["GRU S64-Pct head_only"][1] / lw["GRU S64-Pct full"][1]
    ax1.annotate(f"{crnn_ratio:.1f}$\\times$\nratio", xy=(5.85, lw["CRNN Dyn. no_head"][1] - 0.6), xytext=(5.05, 41.0),
                 fontsize=7.0, fontweight="bold", color=C_RED, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.15))
    ax1.annotate(f"{head_ratio_pct:.0f}% ratio\nvs. S.full", xy=(3 - 1.5 * w, lw["GRU S64-Pct head_only"][1] + 7.7), xytext=(1.95, 81.0),
                 fontsize=6.8, fontweight="bold", color=C_PURPLE, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels([v[0] for v in items], fontsize=6.4)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Notification drift / flip rate (%)")
    ax1.set_title("(a) Selected layerwise INT8 scopes (TRAIN-val)", loc="left")
    ax1.legend(loc="upper left", fontsize=6.6, ncol=2, frameon=True, framealpha=0.94)

    # Panel (b): FULL 6-condition 2x2 Conv2d intervention + FP32-W control + ORT 1.31 ref
    c9 = [
        ("W:FP32\nA:Dyn", p9["w_fp32_a_dyn"]),
        ("W:PerCh\nA:FP32", p9["w_channel_a_fp32"]),
        ("W:PerCh\nA:Dyn", p9["w_channel_a_dyn"]),
        ("W:PerTen\nA:FP32", p9["w_tensor_a_fp32"]),
        ("W:PerTen\nA:Dyn", p9["w_tensor_a_dyn"]),
        ("ORT 1.31\nConvInt", p9["ort_dyn_conv_only"]),
    ]
    x2 = np.arange(len(c9))
    w2 = 0.25
    ax2.bar(x2 - w2, [d["strict_drift_pct"] for _, d in c9], w2, color=C_NAVY, label="Strict")
    ax2.bar(x2, [d["excl1_drift_pct"] for _, d in c9], w2, color=C_BLUE, label="Excl. $\\pm 1$-hop")
    ax2.bar(x2 + w2, [d["unpaired_pct"] for _, d in c9], w2, color=C_ORANGE, label="Unpaired")

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    sqnrs = [d["sqnr_db"] for _, d in c9]
    ax2_r.plot(x2, sqnrs, "-o", color=C_RED, lw=1.6, ms=5.0, label="Logit SQNR (dB)")
    for i, sq in enumerate(sqnrs):
        y_off = 2.6 if i not in (3, 4, 5) else 2.2
        ax2_r.text(i, sq + y_off, f"{sq:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_RED)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([n for n, _ in c9], fontsize=6.2)
    ax2.set_ylim(0, 96)
    ax2_r.set_ylim(18, 72)
    ax2.set_ylabel("Drift (%)")
    ax2_r.set_ylabel("Logit SQNR (dB)", color=C_RED)
    ax2_r.tick_params(axis="y", colors=C_RED)
    ax2.set_title("(b) Complete $2\\times 2$ Conv2d intervention + controls", loc="left")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.5, frameon=True, framealpha=0.94)

    fig.savefig(FIG_DIR / "fig3_layerwise_conv_intervention.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIGURE 4: Semi-Analytical Logit-Margin-to-Drift Validation (Pearson r^2 & LOMO/LOSO)
# ==============================================================================
def make_fig4():
    pairs = read_csv(EXP_AA / "exp_a_margin_drift/exp_a_per_pair.csv")
    bins = read_csv(EXP_AA / "exp_a_margin_drift/exp_a_margin_bins.csv")
    aud = json.loads((EXP_CODEX / "codex_ablations_report.json").read_text())["exp_a_oof_audit"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(8.6, 3.1), gridspec_kw={"wspace": 0.36})

    gru_p = [r for r in pairs if r["arch"] == "CausalGRU"]
    crnn_p = [r for r in pairs if r["arch"] == "CausalCRNN" and r["mode"] != "step9"]
    s9_p = [r for r in pairs if r["mode"] == "step9"]

    for sub, col, mk, lab in (
        (gru_p, C_BLUE, "o", "GRU (120 pairs)"),
        (crnn_p, C_ORANGE, "s", "CRNN ORT (48 pairs)"),
        (s9_p, C_TEAL, "^", "Conv2d $2\\times 2$ (30)"),
    ):
        emp = [float(r["emp_flips"]) for r in sub]
        m3 = [float(r["pred_m3_local"]) for r in sub]
        ax1.scatter(emp, m3, s=16, alpha=0.78, color=col, marker=mk, label=lab, edgecolors="none")

    lo, hi = 250, 12000
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7, label="$y = x$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Empirical frame flips $N_{\\mathrm{flip}}$")
    ax1.set_ylabel("Analytical M3 estimate $\\widehat{N}_{\\mathrm{flip}}$")
    ax1.set_title("(a) Frame flips (198 pairs)", loc="left")
    m3a = aud["frame_flips"]["M3"]
    m4a = aud["frame_flips"]["M4"]
    ax1.text(0.04, 0.95,
             f"M3: $r^2={m3a['r2_pearson']:.3f}$, $R^2_{{\\mathrm{{pred}}}}={m3a['R2_pred']:.3f}$\n"
             f"M4: $R^2_{{\\mathrm{{pred}}}}={m4a['R2_pred']:.3f}$, APE={m4a['med_ape_pct']:.1f}%",
             transform=ax1.transAxes, va="top", fontsize=6.2,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.94))
    ax1.legend(loc="lower right", fontsize=6.3, frameon=True, framealpha=0.92)

    canon = [
        ("CausalCRNN|dyn_step|gru_only", "CRNN Dyn. GRU only", C_TEAL, "o"),
        ("CausalCRNN|step9|w_channel_a_dyn", "CRNN Per-Ch Conv2d", C_BLUE, "^"),
        ("CausalCRNN|dyn_step|full", "CRNN Dyn. full", C_ORANGE, "s"),
        ("CausalCRNN|s64_pct|full", "CRNN S64 full", C_RED, "D"),
    ]
    x_centers = [0.005, 0.015, 0.035, 0.075, 0.15, 0.35, 0.75]
    for skey, lab, col, mk in canon:
        sub = [b for b in bins if b["scope_key"] == skey and b["bin_hi"] != "inf" and float(b["bin_lo"]) < 1.0]
        emp_r = [float(b["emp_rate_pct"]) for b in sub]
        m3_r = [float(b["pred_m3_rate_pct"]) for b in sub]
        xs = x_centers[:len(emp_r)]
        ax2.plot(xs, m3_r, "-", color=col, lw=1.4, alpha=0.9)
        ax2.scatter(xs, emp_r, color=col, marker=mk, s=22, label=lab, zorder=4)

    ax2.set_xscale("log")
    ax2.set_xlim(0.0035, 1.15)
    ax2.set_ylim(-2, 68)
    ax2.set_xlabel("Logit margin $|z_{t,c} - \\tau_c|$")
    ax2.set_ylabel("Frame flip rate (%)")
    ax2.set_title("(b) Margin-bin flip rates", loc="left")
    ax2.legend(loc="upper right", fontsize=6.3, frameon=True, framealpha=0.94)

    for sub, col, mk, lab in (
        (gru_p, C_BLUE, "o", "GRU"),
        (crnn_p, C_ORANGE, "s", "CRNN ORT"),
        (s9_p, C_TEAL, "^", "CRNN Conv2d"),
    ):
        ip = [100.0 * float(r["pred_m3_idle"]) / max(float(r["N_FF"]), 1.0) for r in sub]
        ex1 = [float(r["excl1_pct"]) for r in sub]
        ax3.scatter(ip, ex1, s=16, alpha=0.78, color=col, marker=mk, label=lab, edgecolors="none")

    all_ip = np.array([100.0 * float(r["pred_m3_idle"]) / max(float(r["N_FF"]), 1.0) for r in pairs])
    all_ex1 = np.array([float(r["excl1_pct"]) for r in pairs])
    coef = np.polyfit(all_ip, all_ex1, 1)
    xfit = np.linspace(0, max(all_ip) * 1.02, 50)
    ax3.plot(xfit, coef[0] * xfit + coef[1], "k--", lw=1.1, alpha=0.8, label="In-sample OLS")

    ip_a = aud["idle_pressure_to_excl1"]
    rho_ip = aud["spearman_avg_rank"]["idle_pressure_to_excl1"]
    ax3.text(0.04, 0.95,
             f"Pearson $r^2={ip_a['raw_r2_pearson']:.3f}$, $\\rho={rho_ip:.3f}$\n"
             f"LOMO $R^2_{{\\mathrm{{pred}}}}={ip_a['lomo_18fold_R2_pred']:.3f}$ (MAE {ip_a['lomo_18fold_mae_pp']:.1f} pp)\n"
             f"LOSO $R^2_{{\\mathrm{{pred}}}}={ip_a['loso_23fold_R2_pred']:.3f}$ (proxy only)",
             transform=ax3.transAxes, va="top", fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.94))
    ax3.set_xlabel("Idle flip pressure $100\\,\\widehat{N}_{\\mathrm{flip}}^{\\mathrm{idle}}/N_{\\mathrm{ref}}$")
    ax3.set_ylabel("Empirical Excl. $\\pm 1$-hop drift (%)")
    ax3.set_title("(c) Idle proxy vs. alert drift", loc="left")
    ax3.legend(loc="lower right", fontsize=6.1, frameon=True, framealpha=0.92)

    fig.savefig(FIG_DIR / "fig4_margin_drift_validation.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIGURE 5: Locked TEST Repair (parsed from sealed tex) & Joint Loop Geometry
# ==============================================================================
def make_fig5():
    b2 = read_csv(EXP_AA / "exp_b2_logit_repair/exp_b2_summary.csv")
    parsed_test = parse_supp_4strat()
    short_names = [
        "GRU\nD.pr+hd", "GRU\nD.body", "GRU\nD.full", "GRU\nS.body", "GRU\nS.full",
        "CRNN\nD.gru", "CRNN\nD.full", "CRNN\nS.C+G", "CRNN\nS.full",
    ]
    assert len(parsed_test) == len(short_names)
    test_rows = [(sn, r[1], r[2], r[3], r[4]) for sn, r in zip(short_names, parsed_test)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.55), gridspec_kw={"width_ratios": [1.34, 1.0], "wspace": 0.28})

    x = np.arange(len(test_rows))
    w = 0.26
    s10 = json.loads((EXP_V2 / "step10_if_violation_audit/summary.json").read_text())
    n_tot_if = int(s10["n_total"])
    n_inf_if = n_tot_if - int(s10["counts"]["feasible"])
    ax1.bar(x - w, [r[1] for r in test_rows], w, color=C_GRAY, alpha=0.8, label=f"IF (cal. infeas. {n_inf_if}/{n_tot_if})")
    ax1.bar(x, [r[2] for r in test_rows], w, color=C_TEAL, label="II-Repair (Prob-$L_1$)")
    ax1.bar(x + w, [r[3] for r in test_rows], w, color=C_RED, alpha=0.85, label="II-Uncon (recal.)")

    for i, r in enumerate(test_rows):
        ax1.text(i, r[3] + 2.2, f"{r[4]:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels([r[0] for r in test_rows], fontsize=6.2)
    ax1.set_ylim(0, 136)
    ax1.set_ylabel("Locked TEST strict drift (%)")
    ax1.set_title("(a) Locked TEST: Prob-$L_1$ vs. II-Uncon ($\\Delta$ pp)", loc="left")
    ax1.legend(loc="upper center", ncol=3, fontsize=6.2, frameon=True, framealpha=0.94, handlelength=1.1, columnspacing=0.65)

    sel_scopes = [
        ("CausalCRNN", "dyn_step", "gru_only", "CRNN\nD.gru"),
        ("CausalCRNN", "dyn_step", "full", "CRNN\nD.full"),
        ("CausalCRNN", "s64_pct", "no_head", "CRNN\nS.nohd"),
        ("CausalCRNN", "s64_pct", "full", "CRNN\nS.full"),
        ("CausalGRU", "dyn", "gru_body", "GRU\nD.body"),
        ("CausalGRU", "dyn", "full", "GRU\nD.full"),
    ]
    strats = [
        ("II_Uncon", "II-Uncon", C_RED),
        ("II_Repair_ProbL1", "Prob-$L_1$", C_ORANGE),
        ("II_Repair_LogitL1", "Logit-$L_1$", C_BLUE),
        ("II_Repair_SensLogitL1", "Sens-Logit-$L_1$", C_TEAL),
    ]
    x2 = np.arange(len(sel_scopes))
    w2 = 0.20
    for si, (sk, slab, col) in enumerate(strats):
        ov_vals = []
        for arch, mode, sc, _ in sel_scopes:
            if_row = [r for r in b2 if r["regime"] == "UCB95_B30" and r["arch"] == arch and r["mode"] == mode and r["scope"] == sc and r["strategy"] == "IF"][0]
            st_row = [r for r in b2 if r["regime"] == "UCB95_B30" and r["arch"] == arch and r["mode"] == mode and r["scope"] == sc and r["strategy"] == sk][0]
            ov_vals.append(float(st_row["Strict_pct"]) - float(if_row["Strict_pct"]))
        ax2.bar(x2 + (si - 1.5) * w2, ov_vals, w2, color=col, label=slab)

    ax2.axhline(0.0, color="black", lw=0.8)
    # Compute CRNN Dyn. gru_only excess drift reduction dynamically from raw D_id counts in exp_b2_per_fold.csv
    b2_pf = read_csv(EXP_AA / "exp_b2_logit_repair/exp_b2_per_fold.csv")
    def _b2_raw(sk):
        sub = [r for r in b2_pf if r["regime"] == "UCB95_B30" and r["arch"] == "CausalCRNN"
               and r["mode"] == "dyn_step" and r["scope"] == "gru_only" and r["strategy"] == sk]
        d_tot = sum(int(r["D_id"]) for r in sub)
        n_tot = sum(int(r["N_FF"]) for r in sub)
        return d_tot, 100.0 * d_tot / max(n_tot, 1)
    d_if, st_if = _b2_raw("IF")
    d_pr, st_pr = _b2_raw("II_Repair_ProbL1")
    d_se, st_se = _b2_raw("II_Repair_SensLogitL1")
    ov_prob = st_pr - st_if
    ov_sens = st_se - st_if
    red_pct = 100.0 * (d_pr - d_se) / (d_pr - d_if)
    # Place callout cleanly in open whitespace above bars 2-4 with zero overlap on CRNN D.full red bar (x=0.70)
    ax2.annotate(f"$-{red_pct:.1f}$% excess\n($+{ov_prob:.2f}\\to+{ov_sens:.2f}$ pp)",
                 xy=(0.30, ov_sens + 0.15), xytext=(2.85, 19.3),
                 fontsize=6.3, fontweight="bold", color=C_TEAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, lw=0.8, alpha=0.96),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0, connectionstyle="arc3,rad=-0.28"))
    ax2.set_xticks(x2)
    ax2.set_xticklabels([s[3] for s in sel_scopes], fontsize=6.7)
    ax2.set_ylim(-1.2, 27.8)
    ax2.set_ylabel("Strict drift overhead vs. IF (pp)")
    ax2.set_title("(b) Joint GCV-UCB95 overhead (6 of 8 scopes)", loc="left")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True, framealpha=0.94, handlelength=1.1, columnspacing=0.7)

    fig.savefig(FIG_DIR / "fig5_repair_and_joint_loop.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# FIGURE 6: Real-Time 40 ms Callback Loop (single FP32 GRU) & Domestic SNR
# ==============================================================================
def make_fig6():
    exp4 = read_csv(EXP_7C / "exp4_realtime_loop/exp4_summary.csv")
    exp2b = read_csv(EXP_7C / "exp2_resample_snr/exp2b_snr_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25), gridspec_kw={"wspace": 0.34})

    labels = ["16 kHz\nNo Cont.", "48 kHz\nNo Cont.", "16 kHz\n70% Cont.", "48 kHz\n70% Cont."]
    x = np.arange(len(exp4))
    w = 0.25
    p50 = [float(r["sw_e2e_p50_ms"]) for r in exp4]
    p95 = [float(r["sw_e2e_p95_ms"]) for r in exp4]
    p99 = [float(r["sw_e2e_p99_ms"]) for r in exp4]

    ax1.bar(x - w, p50, w, color=C_TEAL, label="Software E2E p50")
    ax1.bar(x, p95, w, color=C_BLUE, label="Software E2E p95")
    ax1.bar(x + w, p99, w, color=C_ORANGE, label="Software E2E p99")
    ax1.axhline(40.0, color=C_RED, linestyle="--", lw=1.2, label="40 ms hop deadline")

    for i in range(len(exp4)):
        ax1.text(i + w, p99[i] * 1.15, f"{p99[i]:.2f}", ha="center", va="bottom", fontsize=6.8, color=C_ORANGE, fontweight="bold")
        ax1.text(i - w - 0.03, p50[i] * 1.16, f"{p50[i]:.2f}", ha="center", va="bottom", fontsize=6.4, color=C_TEAL)

    ax1.set_yscale("log")
    ax1.set_ylim(0.15, 78.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Software callback latency (ms, log)")
    ax1.set_title("(a) 40 ms loop (1 FP32 GRU, $D_{\\mathrm{id}}=0$)", loc="left")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), ncol=2, fontsize=6.3, frameon=True, framealpha=0.94, columnspacing=0.75)

    conds = ["clean", "pink_20dB", "pink_10dB", "pink_5dB", "pink_0dB", "burst_10dB", "burst_5dB"]
    clabs = ["Clean", "Pink\n20 dB", "Pink\n10 dB", "Pink\n5 dB", "Pink\n0 dB", "Burst\n10 dB", "Burst\n5 dB"]
    r1_means, fah_means = [], []
    for c in conds:
        sub = [r for r in exp2b if r["condition"] == c]
        r1_means.append(100.0 * float(np.mean([float(r["R@1s"]) for r in sub])))
        fah_means.append(float(np.mean([float(r["FAh"]) for r in sub])))

    x2 = np.arange(len(conds))
    ax2.plot(x2[:5], r1_means[:5], "-o", color=C_NAVY, lw=1.8, ms=5.2, label="Pink noise $R@1\\,\\mathrm{s}$ (%)")
    ax2.scatter(x2[5:], r1_means[5:], marker="D", color=C_BLUE, s=36, zorder=4, label="Burst noise $R@1\\,\\mathrm{s}$ (%)")
    ax2.set_ylabel("Timely recall $R@1\\,\\mathrm{s}$ (%)", color=C_NAVY)
    ax2.tick_params(axis="y", colors=C_NAVY)
    ax2.set_ylim(0, 21.5)

    ax2_r = ax2.twinx()
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(x2[:5], fah_means[:5], "--s", color=C_RED, lw=1.6, ms=4.8, label="Pink noise FA/h")
    ax2_r.scatter(x2[5:], fah_means[5:], marker="^", color=C_ORANGE, s=38, zorder=4, label="Burst noise FA/h")
    ax2_r.set_ylabel("False-alarm rate (FA/h)", color=C_RED)
    ax2_r.tick_params(axis="y", colors=C_RED)
    ax2_r.set_ylim(15, 115)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(clabs, fontsize=7.0)
    ax2.set_title("(b) Synthetic domestic noise SNR (12 GRU)", loc="left")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.2, frameon=True, framealpha=0.94, columnspacing=0.8)

    fig.savefig(FIG_DIR / "fig6_realtime_and_acoustics.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ==============================================================================
# AUTO-GENERATE VERIFIED LATEX TABLE FRAGMENTS (ZERO HAND-TYPED ERRORS)
# ==============================================================================
def build_tables():
    # Table 3: Unified Safe-Endpoint B1 Benchmark (zero fallbacks, unified fixed discounts + GCV + SafeCRC/Holdout)
    b1 = read_csv(EXP_CODEX / "b1_clean_summary.csv")
    b1_map = {(r["subset"], r["arch"], r["method"]): r for r in b1}
    keep_methods = [
        ("Nominal", "Nominal ($1.00B$)"),
        ("Fixed_0.75B", "Fixed discount $0.75B$"),
        ("Fixed_0.65B", "Fixed discount $0.65B$"),
        ("Fixed_0.55B", "Fixed discount $0.55B$"),
        ("SafeCRC-3B_70_30", "SafeCRC-$3B$ screening (70/30)"),
        ("SafeHoldout-UCB95_70_30", "SafeHoldout-UCB95 (70/30)"),
        ("SafeHoldout-UCB95-Refit_70_30", "SafeHoldout-UCB95 Refit (70/30)"),
        ("GCV-UCB90", "GCV-UCB90 (ours)"),
        ("GCV-UCB95", "\\textbf{GCV-UCB95 (ours)}"),
    ]
    lines = [
        "\\begin{tabular}{@{}lcrrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Pooled $B \\in \\{10,15,20,30,45,60\\}$} & \\multicolumn{3}{c}{Target $B = 30\\,$FA/h} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-9}",
        "Calibration Method & FB & Over (\\%) & $\\Rone$ (\\%) & FA/h & Cov (\\%) & Over (\\%) & $\\Rone$ (\\%) & FA/h \\\\",
        "\\midrule",
    ]
    for arch, title in (
        ("CausalGRU", "CausalGRU (144 paired evaluations across 6 budgets; 24 at $B=30$)"),
        ("CausalCRNN", "CausalCRNN (72 paired evaluations across 6 budgets; 12 at $B=30$)"),
    ):
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}}\\\\")
        for mkey, mlab in keep_methods:
            ra = b1_map[("All_B10_60", arch, mkey)]
            r3 = b1_map[("B30", arch, mkey)]
            bold = (mkey == "GCV-UCB95")
            def fmt(v, b=bold):
                return f"\\textbf{{{v}}}" if b else f"{v}"
            if mkey in ("SafeCRC-3B_70_30", "SafeHoldout-UCB95_70_30"):
                v_fb = fmt(f"{int(ra['fallback'])}")
            elif mkey == "SafeHoldout-UCB95-Refit_70_30":
                v_fb = "0$^*$"
            else:
                v_fb = fmt("---")
            v_over_a = fmt(f"{float(ra['over_pct']):.1f}")
            v_r1_a = fmt(f"{float(ra['R1_pct']):.2f}")
            v_fa_a = fmt(f"{float(ra['FAh']):.2f}")
            v_cov_a = fmt(f"{float(ra['Cov_pct']):.1f}")
            v_over_3 = fmt(f"{float(r3['over_pct']):.1f}")
            v_r1_3 = fmt(f"{float(r3['R1_pct']):.2f}")
            v_fa_3 = fmt(f"{float(r3['FAh']):.2f}")
            lines.append(
                f"{mlab} & {v_fb} & {v_over_a} & {v_r1_a} & {v_fa_a} & {v_cov_a} & "
                f"{v_over_3} & {v_r1_3} & {v_fa_3}\\\\"
            )
        if arch == "CausalGRU":
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (TAB_DIR / "tab_exp_b1_conformal.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 5: Exp A per-scope analytical margin-to-drift verification (14 selected scopes incl. FULL 2x2 Conv2d)
    ea_sc = read_csv(EXP_AA / "exp_a_margin_drift/exp_a_scope_summary.csv")
    ea_map = {(r["arch"], r["mode"], r["scope"]): r for r in ea_sc}
    key_ea = [
        ("CausalGRU", "dyn", "proj_head", "GRU Dyn.\\ proj+head"),
        ("CausalGRU", "dyn", "gru_body", "GRU Dyn.\\ GRU body"),
        ("CausalGRU", "dyn", "full", "GRU Dyn.\\ full"),
        ("CausalGRU", "s64_pct", "gru_body", "GRU S64-Pct GRU body"),
        ("CausalGRU", "s64_pct", "full", "GRU S64-Pct full"),
        ("CausalCRNN", "dyn_step", "gru_only", "CRNN Dyn.\\ GRU only"),
        ("CausalCRNN", "dyn_step", "full", "CRNN Dyn.\\ full"),
        ("CausalCRNN", "s64_pct", "head_only", "CRNN S64-Pct head only"),
        ("CausalCRNN", "s64_pct", "full", "CRNN S64-Pct full"),
        ("CausalCRNN", "step9", "w_fp32_a_dyn", "Conv2d ctrl: W:FP32, A:Dyn U8"),
        ("CausalCRNN", "step9", "w_channel_a_fp32", "Conv2d $2\\times 2$: W:Per-Ch, A:FP32"),
        ("CausalCRNN", "step9", "w_channel_a_dyn", "Conv2d $2\\times 2$: W:Per-Ch, A:Dyn U8"),
        ("CausalCRNN", "step9", "w_tensor_a_fp32", "Conv2d $2\\times 2$: W:Per-Ten, A:FP32"),
        ("CausalCRNN", "step9", "w_tensor_a_dyn", "Conv2d $2\\times 2$: W:Per-Ten, A:Dyn U8"),
    ]
    lines5 = [
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "Selected Scope (model mean) & SQNR (dB) & Het & $c$ & Emp. & M1 & M3 & M4 & Strict (\\%) & Excl.$\\pm 1$ (\\%) & Occ\\% (E/M3) \\\\",
        "\\midrule",
    ]
    for idx_k, (arch, mode, sc, lab) in enumerate(key_ea):
        if idx_k in (5, 9):
            lines5.append("\\midrule")
        r = ea_map[(arch, mode, sc)]
        lines5.append(
            f"{lab} & {float(r['sqnr_db']):.2f} & {float(r['hetero_ratio']):.2f} & {float(r['shrink_c']):.3f} & "
            f"{float(r['emp_flips']):.0f} & {float(r['pred_m1']):.0f} & {float(r['pred_m3']):.0f} & {float(r['pred_m4']):.0f} & "
            f"{float(r['strict_pct']):.2f} & {float(r['excl1_pct']):.2f} & {float(r['occ_share_emp']):.1f}/{float(r['occ_share_m3']):.1f}\\\\"
        )
    lines5.extend(["\\bottomrule", "\\end{tabular}"])
    (TAB_DIR / "tab_exp_a_margin_model.tex").write_text("\n".join(lines5) + "\n", encoding="utf-8")

    # Table 7: ALL 8 scopes in Exp B2 under Joint GCV-UCB95 B=30 + compact Nominal-vs-UCB95 summary block
    b2 = read_csv(EXP_AA / "exp_b2_logit_repair/exp_b2_summary.csv")
    b2_map = {(r["regime"], r["arch"], r["mode"], r["scope"], r["strategy"]): r for r in b2}
    key_b2 = [
        ("CausalCRNN", "dyn_step", "gru_only", "CRNN Dyn.\\ GRU only"),
        ("CausalCRNN", "dyn_step", "full", "CRNN Dyn.\\ full"),
        ("CausalCRNN", "s64_pct", "no_head", "CRNN S64-Pct no\\_head"),
        ("CausalCRNN", "s64_pct", "full", "CRNN S64-Pct full"),
        ("CausalGRU", "dyn", "gru_body", "GRU Dyn.\\ GRU body"),
        ("CausalGRU", "dyn", "full", "GRU Dyn.\\ full"),
        ("CausalGRU", "s64_pct", "gru_body", "GRU S64-Pct GRU body"),
        ("CausalGRU", "s64_pct", "full", "GRU S64-Pct full"),
    ]
    s_labels = [
        ("IF", "IF (FP32 thr.)"),
        ("II_Uncon", "II-Uncon"),
        ("II_Repair_ProbL1", "II-Repair (Prob-$L_1$)"),
        ("II_Repair_LogitL1", "II-Repair (Logit-$L_1$)"),
        ("II_Repair_SensLogitL1", "II-Repair (Sens-Logit-$L_1$)"),
    ]
    lines7 = [
        "\\begin{tabular}{@{}ll ccc rrrrrr@{}}",
        "\\toprule",
        "Scope & Strategy & Feas & $>30$ & Sil & $\\Rone$ (\\%) & FA/h & Strict (\\%) & Excl.$\\pm 1$ (\\%) & Unp (\\%) & EpFlip (\\%) \\\\",
        "\\midrule",
    ]
    for si, (arch, mode, sc, slab) in enumerate(key_b2):
        if si > 0:
            lines7.append("\\midrule")
        for j, (skey, stxt) in enumerate(s_labels):
            r = b2_map[("UCB95_B30", arch, mode, sc, skey)]
            first_col = f"\\multirow{{5}}{{*}}{{{slab}}}" if j == 0 else ""
            lines7.append(
                f"{first_col} & {stxt} & {r['feas']} & {r['over30']} & {r['newly_sil']} & "
                f"{float(r['R1_pct']):.2f} & {float(r['FAh']):.2f} & "
                f"{float(r['Strict_pct']):.2f} & {float(r['Excl1_pct']):.2f} & {float(r['Unp_pct']):.2f} & {float(r['EpFlip_pct']):.2f}\\\\"
            )
    lines7.extend(["\\bottomrule", "\\end{tabular}"])
    (TAB_DIR / "tab_exp_b2_joint_repair.tex").write_text("\n".join(lines7) + "\n", encoding="utf-8")

    # Table 8: Real-time 40 ms callback loop (exp4, single FP32 GRU on x86-64)
    exp4 = read_csv(EXP_7C / "exp4_realtime_loop/exp4_summary.csv")
    l8a = [
        "\\begin{tabular}{@{}l cc rrrrrrr@{}}",
        "\\toprule",
        "Paced Replay Regime & $\\Did$ (cnt) & $>40\\,$ms & Front.\\ p50 & ONNX p50 & $\\Ncal$ p50 & E2E p50 & E2E p99 & Max (ms) & RSS (MiB) \\\\",
        "\\midrule",
    ]
    name_map = {"16k_idle": "16 kHz, No injected contention", "48k_idle": "48 kHz, No injected contention",
                "16k_load70": "16 kHz, 70\\% duty-cycle contention", "48k_load70": "48 kHz, 70\\% duty-cycle contention"}
    for r in exp4:
        l8a.append(
            f"{name_map[r['regime']]} & {r['identity_D_id']} & {r['overruns_gt_40ms']} & "
            f"{float(r['frontend_p50_ms']):.3f} & {float(r['onnx_p50_ms']):.3f} & {float(r['n1_p50_ms']):.3f} & "
            f"{float(r['sw_e2e_p50_ms']):.3f} & {float(r['sw_e2e_p99_ms']):.3f} & {float(r['sw_e2e_max_ms']):.3f} & {float(r['rss_mib']):.1f}\\\\"
        )
    l8a.extend(["\\bottomrule", "\\end{tabular}"])
    (TAB_DIR / "tab_exp4_realtime.tex").write_text("\n".join(l8a) + "\n", encoding="utf-8")

    # Table 9: Acoustic boundaries (exp2a/2b, frozen P30 baseline)
    exp2a = read_csv(EXP_7C / "exp2_resample_snr/exp2a_resample_summary.csv")
    exp2a_ci = read_csv(EXP_7C / "exp2_resample_snr/exp2a_factor_decomp_ci.csv")
    exp2b = read_csv(EXP_7C / "exp2_resample_snr/exp2b_snr_summary.csv")

    l8b = [
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        "Acoustic Condition & $\\Rfour$ (\\%) & $\\Rone$ (\\%) & $\\Rtwo$ (\\%) & $\\Rfive$ (\\%) & FA/h \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{(a) Controlled sampling-rate \\& 4 kHz bandwidth decoupling (668 native 48 kHz clips, 12 GRU, P30 baseline)}}\\\\",
    ]
    for cond, clab in (
        ("native_48k", "Native 48 kHz (baseline, $[0,8]$ kHz mel)"),
        ("down_16k", "Downsampled 16 kHz ($[0,8]$ kHz mel)"),
        ("down_8k", "Downsampled 8 kHz (warped $[0,4]$ kHz mel)"),
        ("down_8k_recal", "Downsampled 8 kHz + threshold recalibration"),
    ):
        sub = [r for r in exp2a if r["condition"] == cond]
        r04 = 100.0 * np.mean([float(r["R@0.4s"]) for r in sub])
        r1 = 100.0 * np.mean([float(r["R@1s"]) for r in sub])
        r2 = 100.0 * np.mean([float(r["R@2s"]) for r in sub])
        r5 = 100.0 * np.mean([float(r["R@5s"]) for r in sub])
        fah = np.mean([float(r["FAh"]) for r in sub])
        l8b.append(f"{clab} & {r04:.2f} & {r1:.2f} & {r2:.2f} & {r5:.2f} & {fah:.2f}\\\\")
    sub_lpf = [r for r in exp2a_ci if r["step"] == "lpf4k_minus_16k_band"]
    r1_lpf = np.mean([float(r["R1_to"]) for r in sub_lpf])
    r5_lpf = np.mean([float(r["R5_to"]) for r in sub_lpf])
    fa_lpf = np.mean([float(r["FA_to"]) for r in sub_lpf])
    l8b.insert(7, f"16 kHz + 4 kHz LPF proxy ($[0,8]$ kHz mel, 4--8 kHz attenuated) & --- & {r1_lpf:.2f}$^*$ & --- & {r5_lpf:.2f} & {fa_lpf:.2f}\\\\")

    l8b.append("\\midrule")
    l8b.append("\\multicolumn{6}{l}{\\textit{(b) Synthetic domestic additive background noise SNR degradation (802 TRAIN-val clips, 12 GRU, P30 baseline)}}\\\\")
    for cond, clab in (
        ("clean", "Clean (unperturbed TRAIN-val)"),
        ("pink_20dB", "Steady pink noise, SNR $= 20$ dB"),
        ("pink_10dB", "Steady pink noise, SNR $= 10$ dB"),
        ("pink_5dB", "Steady pink noise, SNR $= 5$ dB"),
        ("pink_0dB", "Steady pink noise, SNR $= 0$ dB"),
        ("burst_10dB", "Transient burst noise, SNR $= 10$ dB"),
        ("burst_5dB", "Transient burst noise, SNR $= 5$ dB"),
    ):
        sub = [r for r in exp2b if r["condition"] == cond]
        r04 = 100.0 * np.mean([float(r["R@0.4s"]) for r in sub])
        r1 = 100.0 * np.mean([float(r["R@1s"]) for r in sub])
        r2 = 100.0 * np.mean([float(r["R@2s"]) for r in sub])
        r5 = 100.0 * np.mean([float(r["R@5s"]) for r in sub])
        fah = np.mean([float(r["FAh"]) for r in sub])
        l8b.append(f"{clab} & {r04:.2f} & {r1:.2f} & {r2:.2f} & {r5:.2f} & {fah:.2f}\\\\")
    l8b.extend(["\\bottomrule", "\\end{tabular}"])
    (TAB_DIR / "tab_exp2_acoustics.tex").write_text("\n".join(l8b) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    build_tables()
    print("[OK] Generated all 6 updated vector PDF figures and verified LaTeX tables.")
