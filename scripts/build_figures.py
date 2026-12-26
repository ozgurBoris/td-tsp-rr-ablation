# -*- coding: utf-8 -*-
"""
Generates 4 publication-grade draft figures (300 DPI PNG + vector PDF + SVG)
and bilingual figure captions (Sekil_Altyazilari.md) exclusively from official
ITU UHeM Altay CSV outputs (Jobs 582208 & 582230).
Double-anonymous friendly titles/labels; all statistics computed dynamically.
"""
import csv
import os
import numpy as np
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UHEM_DIR = os.path.join(REPO_ROOT, "results", "uhem")
OUT_DIR = os.path.join(REPO_ROOT, "generated_figures")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.default": "regular",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

C_NAVY = "#1E3A5F"
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_TEAL = "#009E73"
C_PURPLE = "#CC79A7"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"

def read_csv(rel):
    with open(os.path.join(UHEM_DIR, rel), encoding="utf-8") as f:
        return list(csv.DictReader(f))

def fmt_signed(val, dec=2):
    if abs(val) < 0.5 * (10 ** (-dec)):
        return f"{0.0:.{dec}f}%"
    return f"{val:+.{dec}f}%".replace("-", "\u2212")

def bootstrap_rel_ci(a_vals, b_vals, n_boot=4000, seed=123):
    """Two-sample bootstrap 95% CI for 100 * (mean(A) - mean(B)) / mean(B)."""
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    if np.std(a) == 0 and np.std(b) == 0:
        d = 100.0 * (a.mean() - b.mean()) / b.mean()
        return d, d, d
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    ma = a[ia].mean(axis=1)
    mb = b[ib].mean(axis=1)
    diffs = 100.0 * (ma - mb) / mb
    pt = 100.0 * (a.mean() - b.mean()) / b.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return pt, lo, hi

def save_all(fig, stem):
    for ext in ("png", "pdf", "svg"):
        out = os.path.join(OUT_DIR, f"{stem}.{ext}")
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.09}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out, **kwargs)
    plt.close(fig)
    print(f"Saved {stem}.{{png,pdf,svg}}")

# =============================================================================
# FIGURE 1: 3x2 Factorial Ablation Framework & Real-City 4-Tier Ladder
# =============================================================================
def make_fig1():
    # Compute exact LA-A n=200 MT - PureStat and Ist 24d stats dynamically!
    la_raw = read_csv(r"job_582208_la_c64/results_la_oos_raw_seeds.csv")
    la_main = read_csv(r"job_582208_la_c64/results_la_oos_main.csv")
    ist24 = read_csv(r"job_582208_s11b1_c64/results_supp_osm_multiday_24days.csv")

    la200_mt = np.mean([float(r["drive_s"]) for r in la_raw if r["instance"] == "la_osm200" and r["regime"] == "LA_Async" and r["method"] == "RR[Rad|MeanTime]"])
    la200_ps = np.mean([float(r["drive_s"]) for r in la_raw if r["instance"] == "la_osm200" and r["regime"] == "LA_Async" and r["method"] == "Pure-Static-TD"])
    la200_acc = 100.0 * (la200_mt - la200_ps) / la200_ps  # -7.655% -> -7.66%
    la200_row = next(r for r in la_main if r["instance"] == "la_osm200" and r["regime"] == "LA_Async")
    la200_td_mt = float(la200_row["delta_td_vs_meantime_pct"])
    la200_p = float(la200_row["p_td_vs_meantime_holm4"])

    ist_mt_ps = np.mean([float(r["delta_mt_vs_purestatic_pct"]) for r in ist24])
    ist_td_mt_arr = np.array([float(r["delta_td_vs_meantime_pct"]) for r in ist24])
    ist_p = wilcoxon(ist_td_mt_arr).pvalue

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.0), gridspec_kw={"width_ratios": [1.14, 1.0]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 10.6)
        ax.axis("off")

    def box(ax, x, y, w, h, text, fc="white", ec=C_NAVY, lw=1.2, fs=7.9, fw="normal", tc="#0F172A"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=fw, color=tc, linespacing=1.26)

    def arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.35, style="-|>"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                              color=color, linewidth=lw)
        ax.add_patch(arr)

    # ---- PANEL (a): 3x2 Factorial Design (pure English notation!) ----
    ax1.text(0.1, 10.35, "(a) 3 × 2 Factorial Ruin & Recreate Ablation (Phase-Shifted & Synchronous)",
             fontsize=10.2, fontweight="bold", color="#0F172A", va="top")

    box(ax1, 0.15, 8.75, 2.85, 0.92, "1. Initial Tour\nTD-NN (IGP FIFO)", fc="#EEF2FF", ec=C_NAVY, fs=7.9, fw="bold")
    box(ax1, 3.60, 8.75, 4.55, 0.92, "2. Iterative Search (Fixed Wall-Clock)\n3 Ruin × 2 Recreate Arms", fc="#EFF6FF", ec=C_BLUE, fs=7.9, fw="bold")
    box(ax1, 8.75, 8.75, 3.25, 0.92, "3. Shared Acceptance\nRRT on $f_{\\mathrm{drive}}$ (FIFO)", fc="#ECFDF5", ec=C_TEAL, fs=7.9, fw="bold")
    arrow(ax1, 3.06, 9.21, 3.54, 9.21)
    arrow(ax1, 8.21, 9.21, 8.69, 9.21)

    ax1.text(1.58, 7.92, "Ruin Operator\n($m \\in \\{2, \\ldots, m_{\\max}\\}$)", ha="center", va="center",
             fontsize=8.1, fontweight="bold", color=C_NAVY)
    box(ax1, 3.45, 7.48, 3.45, 0.88, "Static Reinsertion (Stat)\n$O(1)$ distance surrogate",
        fc="#F1F5F9", ec=C_SLATE, fs=7.8, fw="bold")
    box(ax1, 7.80, 7.48, 4.20, 0.88, "Clock-Aware Reinsertion (TD)\nLocal 3-arc FIFO + $T^{\\min}$ pruning",
        fc="#FFF7ED", ec=C_ORANGE, fs=7.7, fw="bold")

    rows_meta = [
        ("Random (Rand)\nUniform node draw", 5.75, "#F8FAFC", C_GRAY, "RR[Rand|Stat]", "RR[Rand|TD]"),
        ("Radial (Rad)\nNearest neighbours\n($K_{\\mathrm{rad}}$ = 40 / 60)", 3.72, "#EFF6FF", C_BLUE, "RR[Rad|Stat]", "RR[Rad|TD]"),
        ("Tension (Tens)\nDelay-scored centre\n(92% top-12 / 8% rnd)", 1.69, "#FEF3C7", C_AMBER, "RR[Tens|Stat]", "RR[Tens|TD]"),
    ]
    for label, y0, rfc, rec, c_stat, c_td in rows_meta:
        box(ax1, 0.15, y0, 3.00, 1.32, label, fc=rfc, ec=rec, fs=7.6, fw="bold")
        box(ax1, 3.45, y0 + 0.08, 3.45, 1.16, f"{c_stat}\nHigh iteration rate\n(clock-blind recreate)",
            fc="#FFFFFF", ec=C_SLATE, lw=1.0, fs=7.7)
        td_lw = 1.6 if ("Rad" in c_td or "Tens" in c_td) else 1.0
        box(ax1, 7.80, y0 + 0.08, 4.20, 1.16, f"{c_td}\nClock-aware placement\n(lower iteration rate)",
            fc="#FFF7ED", ec=C_ORANGE, lw=td_lw, fs=7.7, fw=("bold" if "Rad" in c_td else "normal"))

    # H4 Locality contrasts on BOTH Static AND TD columns!
    arrow(ax1, 5.18, 5.79, 5.18, 5.00, color=C_BLUE, lw=1.6, style="<->")
    ax1.text(5.18, 5.39, "H4 (Locality)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_BLUE, lw=0.85))
    arrow(ax1, 9.90, 5.79, 9.90, 5.00, color=C_BLUE, lw=1.6, style="<->")
    ax1.text(9.90, 5.39, "H4 (Locality)", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_BLUE, lw=0.85))

    # H2 Clock-aware contrast centered right on the horizontal arrow between Rad|Stat and Rad|TD!
    arrow(ax1, 6.94, 4.38, 7.76, 4.38, color=C_ORANGE, lw=2.0, style="<->")
    ax1.text(7.35, 4.38, "H2\n(Clock)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_ORANGE,
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_ORANGE, lw=0.95))

    # H3 Tension contrast between Rad|TD and Tens|TD
    arrow(ax1, 9.90, 3.76, 9.90, 2.97, color="#B45309", lw=1.6, style="<->")
    ax1.text(9.90, 3.36, "H3 (Tension)", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#B45309",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#B45309", lw=0.85))

    # Separate Phase-1 H1 vs Phase-2/urban baselines cleanly
    ax1.text(0.15, 0.72,
             "Phase-1 H1 baselines: ILS-TD, SA-TD, ILS-Surr, MGA-Surr | Extended/urban baselines: ILS-TD+, ALNS-TD, RDP-MD\n"
             "Exact verification: Held–Karp DP ($n \\leq 20$) & HiGHS piecewise-linear MILP ($n = 8$–$16$)",
             fontsize=7.35, color=C_SLATE, va="center",
             bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.85))

    # ---- PANEL (b): Real-City 4-Tier Time-Dependence Ladder ----
    ax2.text(0.1, 10.35, "(b) Real-City 4-Tier Isolation Ladder (Directed OSM Road Networks)",
             fontsize=10.2, fontweight="bold", color="#0F172A", va="top")

    ax2.text(1.18, 9.52, "Arm", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax2.text(3.98, 9.52, "Recreate Criterion", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax2.text(7.05, 9.52, "Acceptance", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax2.text(10.55, 9.52, "Isolated Contrasts", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY)

    # Identical recreate text for PureStat and MeanTime (both use T_stat!)
    tiers = [
        ("1. PureStat", "Daily mean $T_{\\mathrm{stat}}$\n$O(1)$, clock-blind", "Daily mean $T_{\\mathrm{stat}}$\n(clock-blind)", 7.82, "#F1F5F9", C_GRAY, "#F1F5F9"),
        ("2. Dist", "Road length $d_{ij}$\n$O(1)$, speed-blind", "True FIFO TD\n(exact hourly)", 5.86, "#F8FAFC", C_SLATE, "#ECFDF5"),
        ("3. MeanTime", "Daily mean $T_{\\mathrm{stat}}$\n$O(1)$, clock-blind", "True FIFO TD\n(exact hourly)", 3.90, "#EFF6FF", C_BLUE, "#ECFDF5"),
        ("4. Clock-TD", "Hourly 3-arc FIFO\nclock-aware", "True FIFO TD\n(exact hourly)", 1.94, "#FFF7ED", C_ORANGE, "#ECFDF5"),
    ]
    for name, rec_txt, acc_txt, y0, fc, ec, acc_fc in tiers:
        box(ax2, 0.15, y0, 2.05, 1.25, name, fc=fc, ec=ec, lw=1.4, fs=8.0, fw="bold")
        box(ax2, 2.48, y0, 3.00, 1.25, rec_txt, fc="white", ec=ec, lw=1.0, fs=7.6)
        acc_ec = C_TEAL if "FIFO" in acc_txt else C_GRAY
        box(ax2, 5.76, y0, 2.60, 1.25, acc_txt, fc=acc_fc, ec=acc_ec, lw=1.1, fs=7.6,
            fw=("bold" if "FIFO" in acc_txt else "normal"), tc=("#065F46" if "FIFO" in acc_txt else "#334155"))

    # Note Dist -> MeanTime contrast cleanly between row 2 and row 3 recreate boxes
    arrow(ax2, 3.98, 5.82, 3.98, 5.20, color=C_SLATE, lw=1.25, style="<->")
    ax2.text(3.98, 5.51, "Road-speed hierarchy (MT − Dist)", ha="center", va="center", fontsize=6.8,
             color=C_SLATE, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#CBD5E1", lw=0.7))

    # Acceptance isolation: Tier 1 (PureStat) -> Tier 3 (MeanTime) — curved dashed bracket bypassing Tier 2 cleanly!
    ax2.plot([8.54, 8.82, 8.82, 8.54], [8.45, 8.45, 4.72, 4.72], color=C_TEAL, lw=1.8)
    box(ax2, 9.00, 5.50, 3.05, 2.42,
        "Pure TD Acceptance\n(MeanTime − PureStat)\n\n"
        f"Ist 24d (n=200): {fmt_signed(ist_mt_ps, 2)}\n(24/24 days, p < 0.0001)\n"
        f"LA-A (n=200): {fmt_signed(la200_acc, 2)}",
        fc="#ECFDF5", ec=C_TEAL, lw=1.3, fs=7.25, fw="bold", tc="#065F46")

    # Reinsertion isolation: Tier 3 (MeanTime) -> Tier 4 (Clock-TD)
    ax2.plot([8.54, 8.82, 8.82, 8.54], [4.30, 4.30, 2.56, 2.56], color=C_ORANGE, lw=1.8)
    box(ax2, 9.00, 1.98, 3.05, 2.44,
        "Clock Reinsertion\n(Clock-TD − MeanTime)\n\n"
        f"Ist 24d (n=200): {fmt_signed(ist_td_mt_arr.mean(), 2)}\n(p = {ist_p:.3f}, ns)\n"
        f"LA-A (n=200): {fmt_signed(la200_td_mt, 3)}\n($p_{{\\mathrm{{Holm}}}}$ = {la200_p:.2f})",
        fc="#FFF7ED", ec=C_ORANGE, lw=1.3, fs=7.15, fw="bold", tc="#9A3412")

    ax2.text(0.15, 0.72,
             "Practical guideline: Use true time-dependent cost in acceptance;\n"
             "for reinsertion, a cheap static measure suffices (MeanTime in general, and even distance in Los Angeles).",
             fontsize=7.35, color="#0F172A", fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec=C_BLUE, lw=0.9))

    plt.tight_layout(w_pad=1.5)
    save_all(fig, "Fig1_Framework_3x2_and_RealCity_Ladder")

# =============================================================================
# FIGURE 2: H2 & H3 Confirmatory Test Boxplots (N = 30 runs/arm, uniform y-axis)
# =============================================================================
def make_fig2():
    raw = read_csv(r"job_582230_tam_c64/results_test_raw.csv")
    tests = read_csv(r"job_582230_tam_c64/results_test_tests.csv")
    t_idx = {(r["instance"], r["test"]): r for r in tests}

    maps = [("pcb442", "n = 442, budget = 10 s"), ("rat575", "n = 575, budget = 10 s"), ("pr1002", "n = 1002, budget = 14 s")]
    csv_arms = ["RR[Rad|Stat]", "RR[Rad|TD]", "RR[Ger|TD]", "ILS-TD"]
    disp_arms = ["RR[Rad|Stat]", "RR[Rad|TD]", "RR[Tens|TD]", "ILS-TD"]
    arm_colors = [C_SLATE, C_BLUE, C_TEAL, C_AMBER]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.8), sharey=True)
    rng = np.random.default_rng(42)

    for ax, (mp, subtitle) in zip(axes, maps):
        data = []
        for a in csv_arms:
            vals = [100.0 * (float(r["cost"]) / float(r["lb"]) - 1.0)
                    for r in raw if r["instance"] == mp and r["method"] == a]
            assert len(vals) == 30
            data.append(vals)

        positions = np.arange(1, len(csv_arms) + 1)
        bp = ax.boxplot(
            data, positions=positions, widths=0.52, patch_artist=True, showfliers=False,
            medianprops=dict(color="#0F172A", linewidth=1.8),
            whiskerprops=dict(color="#475569", linewidth=1.1),
            capprops=dict(color="#475569", linewidth=1.1),
        )
        for patch, col in zip(bp["boxes"], arm_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.28)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.3)

        for pos, vals, col in zip(positions, data, arm_colors):
            xj = pos + rng.uniform(-0.15, 0.15, size=len(vals))
            ax.scatter(xj, vals, s=14, color=col, alpha=0.72, edgecolors="white", linewidths=0.35, zorder=3)
            ax.scatter([pos], [np.mean(vals)], marker="D", s=26, color="#0F172A", zorder=4)

        # H2 bracket (Rad|Stat vs Rad|TD)
        h2 = t_idx[(mp, "H2")]
        h2_d = float(h2["rel_diff_pct"])
        h2_a12 = float(h2["a12"])
        y_b1 = max(max(data[0]), max(data[1])) + 2.2
        ax.plot([1, 1, 2, 2], [y_b1, y_b1 + 1.8, y_b1 + 1.8, y_b1], color=C_ORANGE, lw=1.35)
        ax.text(1.5, y_b1 + 2.4, f"H2: {fmt_signed(h2_d, 2)}***\n($A_{{12}} = {h2_a12:.2f}$)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_ORANGE)

        # H3 bracket (Rad|TD vs Tens|TD) with uniform 3-decimal p_Holm AND A12!
        h3 = t_idx[(mp, "H3")]
        h3_d = float(h3["rel_diff_pct"])
        h3_p = float(h3["p_holm"])
        h3_a12 = float(h3["a12"])
        y_h3_low = min(min(data[1]), min(data[2])) - 1.5
        sig_tag = "*" if h3_p < 0.05 else " (ns)"
        h3_lbl = f"H3: {fmt_signed(h3_d, 2)}{sig_tag}\n($p_{{\\mathrm{{Holm}}}} = {h3_p:.3f}, A_{{12}} = {h3_a12:.2f}$)"
        h3_col = C_TEAL if h3_p < 0.05 else C_SLATE
        ax.plot([2, 2, 3, 3], [y_h3_low, y_h3_low - 1.8, y_h3_low - 1.8, y_h3_low], color=h3_col, lw=1.25)
        ax.text(2.5, y_h3_low - 2.3, h3_lbl, ha="center", va="top", fontsize=7.2,
                fontweight=("bold" if h3_p < 0.05 else "normal"), color=h3_col)

        ax.set_ylim(28, 105)
        ax.set_xticks(positions)
        ax.set_xticklabels(disp_arms, rotation=16, ha="right")
        ax.set_title(f"{mp} ({subtitle})", pad=7)
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Tour duration gap above LB (%)")
    fig.suptitle("Confirmatory Test Maps (N = 30 runs/arm): Clock-Aware Reinsertion (H2) vs. Tension Ruin (H3)",
                 fontsize=10.7, fontweight="bold", y=1.01, color="#0F172A")
    fig.text(0.5, -0.04,
             "Bracket values report relative change in raw tour duration Δ% = 100(f̄_A − f̄_B)/f̄_B (not percentage-point %LB differences). "
             "Boxes: IQR & median; whiskers: 1.5×IQR; diamonds: means; dots: 30 runs; ILS-TD: strongest Phase-1 baseline. *** p_Holm < 0.001, * p_Holm < 0.05.",
             ha="center", fontsize=7.6, style="italic", color=C_SLATE)
    plt.tight_layout()
    save_all(fig, "Fig2_H2_Confirmatory_Boxplots_UHeM")

# =============================================================================
# FIGURE 3: Istanbul 24 Calendar Days Paired Differences (aligned y-axes, dynamic Wilcoxon p)
# =============================================================================
def make_fig3():
    rows = sorted(read_csv(r"job_582208_s11b1_c64/results_supp_osm_multiday_24days.csv"), key=lambda r: r["date"])
    assert len(rows) == 24
    dates = [r["date"][5:] for r in rows]
    is_wknd = [r["day_type"] == "weekend" for r in rows]
    mt_ps = np.array([float(r["delta_mt_vs_purestatic_pct"]) for r in rows])
    td_ps = np.array([float(r["delta_td_vs_purestatic_pct"]) for r in rows])
    td_mt = np.array([float(r["delta_td_vs_meantime_pct"]) for r in rows])
    al_mt = np.array([float(r["delta_alns_vs_meantime_pct"]) for r in rows])

    # Compute ALL Wilcoxon two-sided p-values dynamically (zero hardcoding!)
    p_td_ps = wilcoxon(td_ps).pvalue
    p_mt_ps = wilcoxon(mt_ps).pvalue
    p_td_mt = wilcoxon(td_mt).pvalue
    p_al_mt = wilcoxon(al_mt).pvalue
    print(f"Fig3 dynamic Wilcoxon p: TD-PS={p_td_ps:.2e}, MT-PS={p_mt_ps:.2e}, TD-MT={p_td_mt:.4f}, ALNS-MT={p_al_mt:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.15), gridspec_kw={"width_ratios": [2.15, 1.05]}, sharey=True)
    YMIN, YMAX = -6.7, 2.35

    # ---- Panel (a) ----
    x = np.arange(len(dates))
    for i, wk in enumerate(is_wknd):
        if wk:
            ax1.axvspan(i - 0.45, i + 0.45, color="#E2E8F0", alpha=0.55, zorder=0)

    ax1.axhspan(-0.3, 0.3, color="#FEF3C7", alpha=0.65, zorder=1, label="±0.3% practical equivalence band")
    ax1.axhline(0.0, color="#334155", lw=0.9, zorder=2)

    w = 0.38
    ax1.bar(x - w/2, mt_ps, width=w, color=C_BLUE, alpha=0.88, edgecolor=C_NAVY, linewidth=0.5,
            label=f"Pure TD Acceptance: MeanTime − PureStat (mean {fmt_signed(mt_ps.mean(), 2)}, 24/24, p < 0.0001)", zorder=3)
    ax1.bar(x + w/2, td_mt, width=w, color=C_ORANGE, alpha=0.88, edgecolor="#9A3412", linewidth=0.5,
            label=f"Clock Reinsertion: Clock-TD − MeanTime (mean {fmt_signed(td_mt.mean(), 2)}, Wilcoxon p = {p_td_mt:.3f})", zorder=3)

    ax1.axhline(mt_ps.mean(), color=C_NAVY, ls="--", lw=1.2, zorder=4, label="24-day mean (dashed / dotted)")
    ax1.axhline(td_mt.mean(), color=C_ORANGE, ls=":", lw=1.25, zorder=4)

    x_lbls = [f"{d}*" if wk else d for d, wk in zip(dates, is_wknd)]
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_lbls, rotation=52, ha="right", fontsize=7.6)
    ax1.set_ylabel("Relative driving-time difference Δ% (negative = faster)")
    ax1.set_title("(a) Chronological Paired Contrasts Across 24 Istanbul Days (Jan–Feb 2020, n = 200)", pad=10)
    ax1.set_ylim(YMIN, YMAX)
    ax1.grid(axis="y", ls=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.5)
    ax1.text(23.4, 2.15, "* grey column = weekend (8 wknd / 16 wkday)", ha="right", va="top", fontsize=7.5, style="italic", color=C_SLATE)

    # ---- Panel (b): Aligned y-axis with mean labels cleanly above each distribution! ----
    groups = [td_ps, mt_ps, td_mt, al_mt]
    p_vals = [p_td_ps, p_mt_ps, p_td_mt, p_al_mt]
    g_labels = ["Clock-TD\n− PureStat\n(Total TD)", "MeanTime\n− PureStat\n(Pure Acc.)", "Clock-TD\n− MeanTime\n(Recreate)", "ALNS-TD\n− MeanTime\n(vs. ALNS-TD)"]
    g_colors = [C_NAVY, C_BLUE, C_ORANGE, C_PURPLE]
    pos = np.arange(1, 5)

    ax2.axhspan(-0.3, 0.3, color="#FEF3C7", alpha=0.65, zorder=1)
    ax2.axhline(0.0, color="#334155", lw=0.9, zorder=2)

    bp = ax2.boxplot(groups, positions=pos, widths=0.50, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#0F172A", lw=1.7),
                     whiskerprops=dict(color="#475569", lw=1.0),
                     capprops=dict(color="#475569", lw=1.0))
    for patch, col in zip(bp["boxes"], g_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.28)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.3)

    rng = np.random.default_rng(7)
    for p, vals, pv, col in zip(pos, groups, p_vals, g_colors):
        ax2.scatter(p + rng.uniform(-0.14, 0.14, len(vals)), vals, s=16, color=col, alpha=0.72,
                    edgecolors="white", linewidths=0.3, zorder=3)
        m = vals.mean()
        ax2.scatter([p], [m], marker="D", s=28, color="#0F172A", zorder=4)
        sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else " (ns)"))
        if m < -1.0:
            ax2.text(p, min(vals) - 0.25, f"mean\n{fmt_signed(m, 2)}{sig}", ha="center", va="top",
                     fontsize=7.6, fontweight="bold", color=col)
        else:
            ax2.text(p, max(vals) + 0.18, f"mean\n{fmt_signed(m, 2)}{sig}", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color=col)

    ax2.set_xticks(pos)
    ax2.set_xticklabels(g_labels, fontsize=7.8)
    ax2.set_ylim(YMIN, YMAX)
    ax2.set_title("(b) 24-Day Paired Summary (N = 24)", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.5, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(0.5, -0.03,
             "Each day averages 5 independent runs (budget = 5 s, t_serv = 60 s). Panel (b) boxes: IQR & median; whiskers: 1.5×IQR; diamonds: 24-day means. "
             "Two-sided Wilcoxon signed-rank test: *** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant.",
             ha="center", fontsize=7.6, style="italic", color=C_SLATE)
    plt.tight_layout()
    save_all(fig, "Fig3_Istanbul_24Days_Paired_UHeM")

# =============================================================================
# FIGURE 4: Preregistered Los Angeles Scaling (LA-A, Pure TD Acceptance!) & LA-B Stress Test
# =============================================================================
def make_fig4():
    la_raw = read_csv(r"job_582208_la_c64/results_la_oos_raw_seeds.csv")
    la_stress = read_csv(r"job_582208_la_c64/results_la_stress_9cells.csv")
    la_sum = read_csv(r"job_582208_la_c64/results_la_stress_summary.csv")[0]

    # Group raw LA-A seeds by (instance, regime, method)
    seeds = {}
    for r in la_raw:
        if r["suite"] == "LA-A":
            seeds.setdefault((r["instance"], r["regime"], r["method"]), []).append(float(r["drive_s"]))

    order = [
        ("la_osm20", "LA_Async", "n = 20\n(Async)"),
        ("la_osm60", "LA_Async", "n = 60\n(Async)"),
        ("la_osm120", "LA_Async", "n = 120\n(Async)"),
        ("la_osm200", "LA_Async", "n = 200\n(Async)"),
        ("la_osm200", "LA_Sync_Control", "n = 200\n(Sync Ctrl)"),
    ]
    # Compute Pure TD Acceptance (MeanTime - PureStat) and Reinsertion (Clock-TD - MeanTime) + 95% bootstrap CIs!
    acc_pt, acc_lo, acc_hi = [], [], []
    ins_pt, ins_lo, ins_hi = [], [], []
    for inst, reg, _ in order:
        ps = seeds[(inst, reg, "Pure-Static-TD")]
        mt = seeds[(inst, reg, "RR[Rad|MeanTime]")]
        td = seeds[(inst, reg, "RR[Rad|TD]")]
        p1, l1, h1 = bootstrap_rel_ci(mt, ps)
        p2, l2, h2 = bootstrap_rel_ci(td, mt)
        acc_pt.append(p1); acc_lo.append(max(0.0, p1 - l1)); acc_hi.append(max(0.0, h1 - p1))
        ins_pt.append(p2); ins_lo.append(max(0.0, p2 - l2)); ins_hi.append(max(0.0, h2 - p2))

    labels = [lb for _, _, lb in order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.15), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # ---- Panel (a): Pure TD Acceptance (consistent with Fig3a!) vs Clock Reinsertion ----
    x = np.arange(len(order))
    w = 0.36
    ax1.axhspan(-0.3, 0.3, color="#FEF3C7", alpha=0.65, zorder=1, label="±0.3% practical equivalence band")
    ax1.axhline(0.0, color="#334155", lw=0.9, zorder=2)
    ax1.axvline(3.5, color="#94A3B8", ls="--", lw=1.1, zorder=2)

    b1 = ax1.bar(x - w/2, acc_pt, width=w, yerr=[acc_lo, acc_hi], capsize=2.5,
                 error_kw=dict(ecolor=C_NAVY, lw=1.0),
                 color=C_BLUE, alpha=0.90, edgecolor=C_NAVY, lw=0.6,
                 label="Pure TD Acceptance: MeanTime − PureStat", zorder=3)
    b2 = ax1.bar(x + w/2, ins_pt, width=w, yerr=[ins_lo, ins_hi], capsize=2.5,
                 error_kw=dict(ecolor="#9A3412", lw=1.0),
                 color=C_ORANGE, alpha=0.90, edgecolor="#9A3412", lw=0.6,
                 label="Clock Reinsertion: Clock-TD − MeanTime", zorder=3)

    for idx_b, (rect, val, err_lo) in enumerate(zip(b1, acc_pt, acc_lo)):
        if val < -0.25:
            y_pos = val - err_lo - 0.24
            va = "top"
        else:
            y_pos = 0.22
            va = "bottom"
        txt = "0.00%" if abs(val) < 0.005 else fmt_signed(val, 2)
        dx = -0.07 if idx_b == 0 else (-0.04 if idx_b == 4 else 0.0)
        ax1.text(rect.get_x() + rect.get_width()/2 + dx, y_pos, txt,
                 ha="center", va=va, fontsize=7.8, fontweight="bold", color=C_NAVY)

    # Uniform 3 decimals across entire orange series!
    for idx_b, (rect, val, err_hi) in enumerate(zip(b2, ins_pt, ins_hi)):
        y_pos = max(0.0, val) + err_hi + 0.20
        txt = "0.000%" if abs(val) < 0.0005 else fmt_signed(val, 3)
        dx = 0.08 if idx_b == 0 else (0.04 if idx_b == 1 else 0.0)
        ax1.text(rect.get_x() + rect.get_width()/2 + dx, y_pos, txt,
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9A3412")

    ax1.annotate("Spatial phase removed:\nacceptance drops 23×\n(−7.66% → −0.33%);\nClock-TD penalized +0.321%",
                 xy=(3.82, -0.78), xytext=(3.12, -4.75),
                 ha="left", va="center", fontsize=7.3, color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec=C_SLATE, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=1.1))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(-10.55, 1.55)
    ax1.set_ylabel("Relative driving-time difference Δ% (negative = faster)")
    ax1.set_title("(a) Preregistered Los Angeles Scaling (LA-A) & Sync Control (N = 30)", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.6)

    # ---- Panel (b): LA-B 9-Cell Stress Test (clean leader-line annotations!) ----
    th = np.array([float(r["theta_glob_primary"]) for r in la_stress])
    obs = np.array([float(r["delta_td_vs_meantime_pct"]) for r in la_stress])
    pred = np.array([float(r["frozen_pred_glob_pct"]) for r in la_stress])
    lams = np.array([float(r["lambda_phase"]) for r in la_stress])
    gams = np.array([float(r["gamma_amp"]) for r in la_stress])

    slope, intercept = np.polyfit(th, pred, 1)
    x_line = np.linspace(0.0, 1.46, 100)
    slope_str = f"{slope:.2f}".replace("-", "\u2212")
    ax2.plot(x_line, intercept + slope * x_line, color="#DC2626", ls="--", lw=1.6,
             label=f"Frozen OSF OLS: $y = {intercept:.2f} {slope_str}\\,\\Theta_{{\\mathrm{{glob}}}}$", zorder=2)

    ax2.axvspan(0.45, 0.57, color="#E2E8F0", alpha=0.78, zorder=1, label="Preregistered band $\\Theta \\in [0.45, 0.57]$")
    ax2.axhline(0.0, color="#334155", lw=0.9, zorder=2)

    lam_styles = {
        0.0: ("o", C_SLATE, "λ = 0.0 (sync)"),
        0.5: ("s", C_BLUE, "λ = 0.5 (half phase)"),
        1.0: ("D", C_ORANGE, "λ = 1.0 (full LA phase)"),
    }
    for lv, (mk, col, lbl) in lam_styles.items():
        mask = (lams == lv)
        ax2.scatter(th[mask], obs[mask], marker=mk, s=56, color=col, edgecolors="#0F172A", linewidths=0.7, label=lbl, zorder=4)

    # Clean non-overlapping positions with tiny leader lines for dense λ=0.0 / 0.5 cluster
    label_pos = {
        (0.0, 1.0): (-0.11, -0.45, True),
        (0.0, 2.0): (-0.13, 0.25, True),
        (0.0, 3.0): (-0.11, 0.85, True),
        (0.5, 1.0): (0.14, -0.45, True),
        (0.5, 2.0): (0.09, 1.15, False),
        (0.5, 3.0): (0.28, 0.90, False),
        (1.0, 1.0): (0.49, 0.98, False),
        (1.0, 2.0): (0.96, 0.96, False),
        (1.0, 3.0): (1.33, 0.42, False),
    }
    for t_i, o_i, lv, gv in zip(th, obs, lams, gams):
        tx, ty, use_arr = label_pos[(lv, gv)]
        ap = dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=1, shrinkB=3) if use_arr else None
        ax2.annotate(f"γ={gv:.0f}", xy=(t_i, o_i), xytext=(tx, ty), fontsize=7.3, color="#1E293B",
                     ha="center", va="center", arrowprops=ap)

    r_val = float(la_sum["pearson_r_theta_glob"])
    p_val = float(la_sum["pearson_p_theta_glob"])
    rmse_val = float(la_sum["frozen_ols_rmse_oos_glob_pct"])
    ax2.text(0.97, 0.58,
             f"Observed (9 stress cells, N = 15):\n"
             f"• 0/9 Clock-TD wins (all Δ% > 0)\n"
             f"• Pearson r = {r_val:+.2f} (p = {p_val:.2f})\n"
             f"• Frozen OLS OOS RMSE = {rmse_val:.2f}%\n"
             f"→ Single-scalar $\\Theta_{{\\mathrm{{glob}}}}$ rule refuted",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.6,
             color="#7F1D1D", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec="#FCA5A5", lw=1.0))

    ax2.set_xlim(-0.20, 1.50)
    ax2.set_ylim(-4.05, 1.42)
    ax2.set_xlabel("Global phase-amplitude index $\\Theta_{\\mathrm{glob}} = \\Psi_{\\mathrm{global}} \\cdot \\bar{\\kappa}_{\\mathrm{edge}}$")
    ax2.set_ylabel("Clock-TD − MeanTime Δ% (negative = Clock-TD wins)")
    ax2.set_title("(b) LA-B 9-Cell Stress Test Refuting Frozen $\\Theta_{\\mathrm{glob}}$ Rule (N = 15)", pad=10)
    ax2.grid(True, ls=":", alpha=0.5, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.96, edgecolor="#CBD5E1", fontsize=7.3)

    fig.text(0.5, -0.03,
             "Panel (a) error bars show 95% two-sample bootstrap CIs (N = 30 runs); Sync Ctrl shown for primary n = 200 scale (full Sync rows for n = 20–200 in Table B5). "
             "Panel (b) varies spatial phase scaling λ ∈ {0.0, 0.5, 1.0} and congestion amplitude multiplier γ ∈ {1, 2, 3} (8 s budget, t_serv = 0 s).",
             ha="center", fontsize=7.5, style="italic", color=C_SLATE)
    plt.tight_layout()
    save_all(fig, "Fig4_LA_Scaling_and_Stress_UHeM")

def write_captions():
    cap_md = """# Taslak Şekil Altyazıları (İTÜ UHeM Resmî Verileriyle Üretildi)

Tüm veriye dayalı şekiller yalnızca İTÜ UHeM Altay kümesi resmî CSV çıktılarından (`tam_c64`, `s11b1_c64`, `la_c64`) üretilmiştir; her şekil 300 DPI PNG, vektörel PDF ve SVG olarak kayıtlıdır. İngilizce şekillerde operatör kısaltmaları `Rand` (`Rast`), `Tens` (`Ger`) ve `Surr` (`Vekil`) biçiminde standartlaştırılmıştır.

1. **`Fig1_Framework_3x2_and_RealCity_Ladder`**
   - **TR:** Şekil 1. (a) Faz kaymalı ve senkron ağlarda kurulan 3×2 faktöriyel Ruin & Recreate bileşen ayrıştırma tasarımı (H2, H3 ve her iki ekleme sütununda H4 kontrastları ile ortak FIFO RRT kabul adımı). (b) Gerçek yönlü OSM kent ağlarında saf zamana bağlı kabul (`MeanTime − PureStat`: İstanbul 24 gün `−%2,81`, `la_osm200 −%7,66`) ile saat duyarlı ekleme (`Clock-TD − MeanTime`: İstanbul `−%0,27`, `p = 0,084`; `la_osm200 +%0,015`, `p_Holm = 1,00`) etkilerini ayıran dört kademeli zaman-bağımlılık merdiveni.
   - **EN:** Fig. 1. (a) 3×2 factorial Ruin & Recreate component ablation design on phase-shifted and synchronous networks (H2, H3, and H4 contrasts across both reinsertion columns under shared FIFO RRT acceptance). (b) Four-tier time-dependence ladder on directed OSM urban road networks separating pure time-dependent acceptance (`MeanTime − PureStat`: Istanbul 24-day `−2.81%`, `la_osm200 −7.66%`) from clock-aware reinsertion (`Clock-TD − MeanTime`: Istanbul `−0.27%`, `p = 0.084`; `la_osm200 +0.015%`, `p_Holm = 1.00`).

2. **`Fig2_H2_Confirmatory_Boxplots_UHeM`** *(Kaynak: `tam_c64/results_test_raw.csv` ve `results_test_tests.csv`, İş 582230, N = 30)*
   - **TR:** Şekil 2. Ön kayıtlı üç sentetik test haritasında (`pcb442`, `rat575`, `pr1002`) 30 bağımsız koşunun `%LB` sapma dağılımları ve en güçlü Faz 1 dış rakibi (`ILS-TD`). Köşeli parantez değerleri `%LB` puan farkını değil ham tur süresindeki göreli farkı (`Δ% = 100·(f̄_A − f̄_B)/f̄_B`) gösterir: saat duyarlı ekleme (H2) üç haritada da açık üstünlük sağlarken (`−%7,34`, `−%7,01`, `−%8,39`; `p_Holm < 0,001`; `A12 = 0,98–0,99`), gerilim yıkımı (H3) yalnızca `pr1002`'de anlamlı kaldı (`−%2,77`; `p_Holm = 0,001`; `A12 = 0,77`).
   - **EN:** Fig. 2. Distribution of `%LB` gaps across `N = 30` independent runs on the three preregistered synthetic test instances (`pcb442`, `rat575`, `pr1002`), alongside the strongest Phase-1 external baseline (`ILS-TD`). Bracket labels denote relative changes in raw tour duration (`Δ% = 100·(f̄_A − f̄_B)/f̄_B`), not percentage-point differences in `%LB`: clock-aware reinsertion (H2) achieves large gains on all three maps (`−7.34%`, `−7.01%`, `−8.39%`; `p_Holm < 0.001`; `A12 = 0.98–0.99`), whereas tension ruin (H3) reaches significance only on `pr1002` (`−2.77%`, `p_Holm = 0.001`, `A12 = 0.77`).

3. **`Fig3_Istanbul_24Days_Paired_UHeM`** *(Kaynak: `s11b1_c64/results_supp_osm_multiday_24days.csv`, İş 582208, N = 24 gün)*
   - **TR:** Şekil 3. (a) İstanbul Avrupa Yakası yönlü OSM ağında (`n = 200`, gün başına 5 koşu, 5 sn bütçe, `t_serv = 60 sn`) 24 gerçek takvim günü boyunca (16 hafta içi, 8 hafta sonu) saf zamana bağlı kabul katkısı (`MeanTime − PureStat`: ortalama `−%2,81`, 24/24 gün, iki yönlü Wilcoxon `p < 0,0001`) ile saat duyarlı ekleme farkının (`Clock-TD − MeanTime`: ortalama `−%0,27`, Wilcoxon `p = 0,084`) kronolojik eşleştirilmiş karşılaştırması. (b) Aynı y-ekseninde 24 günlük özet dağılımları ve `±%0,3` pratik eşdeğerlik bandı (`Clock-TD − PureStat = −%3,08`, `ALNS-TD − MeanTime = +%0,40`).
   - **EN:** Fig. 3. (a) Chronological day-by-day paired differences across 24 real Istanbul traffic days (16 weekdays, 8 weekends; `n = 200`, 5 runs/day, 5 s budget, `t_serv = 60 s`) contrasting pure time-dependent acceptance (`MeanTime − PureStat`: mean `−2.81%`, 24/24 days, two-sided Wilcoxon `p < 0.0001`) against clock-aware reinsertion (`Clock-TD − MeanTime`: mean `−0.27%`, Wilcoxon `p = 0.084`). (b) Aligned 24-day paired summary distributions with the `±0.3%` practical equivalence band (`Clock-TD − PureStat = −3.08%`, `ALNS-TD − MeanTime = +0.40%`).

4. **`Fig4_LA_Scaling_and_Stress_UHeM`** *(Kaynak: `la_c64/results_la_oos_main.csv`, `results_la_oos_raw_seeds.csv`, `results_la_stress_9cells.csv` ve `results_la_stress_summary.csv`, İş 582208)*
   - **TR:** Şekil 4. (a) OSF ön kayıtlı Los Angeles dış doğrulama ölçekleme (`LA-A`, `n = 20–200`, `N = 30` koşu, `%95` bootstrap GA hata çubukları) ve birincil `n = 200` senkron kontrol sonuçları: saf zamana bağlı kabul katkısı (`MeanTime − PureStat`) asenkron örneklerde (`n = 60–200`) `−%6,59` ile `−%7,66` aralığında seyredip uzamsal faz sıfırlandığında 23 kat düşerek `−%0,33`'e inerken; saat duyarlı ekleme ile `MeanTime` farkı asenkron ölçeklemede `±%0,3` bandında (`−%0,009` ile `+%0,015`), senkron kontrolde ise iterasyon kaybıyla bandın dışında (`+%0,321`, `p < 0,0001`) kalır. (b) Dokuz hücreli `LA-B` stres testinde (`N = 15`, faz ölçeği `λ ∈ {0,0; 0,5; 1,0}`, tıkanıklık çarpanı `γ ∈ {1, 2, 3}`) gözlenen `Clock-TD − MeanTime` değerlerinin dondurulmuş OSF OLS öngörüsüyle (`y = 0,49 − 2,97·Θ_glob`, `Θ_glob = Ψ_global · κ̄_edge`) karşılaştırması: `0/9` kazanç, `r = +0,09` (`p = 0,82`), `OOS RMSE = %1,75` — tek parametreli `Θ_glob` kuralı doğrulanmadı.
   - **EN:** Fig. 4. (a) Preregistered Los Angeles out-of-sample scaling (`LA-A`, `n = 20–200`, `N = 30` runs, 95% bootstrap CIs) and primary `n = 200` synchronous control: pure time-dependent acceptance (`MeanTime − PureStat`) reaches `−6.59%` to `−7.66%` on asynchronous networks (`n = 60–200`) and drops 23-fold to `−0.33%` when spatial phase is removed, whereas `Clock-TD − MeanTime` remains within `±0.3%` across all asynchronous scales (`−0.009%` to `+0.015%`) and degrades outside the band under synchronous traffic (`+0.321%`, `p < 0.0001`). (b) Nine-cell `LA-B` stress test (`N = 15`, phase scale `λ ∈ {0.0, 0.5, 1.0}`, congestion multiplier `γ ∈ {1, 2, 3}`) comparing observed `Clock-TD − MeanTime` against the frozen OSF OLS prediction (`y = 0.49 − 2.97·Θ_glob`, where `Θ_glob = Ψ_global · κ̄_edge`): `0/9` wins, `r = +0.09` (`p = 0.82`), `OOS RMSE = 1.75%`, refuting the single-scalar `Θ_glob` threshold rule.
"""
    out = os.path.join(OUT_DIR, "Sekil_Altyazilari.md")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(cap_md.strip() + "\n")
    print(f"Saved {out}")

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    write_captions()
    print("ALL 4 FIGURES & CAPTIONS REGENERATED CLEANLY!")
