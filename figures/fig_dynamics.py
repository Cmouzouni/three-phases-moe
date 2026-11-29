"""
Three-phase dynamics figure for the MoE paper.
Plots gamma_eff vs training step with bootstrap CIs and phase annotations.

Data source: OLMoE-1B-7B trajectory (20 checkpoints), Table 1.
"""

# v1 SCRIPT, kept for reference. It hardcodes Table 1 instead of reading results/, mixes three
# pipelines in one line, and plots the released model at a nudged step (1350K). v2 uses
# figures/fig_dynamics_v2.py.
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

# ── rcParams: publication quality, single-column width ──────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
})

# ── Color palette ───────────────────────────────────────────────────────────
BLUE = "#1f77b4"       # main data line
PHASE1_BG = "#FDECEC"  # surge (warm red tint)
PHASE2_BG = "#EBF5EB"  # stabilization (green tint)
PHASE3_BG = "#EDF0FA"  # relaxation (blue tint)
PHASE1_TXT = "#B91C1C"
PHASE2_TXT = "#15803D"
PHASE3_TXT = "#1E40AF"
CI_COLOR = "#93C5FD"    # light blue for CI band

# ── Data from Table 1 ──────────────────────────────────────────────────────
# (step_in_K, gamma, ci_lo_or_None, ci_hi_or_None)
data = [
    # Phase 1 — Surge
    (5,    13.7, 13.3, 17.0),
    (10,   11.4, 10.1, 13.3),
    (15,   23.0, None, None),
    (20,   31.4, None, None),
    (25,   31.5, 28.4, 35.3),
    (30,   36.4, None, None),
    (35,   36.0, 33.1, 38.9),
    (40,   38.8, None, None),
    (50,   32.7, 32.1, 35.0),
    # Phase 2 — Stabilization
    (100,  27.2, 25.3, 29.9),
    (200,  24.3, 22.7, 28.0),
    (300,  28.0, 24.8, 30.0),
    (400,  26.6, 25.0, 28.4),
    # Phase 3 — Relaxation
    (500,  22.2, 21.1, 23.5),
    (600,  21.7, 20.1, 23.3),
    (750,  15.9, 14.0, 17.8),
    (900,  13.5, 11.3, 16.2),
    (1220, 10.2,  7.2, 12.2),
    (1350,  8.5,  6.7, 11.4),  # "Final" model, nudged right for visibility
]

steps   = np.array([d[0] for d in data], dtype=float)
gamma   = np.array([d[1] for d in data])
ci_lo   = np.array([d[2] if d[2] is not None else np.nan for d in data])
ci_hi   = np.array([d[3] if d[3] is not None else np.nan for d in data])

has_ci  = ~np.isnan(ci_lo)
no_ci   = np.isnan(ci_lo)

# ── Phase boundaries (in K steps) ──────────────────────────────────────────
PHASE1_END = 75     # surge ends
PHASE2_END = 450    # stabilization ends
XMIN, XMAX = 3, 1500

# ── Figure ──────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 2.5))  # single-column width ~3.5 in

# Phase background shading
ax.axvspan(XMIN, PHASE1_END, facecolor=PHASE1_BG, edgecolor="none", zorder=0)
ax.axvspan(PHASE1_END, PHASE2_END, facecolor=PHASE2_BG, edgecolor="none", zorder=0)
ax.axvspan(PHASE2_END, XMAX, facecolor=PHASE3_BG, edgecolor="none", zorder=0)

# CI band (interpolated for connected appearance)
ci_mask = has_ci
ax.fill_between(
    steps[ci_mask], ci_lo[ci_mask], ci_hi[ci_mask],
    color=CI_COLOR, alpha=0.55, edgecolor="none", zorder=1,
    label="95\% bootstrap CI",
)

# Main trajectory line
ax.plot(steps, gamma, '-', color=BLUE, linewidth=1.3, zorder=2)

# Filled circles (points with CI) — with legend entry
ax.plot(
    steps[has_ci], gamma[has_ci],
    'o', color=BLUE, markersize=3.5, markeredgewidth=0, zorder=3,
    label="with CI",
)

# Open circles (points without CI) — with legend entry
ax.plot(
    steps[no_ci], gamma[no_ci],
    'o', color=BLUE, markersize=3.5, markerfacecolor="white",
    markeredgecolor=BLUE, markeredgewidth=0.8, zorder=3,
    label="no CI (single fit)",
)

# Peak region bracket (steps 30K-40K)
peak_y = max(gamma[5:8]) + 1.5  # above the 30K-40K points
ax.annotate(
    "", xy=(30, peak_y), xytext=(40, peak_y),
    arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3", color="#888888", lw=0.7),
)
ax.text(np.sqrt(30*40), peak_y + 1.5, "peak region",
        fontsize=6, ha="center", color="#555555")

# ── Phase labels at top (using axes transform for y) ──────────────────────
# Use axes transform so labels sit at fixed position near top regardless of ylim
for x_center, label, color in [
    (np.sqrt(XMIN * PHASE1_END), "I. Surge", PHASE1_TXT),
    (np.sqrt(PHASE1_END * PHASE2_END), "II. Stabilization", PHASE2_TXT),
    (np.sqrt(PHASE2_END * XMAX) * 1.15, "III. Relaxation", PHASE3_TXT),
]:
    ax.annotate(
        label, xy=(x_center, 1.0), xycoords=("data", "axes fraction"),
        xytext=(0, 6), textcoords="offset points",
        fontsize=6.5, ha="center", va="bottom",
        color=color, fontweight="semibold",
        annotation_clip=False,
    )

# Thin vertical dashed lines at phase boundaries
for xb in [PHASE1_END, PHASE2_END]:
    ax.axvline(xb, color="#999999", linewidth=0.5, linestyle="--", zorder=1)

# ── Axes ────────────────────────────────────────────────────────────────────
ax.set_xscale("log")
ax.set_xlim(XMIN, XMAX)
ax.set_ylim(0, 44)

# Custom x-ticks for readability
xticks = [5, 10, 25, 50, 100, 200, 500, 1000]
ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.minorticks_off()

ax.set_xlabel("Training step (thousands)", fontsize=8)
ax.set_ylabel(r"$\gamma_{\mathrm{eff}}$")

# Remove top and right spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Legend — place in upper right where there's empty space after the peak
ax.legend(
    loc="upper right", frameon=True, framealpha=0.9,
    edgecolor="#cccccc", fancybox=False, borderpad=0.3,
    handletextpad=0.3, handlelength=1.0,
)

fig.tight_layout()

# ── Save ────────────────────────────────────────────────────────────────────
fig.savefig(OUTPUT_DIR / "fig_dynamics.pdf")
fig.savefig(OUTPUT_DIR / "fig_dynamics.png", dpi=300)
print(f"Saved: {OUTPUT_DIR / 'fig_dynamics.pdf'}")
print(f"Saved: {OUTPUT_DIR / 'fig_dynamics.png'}")
plt.close(fig)
