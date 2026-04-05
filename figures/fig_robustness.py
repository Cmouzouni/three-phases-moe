"""Robustness figure: γ_eff trajectory under 4 quality estimators."""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent
RESULTS = OUTPUT_DIR.parent / "results" / "exp12_quality_robustness.json"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
})

with open(RESULTS) as f:
    data = json.load(f)

# Ordered checkpoints
step_map = {
    "step5000-tokens20B": 5,
    "step10000-tokens41B": 10,
    "step25000-tokens104B": 25,
    "step35000-tokens146B": 35,
    "step50000-tokens209B": 50,
    "step100000-tokens419B": 100,
    "step200000-tokens838B": 200,
    "step300000-tokens1258B": 300,
    "step400000-tokens1677B": 400,
    "step500000-tokens2097B": 500,
    "step600000-tokens2516B": 600,
    "step750000-tokens3145B": 750,
    "step900000-tokens3774B": 900,
}

ckpts = [c for c in step_map if c in data]
steps = [step_map[c] for c in ckpts]

estimators = [
    ("mean", "Mean (default)", "#1f77b4", "-", "o", 1.4),
    ("median", "Median", "#ff7f0e", "--", "s", 1.0),
    ("trimmed", "Trimmed mean", "#2ca02c", "-.", "^", 1.0),
    ("split_half", "Split-half", "#d62728", ":", "D", 1.0),
]

fig, ax = plt.subplots(figsize=(3.5, 2.5))

for est_key, label, color, ls, marker, lw in estimators:
    vals = [data[c][est_key] for c in ckpts]
    ax.plot(steps, vals, ls, color=color, linewidth=lw, marker=marker,
            markersize=3, markeredgewidth=0.5, label=label, zorder=2)

ax.set_xscale("log")
ax.set_xlim(3, 1100)
ax.set_ylim(0, 44)

xticks = [5, 10, 25, 50, 100, 200, 500, 1000]
ax.set_xticks(xticks)
ax.set_xticklabels([str(x) for x in xticks])
ax.minorticks_off()

ax.set_xlabel("Training step (thousands)", fontsize=8)
ax.set_ylabel(r"$\gamma_{\mathrm{eff}}$")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Correlations annotation
corrs = []
mean_vals = [data[c]["mean"] for c in ckpts]
for est_key, label, _, _, _, _ in estimators[1:]:
    alt_vals = [data[c][est_key] for c in ckpts]
    corrs.append(np.corrcoef(mean_vals, alt_vals)[0, 1])
corr_text = f"$r$ vs mean: {corrs[0]:.2f}, {corrs[1]:.2f}, {corrs[2]:.2f}"
ax.text(0.97, 0.03, corr_text, transform=ax.transAxes, fontsize=6,
        ha="right", va="bottom", color="#666666")

ax.legend(loc="upper left", frameon=True, framealpha=0.9,
          edgecolor="#cccccc", fancybox=False, borderpad=0.3,
          handletextpad=0.3, handlelength=1.5)

fig.tight_layout()

fig.savefig(OUTPUT_DIR / "fig_robustness.pdf")
fig.savefig(OUTPUT_DIR / "fig_robustness.png", dpi=300)
print(f"Saved: {OUTPUT_DIR / 'fig_robustness.pdf'}")
plt.close(fig)
