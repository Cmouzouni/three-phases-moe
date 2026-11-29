"""
Figure 1 (v2): gamma_eff across OLMoE-1B-7B training.

Unlike the v1 script (fig_dynamics.py, kept for reference), this one reads the
released result files rather than hardcoding Table 1, and it keeps the two
series apart because they come from different pipelines:

  main series   results/exp11b_dynamics_scaled.json  (14 checkpoints, 50 texts /
                673 tokens, 40-point grid, percentile CIs from 50 bootstrap
                replicates over texts)
  dense series  results/olmoe_dense_results.json["dense_0924"]  (6 checkpoints,
                30 texts / 343 tokens, 40-point grid, no CIs)

The released ("main") model has no training step in its checkpoint name. It is
drawn at the right edge, past a visible axis gap, and labelled "final".
No phase shading: v2 does not claim three phases (see the paper, Sec. 3.3).
"""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "fig_dynamics.pdf"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Computer Modern Roman", "Times New Roman", "Times"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "axes.linewidth": 0.6,
})
BLUE, GREY, CI = "#1f77b4", "#6b7280", "#93C5FD"


def step_k(name: str) -> float:
    m = re.match(r"step(\d+)", name)
    return int(m.group(1)) / 1000 if m else np.nan


main = json.load(open(ROOT / "results" / "exp11b_dynamics_scaled.json"))
dense = json.load(open(ROOT / "results" / "olmoe_dense_results.json"))["dense_0924"]

ms = [(step_k(r["checkpoint"]), r["avg_gamma_eff"], *r["gamma_eff_ci"]) for r in main if r["checkpoint"] != "main"]
final = [r for r in main if r["checkpoint"] == "main"][0]
ds = sorted((step_k(r["revision"]), r["avg_gamma_eff"]) for r in dense)

x = np.array([m[0] for m in ms]); y = np.array([m[1] for m in ms])
lo = np.array([m[2] for m in ms]); hi = np.array([m[3] for m in ms])
X_FINAL = 1900  # drawing position only; not a training step

fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.fill_between(x, lo, hi, color=CI, alpha=0.55, lw=0, zorder=1,
                label="95% percentile CI (texts)")
ax.plot(x, y, "-o", color=BLUE, ms=3.2, lw=1.2, zorder=3, label="main series (50 texts)")
ax.errorbar([X_FINAL], [final["avg_gamma_eff"]],
            yerr=[[final["avg_gamma_eff"] - final["gamma_eff_ci"][0]],
                  [final["gamma_eff_ci"][1] - final["avg_gamma_eff"]]],
            fmt="o", color=BLUE, ms=3.2, capsize=1.5, lw=0.8, zorder=3)
ax.plot([m[0] for m in ds], [m[1] for m in ds], "s", ms=3.0, mfc="white", mec=GREY,
        mew=0.8, zorder=2, label="dense series (30 texts, no CI)")

ax.set_xscale("log")
ax.set_xlim(3, 2600)
ax.axvline(1500, color="#d1d5db", lw=0.6, ls=(0, (2, 2)), zorder=0)
ax.set_xticks([5, 10, 50, 100, 500, 1000, X_FINAL])
ax.set_xticklabels(["5K", "10K", "50K", "100K", "500K", "1M", "final"])
ax.set_xlabel("Training step")
ax.set_ylabel(r"$\gamma_{\mathrm{eff}}$ (layer average)")
ax.set_ylim(0, 46)
ax.legend(loc="lower center", bbox_to_anchor=(0.56, 0.0), frameon=False, handlelength=1.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(OUT)
print("written", OUT)
print("main series:", [(m[0], round(m[1], 2)) for m in ms], "final:", round(final["avg_gamma_eff"], 2))
print("dense series:", ds)
