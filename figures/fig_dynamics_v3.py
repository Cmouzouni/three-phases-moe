"""Figure 1 of paper v2 (final): the published estimator against shift-invariant fits, and routing
statistics, across the 14 OLMoE-1B-7B checkpoints. Reads results/exp13_invariant_refit.json and
results/exp13_routing_stats.json. The released model has no step number and is drawn at X_FINAL.

Usage: python figures/fig_dynamics_v3.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
refit = json.loads((ROOT / "results/exp13_invariant_refit.json").read_text())["checkpoints"]
rstat = json.loads((ROOT / "results/exp13_routing_stats.json").read_text())["checkpoints"]
X_FINAL = 1900


def step(ck):
    return X_FINAL if ck == "main" else int(ck.split("-")[0][4:]) / 1000


cks = list(refit); x = np.array([step(c) for c in cks])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))

ax = axes[0]
pub = [refit[c]["avg"]["gamma_published"] for c in cks]
raw = [refit[c]["bootstrap"]["gamma_fp_raw"]["point"] for c in cks]
rlo = [refit[c]["bootstrap"]["gamma_fp_raw"]["pct_ci"][0] for c in cks]
rhi = [refit[c]["bootstrap"]["gamma_fp_raw"]["pct_ci"][1] for c in cks]
kap = [refit[c]["bootstrap"]["kappa_joint"]["point"] for c in cks]
ax.plot(x, pub, "o-", color="#b2182b", ms=3.5, lw=1.2, label=r"normalised ($q/\overline{|q|}$)")
ax.plot(x, raw, "s-", color="#2166ac", ms=3.5, lw=1.2, label=r"raw logits, $\lambda=1$")
ax.fill_between(x, rlo, rhi, color="#2166ac", alpha=0.18, lw=0)
ax.plot(x, kap, "^-", color="#4d4d4d", ms=3.5, lw=1.0, label=r"joint fit, $\kappa$")
ax.set_xscale("log"); ax.set_ylabel(r"fitted congestion $\hat\gamma$"); ax.set_title("(a) congestion fits", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="center right")

ax = axes[1]
tau = [refit[c]["bootstrap"]["tau_joint"]["point"] for c in cks]
tlo = [refit[c]["bootstrap"]["tau_joint"]["pct_ci"][0] for c in cks]
thi = [refit[c]["bootstrap"]["tau_joint"]["pct_ci"][1] for c in cks]
ax.plot(x, tau, "o-", color="#2166ac", ms=3.5, lw=1.2, label=r"joint fit, $\tau$")
ax.fill_between(x, tlo, thi, color="#2166ac", alpha=0.18, lw=0)
ax.axhline(1.0, color="0.5", lw=0.7, ls="--")
ax.text(5.5, 1.003, r"$\tau = 1$: softmax of the mean logit", fontsize=7, color="0.35", va="bottom")
ax.set_xscale("log"); ax.set_ylabel(r"inverse temperature $\tau$"); ax.set_title("(b) what the loads identify", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="upper right")

ax = axes[2]
for key, lab, col in [("mean_abs_q", r"$\overline{|q|}$ (normaliser of the v1 estimator)", "#b2182b"),
                      ("spread", "spread of mean logit across experts", "#2166ac"),
                      ("token_std", "per-token logit spread", "#4d4d4d")]:
    ax.plot(x, [rstat[c]["avg"][key] for c in cks], "o-", ms=3, lw=1.1, color=col, label=lab)
ax.set_xscale("log"); ax.set_ylabel("gate-logit scale"); ax.set_title("(c) gate-logit statistics", fontsize=9)
ax.legend(frameon=False, fontsize=7.5, loc="upper center")

for ax in axes:
    ax.axvline(1500, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("training step (thousands; final model at right)")
    ax.set_xticks([5, 10, 50, 100, 500, X_FINAL]); ax.set_xticklabels(["5", "10", "50", "100", "500", "final"])
fig.tight_layout()
fig.savefig(ROOT / "paper/fig_dynamics.pdf", bbox_inches="tight")
print("wrote paper/fig_dynamics.pdf")
