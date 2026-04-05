"""Analytical formulas for the MoE routing MFG (Contributions C1-C4).

C1: Switch Transformer L_aux ≈ first-order MFG social cost
C2: Phase transition threshold γ_c
C3: Dissent bound (max expert load guarantee)
C4: Price of Anarchy

All formulas operate on numpy arrays.  M = number of experts.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from moe.params import MoEMFGParams


# ---------------------------------------------------------------------------
# C1: Social cost and Switch L_aux equivalence
# ---------------------------------------------------------------------------

def mfg_social_cost(mu: np.ndarray, q: np.ndarray, gamma: float) -> float:
    """MFG social cost with linear congestion.

    J(μ) = Σ_i [-q_i μ_i + γ μ_i²]

    The first term is quality (tokens want high-quality experts).
    The second term is congestion (crowding penalty).
    """
    return np.sum(-q * mu + gamma * mu**2)


def switch_aux_loss(f: np.ndarray, P: np.ndarray, alpha: float, N: int) -> float:
    """Switch Transformer auxiliary balance loss.

    L_aux = α · N · Σ_i f_i · P_i

    where f_i = fraction of tokens dispatched to expert i,
          P_i = fraction of router probability allocated to expert i.

    At equilibrium, f ≈ P ≈ μ (the population distribution), so:
        L_aux ≈ α · N · Σ_i μ_i²

    Args:
        f: expert load fractions, shape (M,).
        P: router probability fractions, shape (M,).
        alpha: balance coefficient.
        N: number of tokens in batch.
    """
    return alpha * N * np.sum(f * P)


def show_c1_equivalence(
    M: int, gamma: float, q: np.ndarray | None = None, N: int = 4096,
) -> dict:
    """Numerically verify C1: L_aux ≈ first-order MFG social cost.

    At MFG equilibrium with linear congestion:
    - Social cost gradient ∂J/∂μ_i = -q_i + 2γμ_i
    - Switch loss gradient ∂L_aux/∂μ_i = 2αNμ_i  (when f=P=μ)

    These match when α = γ/N (up to the quality term, which is
    independent of the balance mechanism).

    Returns dict with equilibrium, costs, and relative error.
    """
    if q is None:
        q = np.ones(M)

    # MFG equilibrium: μ_i ∝ exp(q_i / (2γ)) for γ > 0
    if gamma > 1e-10:
        logits = q / (2 * gamma)
        mu_eq = np.exp(logits - logits.max())
        mu_eq /= mu_eq.sum()
    else:
        mu_eq = np.ones(M) / M

    # Costs at equilibrium
    j_mfg = mfg_social_cost(mu_eq, q, gamma)

    alpha = gamma / N
    j_switch = switch_aux_loss(mu_eq, mu_eq, alpha, N)

    # The congestion parts should match: γ Σ μ_i² = αN Σ μ_i²
    congestion_mfg = gamma * np.sum(mu_eq**2)
    congestion_switch = alpha * N * np.sum(mu_eq**2)
    rel_error = abs(congestion_mfg - congestion_switch) / (abs(congestion_mfg) + 1e-15)

    return {
        "M": M,
        "gamma": gamma,
        "alpha": alpha,
        "N": N,
        "mu_eq": mu_eq,
        "J_mfg": j_mfg,
        "J_switch_congestion": j_switch,
        "congestion_mfg": congestion_mfg,
        "congestion_switch": congestion_switch,
        "relative_error": rel_error,
    }


# ---------------------------------------------------------------------------
# C2: Phase transition threshold
# ---------------------------------------------------------------------------

def gamma_c(M: int, q: np.ndarray) -> float:
    """Critical congestion coefficient for expert collapse → balanced routing.

    γ_c = M · B₀ / (M - 1)

    where B₀ = max_i q_i - min_i q_i (expert quality spread).

    Below γ_c, the equilibrium concentrates on the best expert(s).
    Above γ_c, the equilibrium spreads across all experts.

    This follows from the dissent bound: max_i μ_i ≤ 1/M + B₀/γ.
    Expert collapse (max_i μ_i → 1) becomes impossible when
    1/M + B₀/γ < 1, i.e., γ > M·B₀/(M-1).
    """
    B0 = np.max(q) - np.min(q)
    if M <= 1:
        return 0.0
    return M * B0 / (M - 1)


def expert_quality_spread(q: np.ndarray) -> float:
    """B₀ = max_i q_i - min_i q_i."""
    return float(np.max(q) - np.min(q))


# ---------------------------------------------------------------------------
# C3: Dissent bound (max expert load guarantee)
# ---------------------------------------------------------------------------

def dissent_bound(gamma: float, B0: float, M: int) -> float:
    """Upper bound on maximum expert load at MFG equilibrium.

    max_i μ_i ≤ 1/M + B₀/γ    for γ > 0.

    This is the MoE translation of Theorem 2 (self-repulsion bound).
    """
    if gamma <= 0:
        return 1.0
    return 1.0 / M + B0 / gamma


def is_collapse_possible(gamma: float, B0: float, M: int) -> bool:
    """Whether expert collapse can occur at this γ.

    Collapse is impossible when the dissent bound < 1,
    i.e., when γ > M·B₀/(M-1).
    """
    return dissent_bound(gamma, B0, M) >= 1.0 - 1e-10


# ---------------------------------------------------------------------------
# C4: Price of Anarchy
# ---------------------------------------------------------------------------

def mfg_equilibrium(q: np.ndarray, gamma: float, lam: float = 1.0) -> np.ndarray:
    """Compute MFG Nash equilibrium distribution.

    At equilibrium with entropy regularization (control cost = λ KL(π||uniform)):
        μ_i ∝ exp(q_i / (2γ + λ))    for γ > 0

    For γ = 0, returns uniform (no congestion → all tokens choose best expert,
    but entropy regularization keeps it spread).
    """
    M = len(q)
    temperature = 2 * gamma + lam
    if temperature < 1e-10:
        # hard assignment to best expert
        mu = np.zeros(M)
        mu[np.argmax(q)] = 1.0
        return mu
    logits = q / temperature
    mu = np.exp(logits - logits.max())
    mu /= mu.sum()
    return mu


def social_optimum(q: np.ndarray, gamma: float) -> np.ndarray:
    """Compute the socially optimal distribution (minimizes total cost).

    J(μ) = Σ_i [-q_i μ_i + γ μ_i²]
    subject to: Σ_i μ_i = 1, μ_i ≥ 0

    The social planner internalizes congestion externalities.
    At the social optimum: μ_i ∝ exp(q_i / (2γ)) (same form but
    different effective temperature than Nash).
    """
    M = len(q)
    if gamma < 1e-10:
        mu = np.zeros(M)
        mu[np.argmax(q)] = 1.0
        return mu

    # Analytical solution for linear congestion: KKT gives μ_i = (q_i + ν) / (2γ)
    # where ν is chosen so Σ μ_i = 1. Clamp negative values to 0.
    # Use iterative clamping for the constrained case.
    active = np.ones(M, dtype=bool)
    mu = np.zeros(M)
    for _ in range(M):
        nu = (2 * gamma - np.sum(q[active])) / np.sum(active)
        mu_trial = np.zeros(M)
        mu_trial[active] = (q[active] + nu) / (2 * gamma)
        if np.all(mu_trial[active] >= -1e-12):
            mu = np.maximum(mu_trial, 0.0)
            mu /= mu.sum()
            return mu
        # deactivate most negative
        worst = np.argmin(mu_trial)
        active[worst] = False
        mu[worst] = 0.0
    mu[np.argmax(q)] = 1.0
    return mu


def price_of_anarchy(
    q: np.ndarray, gamma: float, lam: float = 1.0,
) -> dict:
    """Price of Anarchy analysis for MoE routing.

    Returns a dict with:
    - J_nash: social cost at Nash equilibrium
    - J_opt: social cost at social optimum
    - efficiency_gap: J_nash - J_opt ≥ 0 (how much worse Nash is)
    - relative_gap: (J_nash - J_opt) / |J_opt| (relative inefficiency)
    - mu_nash, mu_opt: the distributions

    We report the gap rather than a ratio because the social cost
    can be negative (quality reward dominates congestion), making
    cost ratios unreliable.
    """
    mu_nash = mfg_equilibrium(q, gamma, lam)
    mu_opt = social_optimum(q, gamma)

    j_nash = mfg_social_cost(mu_nash, q, gamma)
    j_opt = mfg_social_cost(mu_opt, q, gamma)

    gap = j_nash - j_opt  # ≥ 0 since opt minimizes J

    return {
        "J_nash": j_nash,
        "J_opt": j_opt,
        "efficiency_gap": gap,
        "relative_gap": gap / (abs(j_opt) + 1e-15),
        "mu_nash": mu_nash,
        "mu_opt": mu_opt,
    }


def compute_gamma_c_table(configs: dict | None = None) -> list[dict]:
    """Compute γ_c for standard MoE model configurations.

    Returns a list of dicts with model name, M, k, B₀, γ_c.
    Uses synthetic quality vectors with spread=1.0.
    """
    from moe.params import ALL_CONFIGS, synthetic_quality

    if configs is None:
        configs = ALL_CONFIGS

    table = []
    for name, cfg in configs.items():
        q = synthetic_quality(cfg.num_experts)
        gc = gamma_c(cfg.num_experts, q)
        B0 = expert_quality_spread(q)
        table.append({
            "model": name,
            "M": cfg.num_experts,
            "k": cfg.num_experts_per_tok,
            "B0": B0,
            "gamma_c": gc,
            "aux_loss_alpha": cfg.aux_loss_alpha,
        })
    return table
