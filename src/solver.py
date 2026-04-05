"""Discrete-time MFG solver for MoE routing (Algorithm 1).

Policy iteration on the expert simplex:
  1. Backward pass: compute value function v_l for each layer, given frozen μ
  2. Forward pass:  compute optimal policy π*_l, propagate population μ
  3. Check convergence: max_l ||μ^{k+1}_l - μ^k_l||_1 < ε

For single-layer MoE (L=1), the forward-backward reduces to a
fixed-point iteration on the simplex Δ_M.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from tqdm import trange

from moe.params import MoEMFGParams
from moe.costs import MoECostStructure, CongestionType


@dataclass
class MoESolverResult:
    """Result of the MoE routing MFG solver."""
    v_flow: np.ndarray          # (L, M) value function per layer
    mu_flow: np.ndarray         # (L, M) population distribution per layer
    pi_flow: np.ndarray         # (L, M) optimal policy per layer
    converged: bool
    n_iterations: int
    convergence_history: list[float]


def _backward_pass(
    costs: MoECostStructure,
    mu_flow: np.ndarray,
    L: int,
) -> np.ndarray:
    """Backward pass: compute value function from layer L to 1.

    v_{L}(i) = 0  (terminal condition)
    v_l(i) = coupling_cost(i, μ_l) + Σ_j π*_l(j) v_{l+1}(j)

    where π*_l is the optimal policy at layer l given μ_l and v_{l+1}.

    Returns:
        v_flow: shape (L, M), value function at each layer.
    """
    M = costs.M
    v_flow = np.zeros((L, M))

    # backward from L-1 to 0
    for l in range(L - 1, -1, -1):
        mu_l = mu_flow[l]
        v_next = v_flow[l + 1] if l + 1 < L else np.zeros(M)

        # value = coupling cost + expected continuation
        coupling = costs.coupling_cost_vector(mu_l)
        pi_l = costs.optimal_policy(mu_l, v_next)
        continuation = np.dot(pi_l, v_next)

        v_flow[l] = coupling + continuation

    return v_flow


def _forward_pass(
    costs: MoECostStructure,
    mu_flow_old: np.ndarray,
    v_flow: np.ndarray,
    L: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward pass: compute optimal policies and propagate population.

    For single-layer (L=1): the equilibrium condition is μ = π*(μ).
    The new μ is the optimal policy given the old μ.

    For multi-layer (L>1): the first layer's μ is the policy given
    the old μ, and subsequent layers propagate via transport:
        μ_{l+1} = π*_l  (in mean-field limit, load = policy)

    Returns:
        mu_flow_new: shape (L, M), updated population distribution.
        pi_flow: shape (L, M), optimal policy at each layer.
    """
    M = costs.M
    mu_flow_new = np.zeros((L, M))
    pi_flow = np.zeros((L, M))

    for l in range(L):
        mu_l = mu_flow_old[l]
        v_next = v_flow[l + 1] if l + 1 < L else np.zeros(M)

        pi_l = costs.optimal_policy(mu_l, v_next)
        pi_flow[l] = pi_l

        # The new population at this layer IS the policy
        # (self-consistency: load = routing decisions)
        mu_flow_new[l] = pi_l

        # For multi-layer, propagate to next layer
        if l + 1 < L:
            mu_flow_old[l + 1] = pi_l

    return mu_flow_new, pi_flow


def solve_moe_mfg(
    params: MoEMFGParams,
    q: np.ndarray,
    mu_0: np.ndarray | None = None,
    L: int = 1,
    max_iter: int = 200,
    tol: float = 1e-8,
    damping: float | None = None,
    congestion: CongestionType = CongestionType.LINEAR,
    verbose: bool = True,
) -> MoESolverResult:
    """Solve the MoE routing MFG via policy iteration.

    For L=1 (single layer), this finds the self-consistent equilibrium:
    the population μ such that the optimal policy π*(μ) produces μ.

    For L>1 (multi-layer), this solves the coupled forward-backward
    system across all layers.

    Args:
        params: MoE MFG parameters.
        q: expert quality vector, shape (M,) for single-layer
           or (L, M) for multi-layer.
        mu_0: initial population distribution, shape (M,).
              Defaults to uniform.
        L: number of MoE layers.
        max_iter: maximum policy iterations.
        tol: convergence tolerance (L1 norm on μ).
        damping: relaxation α ∈ (0,1]. μ_new = α μ_raw + (1-α) μ_old.
              None = adaptive: min(0.5, λ/(λ+γ)).
        congestion: type of congestion function.
        verbose: print progress.

    Returns:
        MoESolverResult with equilibrium (v, μ, π).
    """
    M = params.M
    assert len(q.shape) == 1 and len(q) == M, f"q must be shape ({M},), got {q.shape}"

    if mu_0 is None:
        mu_0 = np.ones(M) / M

    costs = MoECostStructure(params, q, congestion)

    # initialize: uniform population at all layers
    mu_flow = np.tile(mu_0, (L, 1))   # (L, M)

    # Adaptive damping: high γ creates strong feedback that causes
    # oscillation. Scale damping inversely with γ to stabilize.
    if damping is None:
        damping = min(0.5, params.lam / (params.lam + params.gamma + 1e-10))
        damping = max(damping, 0.005)  # floor to avoid zero progress

    convergence_history: list[float] = []
    iterator = trange(max_iter, desc="MoE-MFG solver", disable=not verbose)

    for k in iterator:
        # backward pass
        v_flow = _backward_pass(costs, mu_flow, L)

        # forward pass
        mu_flow_new, pi_flow = _forward_pass(costs, mu_flow.copy(), v_flow, L)

        # convergence check: max over layers of L1 distance
        gap = float(np.max(np.sum(np.abs(mu_flow_new - mu_flow), axis=1)))
        convergence_history.append(gap)

        if verbose:
            iterator.set_postfix(gap=f"{gap:.2e}")

        # damped update
        mu_flow = damping * mu_flow_new + (1.0 - damping) * mu_flow

        if gap < tol:
            # final pass with converged μ
            v_flow = _backward_pass(costs, mu_flow, L)
            _, pi_flow = _forward_pass(costs, mu_flow.copy(), v_flow, L)
            return MoESolverResult(
                v_flow=v_flow,
                mu_flow=mu_flow,
                pi_flow=pi_flow,
                converged=True,
                n_iterations=k + 1,
                convergence_history=convergence_history,
            )

    # did not converge — return best result
    v_flow = _backward_pass(costs, mu_flow, L)
    _, pi_flow = _forward_pass(costs, mu_flow.copy(), v_flow, L)
    return MoESolverResult(
        v_flow=v_flow,
        mu_flow=mu_flow,
        pi_flow=pi_flow,
        converged=False,
        n_iterations=max_iter,
        convergence_history=convergence_history,
    )
