"""Cost structure for the MoE routing MFG.

Running cost: l(i, μ) = -β q_i + γ F(μ_i)
Control cost: λ KL(π || uniform)
Optimal policy: π_i = softmax((β q_i - γ F'(μ_i) - v_next_i) / λ)

All functions operate on dense M-dimensional numpy arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from moe.params import MoEMFGParams


class CongestionType(Enum):
    """Type of congestion function F(μ)."""
    LINEAR = "linear"         # F(x) = x,       F'(x) = 1
    QUADRATIC = "quadratic"   # F(x) = x²,      F'(x) = 2x
    ENTROPIC = "entropic"     # F(x) = x log x,  F'(x) = 1 + log x


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    x = logits - logits.max()
    e = np.exp(x)
    return e / e.sum()


def top_k_softmax(logits: np.ndarray, k: int) -> np.ndarray:
    """Softmax restricted to top-k entries; others set to zero.

    Models the top-k routing constraint: each token is dispatched
    to exactly k experts.
    """
    M = len(logits)
    if k >= M:
        return softmax(logits)
    # find top-k indices
    top_idx = np.argpartition(logits, -k)[-k:]
    restricted = np.full(M, -np.inf)
    restricted[top_idx] = logits[top_idx]
    return softmax(restricted)


class MoECostStructure:
    """Cost functions for single-layer MoE routing as MFG.

    At each layer, N tokens choose among M experts.
    The cost for token at expert i given population μ:

        l(i, μ) = -β q_i  +  γ F(μ_i)

    The control cost (entropy regularization):

        C(π) = λ Σ_i π_i log(M π_i)  =  λ KL(π || uniform)

    The optimal policy minimizes expected cost + control cost:

        π*_i ∝ exp((β q_i - γ F'(μ_i) - v_next_i) / λ)

    where v_next_i is the continuation value from downstream layers.
    """

    def __init__(
        self,
        params: MoEMFGParams,
        q: np.ndarray,
        congestion: CongestionType = CongestionType.LINEAR,
    ) -> None:
        self.params = params
        self.q = q                    # (M,) expert quality
        self.M = params.M
        self.congestion = congestion

    def F(self, mu_i: float | np.ndarray) -> float | np.ndarray:
        """Congestion function F(μ_i)."""
        if self.congestion == CongestionType.LINEAR:
            return mu_i
        elif self.congestion == CongestionType.QUADRATIC:
            return mu_i**2
        else:  # ENTROPIC
            safe = np.maximum(mu_i, 1e-15)
            return safe * np.log(safe)

    def F_prime(self, mu_i: float | np.ndarray) -> float | np.ndarray:
        """Congestion marginal cost F'(μ_i)."""
        if self.congestion == CongestionType.LINEAR:
            return np.ones_like(mu_i) if isinstance(mu_i, np.ndarray) else 1.0
        elif self.congestion == CongestionType.QUADRATIC:
            return 2.0 * mu_i
        else:  # ENTROPIC
            safe = np.maximum(mu_i, 1e-15)
            return 1.0 + np.log(safe)

    def quality_cost_vector(self) -> np.ndarray:
        """Expert quality reward: -β q_i for all experts, shape (M,)."""
        return -self.params.beta * self.q

    def congestion_cost_vector(self, mu: np.ndarray) -> np.ndarray:
        """Congestion penalty: γ F(μ_i) for all experts, shape (M,)."""
        return self.params.gamma * self.F(mu)

    def coupling_cost_vector(self, mu: np.ndarray) -> np.ndarray:
        """Total per-expert cost excluding control: -β q + γ F(μ), shape (M,)."""
        return self.quality_cost_vector() + self.congestion_cost_vector(mu)

    def optimal_policy(
        self, mu: np.ndarray, v_next: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute optimal routing policy π*(μ, v_next).

        π*_i ∝ exp((β q_i - γ F'(μ_i) - v_next_i) / λ)

        For single-layer (no continuation value), set v_next=None.

        Args:
            mu: current population distribution, shape (M,).
            v_next: continuation value from next layer, shape (M,) or None.

        Returns:
            pi: optimal policy, shape (M,). Sums to 1.
        """
        lam = self.params.lam
        logits = (self.params.beta * self.q - self.params.gamma * self.F(mu)) / lam
        if v_next is not None:
            logits -= v_next / lam
        k = self.params.k
        if k > 0 and k < self.M:
            return top_k_softmax(logits, k)
        return softmax(logits)

    def control_cost(self, pi: np.ndarray) -> float:
        """KL divergence from uniform: λ Σ_i π_i log(M π_i)."""
        safe = pi[pi > 1e-15]
        return self.params.lam * np.sum(safe * np.log(self.M * safe))

    def total_cost(self, mu: np.ndarray, pi: np.ndarray) -> float:
        """Total expected cost for a token following policy π given population μ.

        J(π, μ) = Σ_i π_i [-β q_i + γ F(μ_i)] + λ KL(π || uniform)
        """
        coupling = self.coupling_cost_vector(mu)
        return float(np.dot(pi, coupling)) + self.control_cost(pi)

    def social_cost(self, mu: np.ndarray) -> float:
        """Social cost: Σ_i [-q_i μ_i + γ μ_i F(μ_i)].

        This is the total cost when π = μ (self-consistent equilibrium).
        Does not include control cost (which is a regularizer).
        """
        return float(np.sum(-self.params.beta * self.q * mu
                            + self.params.gamma * mu * self.F(mu)))
