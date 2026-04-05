"""Data structures for the MoE routing MFG.

MoEMFGParams: mechanism-design parameters for the MoE congestion game.
MoEConfig: model configuration extracted from HuggingFace MoE models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MoEMFGParams:
    """Mechanism-design parameters for the MoE routing MFG.

    The MoE routing game has M experts and a batch of N tokens.
    Each token chooses (top-k) experts to maximize quality minus congestion.

    Parameters θ = (M, k, γ, β, λ):
        M: number of experts
        k: top-k routing (number of experts per token)
        gamma: congestion/balance coefficient (anti-herding strength)
        beta: expert quality weight
        lam: control cost weight (entropy regularization / KL from uniform)
    """
    M: int = 8
    k: int = 0        # top-k routing; 0 = unconstrained (k=M)
    gamma: float = 0.0
    beta: float = 1.0
    lam: float = 1.0


@dataclass
class MoEConfig:
    """Model configuration for a pretrained MoE model.

    Extracted from HuggingFace model configs. Used to map real models
    to MFG parameters.
    """
    model_name: str
    num_experts: int
    num_experts_per_tok: int
    num_moe_layers: int
    num_total_layers: int
    aux_loss_alpha: float = 0.0
    has_bias_update: bool = False
    hidden_dim: int = 0

    def to_mfg_params(self, gamma: float | None = None) -> MoEMFGParams:
        """Convert model config to MFG parameters.

        If gamma is not specified, infers it from aux_loss_alpha:
            alpha * N ≈ gamma (first-order equivalence from C1)
        We use alpha directly since N cancels in the per-token cost.
        """
        return MoEMFGParams(
            M=self.num_experts,
            k=self.num_experts_per_tok,  # actual top-k from model config
            gamma=gamma if gamma is not None else self.aux_loss_alpha,
            beta=1.0,
            lam=1.0,
        )


# Standard model configurations

MIXTRAL_8x7B = MoEConfig(
    model_name="mistralai/Mixtral-8x7B-Instruct-v0.1",
    num_experts=8,
    num_experts_per_tok=2,
    num_moe_layers=32,
    num_total_layers=32,
    aux_loss_alpha=0.01,
    hidden_dim=4096,
)

OLMOE_1B_7B = MoEConfig(
    model_name="allenai/OLMoE-1B-7B-0924",
    num_experts=64,
    num_experts_per_tok=8,
    num_moe_layers=16,
    num_total_layers=16,
    aux_loss_alpha=0.01,
    hidden_dim=2048,
)

DEEPSEEK_V3 = MoEConfig(
    model_name="deepseek-ai/DeepSeek-V3",
    num_experts=256,
    num_experts_per_tok=8,
    num_moe_layers=61,
    num_total_layers=61,
    aux_loss_alpha=0.0,  # loss-free balancing (bias updates only)
    has_bias_update=True,
    hidden_dim=7168,
)

ALL_CONFIGS = {
    "mixtral": MIXTRAL_8x7B,
    "olmoe": OLMOE_1B_7B,
    "deepseek_v3": DEEPSEEK_V3,
}


def synthetic_quality(M: int, spread: float = 1.0, seed: int = 42) -> np.ndarray:
    """Generate synthetic expert quality vector.

    Models heterogeneous expert quality where some experts are
    better than others. q_i ~ Uniform(1-spread/2, 1+spread/2).

    Args:
        M: number of experts.
        spread: quality range (B_0 = spread).
        seed: random seed.

    Returns:
        q: shape (M,), expert quality scores.
    """
    rng = np.random.default_rng(seed)
    return 1.0 + spread * (rng.random(M) - 0.5)
