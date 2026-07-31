"""
Feed-Forward Network + RMSNorm — waxalNLP TTS

• RMSNorm   : normalisation légère sans calcul de moyenne (style LLaMA)
• SwiGLUFFN : FFN(x) = (W1·x ⊙ SiLU(W3·x)) · W2  (3 projections, sans biais)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Plus léger que LayerNorm (pas de soustraction de la moyenne).
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        # x : (..., d_model)
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


class SwiGLUFFN(nn.Module):
    """
    SwiGLU Feed-Forward Network.

    FFN(x) = (W1·x ⊙ SiLU(W3·x)) · W2

    Pas de biais (comme LLaMA/Mistral). Le ffn_dim effectif est réduit pour
    maintenir le nombre de paramètres comparable à un FFN classique 4×d_model.
    """

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, ffn_dim, bias=False)   # gate
        self.w3 = nn.Linear(d_model, ffn_dim, bias=False)   # up
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)   # down
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))
