"""
Grouped Query Attention (GQA) — waxalNLP TTS

n_heads       : nombre de têtes Q  (ex: 4)
n_kv_heads    : nombre de têtes K/V (ex: 2)  → GQA ratio = n_heads / n_kv_heads

Chaque tête KV est partagée par (n_heads // n_kv_heads) têtes Q.
Cela réduit la mémoire du cache K/V d'un facteur 2× (ratio 2:1).

Supporte :
  • self-attention  (avec masque causal optionnel)
  • cross-attention  (Q vient de x, KV viennent de context)
  • RoPE sur Q et K (self-attention uniquement)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .embeddings import apply_rotary_emb


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """
    Broadcast les têtes KV vers n_heads têtes.

    Args:
        x: (B, n_kv_heads, T, head_dim)
        n_rep: n_heads // n_kv_heads
    Returns:
        (B, n_heads, T, head_dim)
    """
    if n_rep == 1:
        return x
    B, n_kv, T, hd = x.shape
    return (
        x.unsqueeze(2)
         .expand(B, n_kv, n_rep, T, hd)
         .reshape(B, n_kv * n_rep, T, hd)
    )


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention avec RoPE optionnel.

    Args:
        d_model     : dimension des embeddings
        n_heads     : nombre de têtes Q
        n_kv_heads  : nombre de têtes KV (doit diviser n_heads)
        dropout     : dropout sur les scores d'attention
        is_causal   : masque causal (pour self-attention de décodeur)
        use_rope    : applique RoPE sur Q et K (self-attention uniquement)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
        is_causal: bool = False,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        assert n_heads % n_kv_heads == 0, (
            f"n_heads ({n_heads}) doit être divisible par n_kv_heads ({n_kv_heads})"
        )

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads   # facteur de répétition KV
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)
        self.is_causal = is_causal
        self.use_rope = use_rope
        self.dropout = dropout

        # Projections (sans biais — style LLaMA)
        self.wq = nn.Linear(d_model, n_heads    * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model,    bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for proj in (self.wq, self.wk, self.wv, self.wo):
            nn.init.xavier_uniform_(proj.weight)

    def forward(
        self,
        x: Tensor,
        context: Tensor | None = None,
        cos: Tensor | None = None,
        sin: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x               : (B, T_q, d_model)
            context         : (B, T_kv, d_model) — si None → self-attention
            cos, sin        : (T_q, head_dim)    — cache RoPE
            key_padding_mask: (B, T_kv) bool — True = position à ignorer (padding)
        Returns:
            (B, T_q, d_model)
        """
        B, T_q, _ = x.shape
        is_cross = context is not None
        kv_src = context if is_cross else x
        T_kv = kv_src.shape[1]

        # ── Projections ───────────────────────────────────────────────────────
        q = self.wq(x).view(B, T_q,  self.n_heads,    self.head_dim).transpose(1, 2)
        k = self.wk(kv_src).view(B, T_kv, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(kv_src).view(B, T_kv, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # ── RoPE (uniquement self-attention) ──────────────────────────────────
        if self.use_rope and not is_cross and cos is not None and sin is not None:
            q, k = apply_rotary_emb(q, k, cos, sin)

        # ── Broadcast KV vers n_heads ─────────────────────────────────────────
        k = repeat_kv(k, self.n_rep)   # (B, n_heads, T_kv, head_dim)
        v = repeat_kv(v, self.n_rep)

        # ── Masque padding → attention_mask ───────────────────────────────────
        attn_mask = None
        if key_padding_mask is not None:
            # (B, 1, 1, T_kv) → broadcast sur (B, n_heads, T_q, T_kv)
            attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_mask = attn_mask.expand(B, self.n_heads, T_q, T_kv)
            attn_mask = attn_mask.to(dtype=torch.bool)

        # ── Scaled dot-product attention (fused, efficient sur CPU) ───────────
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=self.is_causal and not is_cross,
        )
        # (B, n_heads, T_q, head_dim) → (B, T_q, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.n_heads * self.head_dim)
        return self.wo(out)
