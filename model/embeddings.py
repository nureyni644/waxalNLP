"""
Embeddings — waxalNLP TTS

• TokenEmbedding  : embedding de tokens avec scaling √d_model
• RotaryEmbedding : cache des fréquences sin/cos pour RoPE
• apply_rotary_emb: applique RoPE sur les tenseurs Q/K
"""

import math
import torch
import torch.nn as nn
from torch import Tensor


class TokenEmbedding(nn.Module):
    """Embedding de tokens avec scaling √d_model (style Transformer original)."""

    def __init__(self, vocab_size: int, d_model: int, pad_id: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.d_model ** -0.5)
        if self.embed.padding_idx is not None:
            with torch.no_grad():
                self.embed.weight[self.embed.padding_idx].fill_(0)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, T) token ids
        Returns:
            (B, T, d_model)
        """
        return self.embed(x) * math.sqrt(self.d_model)


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Cache les fréquences sin/cos jusqu'à `max_seq_len`.
    Supporte l'extension dynamique du cache si dépasé.
    """

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        """Construit et enregistre le cache sin/cos."""
        half = self.head_dim // 2
        # fréquences : (half,)
        freqs = 1.0 / (self.theta ** (torch.arange(0, half, dtype=torch.float32) / half))
        # positions : (seq_len,)
        t = torch.arange(seq_len, dtype=torch.float32)
        # produit extérieur : (seq_len, half)
        emb = torch.outer(t, freqs)
        # (seq_len, head_dim) par concaténation
        cos = torch.cat([emb.cos(), emb.cos()], dim=-1)
        sin = torch.cat([emb.sin(), emb.sin()], dim=-1)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)
        self.max_seq_len = seq_len

    def forward(self, seq_len: int) -> tuple[Tensor, Tensor]:
        """
        Returns:
            cos, sin de shape (seq_len, head_dim)
        """
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len * 2)
        return self.cos_cache[:seq_len], self.sin_cache[:seq_len]


def _rotate_half(x: Tensor) -> Tensor:
    """Rotation de moitié des dimensions pour RoPE."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """
    Applique RoPE sur Q et K.

    Args:
        q:   (B, n_heads, T, head_dim)
        k:   (B, n_kv_heads, T, head_dim)
        cos: (T, head_dim)
        sin: (T, head_dim)
    Returns:
        q_rot, k_rot — mêmes shapes
    """
    # broadcast : (1, 1, T, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot
