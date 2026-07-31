"""
TextEncoder — waxalNLP TTS

Encodeur de séquences textuelles basé sur des couches Transformer avec
Grouped Query Attention (GQA) et SwiGLU FFN.

Architecture par couche (pre-norm) :
    x = x + GQA(RMSNorm(x), use_rope=True)
    x = x + SwiGLU(RMSNorm(x))
"""

import torch
import torch.nn as nn
from torch import Tensor

from .config import WaxalTTSConfig
from .attention import GroupedQueryAttention
from .feed_forward import RMSNorm, SwiGLUFFN
from .embeddings import TokenEmbedding, RotaryEmbedding


class EncoderLayer(nn.Module):
    """Une couche de l'encodeur texte (pre-norm)."""

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.enc_n_heads,
            n_kv_heads=cfg.enc_n_kv_heads,
            dropout=cfg.dropout,
            is_causal=False,
            use_rope=True,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.ffn_dim, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        src_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x                   : (B, T, d_model)
            cos, sin            : (T, head_dim)
            src_key_padding_mask: (B, T) bool — True = padding
        Returns:
            (B, T, d_model)
        """
        # Self-attention + résiduel
        x = x + self.drop(
            self.attn(self.norm1(x), cos=cos, sin=sin, key_padding_mask=src_key_padding_mask)
        )
        # FFN + résiduel
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class TextEncoder(nn.Module):
    """
    Encodeur de texte complet.

    Entrée : séquences de token ids (B, T)
    Sortie : encodings contextuels (B, T, d_model)
    """

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = TokenEmbedding(cfg.vocab_size, cfg.d_model, cfg.pad_id)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_text_len, cfg.rope_theta)
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.enc_layers)])
        self.norm = RMSNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        tokens: Tensor,
        src_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            tokens              : (B, T) token ids
            src_key_padding_mask: (B, T) bool — True = padding
        Returns:
            (B, T, d_model)
        """
        T = tokens.shape[1]
        x = self.drop(self.embed(tokens))
        cos, sin = self.rope(T)

        for layer in self.layers:
            x = layer(x, cos, sin, src_key_padding_mask)

        return self.norm(x)
