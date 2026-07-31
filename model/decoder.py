"""
MelDecoder — waxalNLP TTS

Décodeur mel non-autorégressif avec :
  • GQA self-attention  (sur les frames mel)
  • GQA cross-attention (sur les encodings texte)
  • SwiGLU FFN
  • RMSNorm (pre-norm)
"""

import torch
import torch.nn as nn
from torch import Tensor

from .config import WaxalTTSConfig
from .attention import GroupedQueryAttention
from .feed_forward import RMSNorm, SwiGLUFFN
from .embeddings import RotaryEmbedding


class DecoderLayer(nn.Module):
    """Une couche du décodeur mel (self-attn + cross-attn + FFN, pre-norm)."""

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        # ── Self-attention (sur frames mel, pas de masque causal) ─────────────
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.dec_n_heads,
            n_kv_heads=cfg.dec_n_kv_heads,
            dropout=cfg.dropout,
            is_causal=False,
            use_rope=True,
        )

        # ── Cross-attention (mel ← encodings texte) ───────────────────────────
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.dec_n_heads,
            n_kv_heads=cfg.dec_n_kv_heads,
            dropout=cfg.dropout,
            is_causal=False,
            use_rope=False,   # pas de RoPE sur cross-attention
        )

        # ── FFN ────────────────────────────────────────────────────────────────
        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLUFFN(cfg.d_model, cfg.ffn_dim, cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: Tensor,
        enc_out: Tensor,
        cos: Tensor,
        sin: Tensor,
        enc_key_padding_mask: Tensor | None = None,
        dec_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x                   : (B, T_mel, d_model)
            enc_out             : (B, T_text, d_model)
            cos, sin            : (T_mel, head_dim)
            enc_key_padding_mask: (B, T_text) bool
            dec_key_padding_mask: (B, T_mel)  bool
        Returns:
            (B, T_mel, d_model)
        """
        x = x + self.drop(
            self.self_attn(self.norm1(x), cos=cos, sin=sin, key_padding_mask=dec_key_padding_mask)
        )
        x = x + self.drop(
            self.cross_attn(self.norm2(x), context=enc_out, key_padding_mask=enc_key_padding_mask)
        )
        x = x + self.drop(self.ffn(self.norm3(x)))
        return x


class MelDecoder(nn.Module):
    """
    Décodeur mel complet.

    Entrée  : encodings mel agrandis par le LengthRegulator (B, T_mel, d_model)
    Sortie  : features mel (B, T_mel, d_model)  → projetées en (B, T_mel, n_mels) par tts_model
    """

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_mel_len, cfg.rope_theta)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.dec_layers)])
        self.norm = RMSNorm(cfg.d_model)

    def forward(
        self,
        x: Tensor,
        enc_out: Tensor,
        enc_key_padding_mask: Tensor | None = None,
        dec_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x                   : (B, T_mel, d_model)
            enc_out             : (B, T_text, d_model)
            enc_key_padding_mask: (B, T_text) bool
            dec_key_padding_mask: (B, T_mel)  bool
        Returns:
            (B, T_mel, d_model)
        """
        T_mel = x.shape[1]
        cos, sin = self.rope(T_mel)

        for layer in self.layers:
            x = layer(x, enc_out, cos, sin, enc_key_padding_mask, dec_key_padding_mask)

        return self.norm(x)
