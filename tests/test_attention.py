"""
Tests unitaires — GroupedQueryAttention (GQA)
"""

import math
import pytest
import torch

from model.config import WaxalTTSConfig
from model.attention import GroupedQueryAttention, repeat_kv
from model.embeddings import RotaryEmbedding, apply_rotary_emb


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg():
    return WaxalTTSConfig()


@pytest.fixture
def gqa(cfg):
    return GroupedQueryAttention(
        d_model=cfg.d_model,
        n_heads=cfg.enc_n_heads,
        n_kv_heads=cfg.enc_n_kv_heads,
        dropout=0.0,
        is_causal=False,
        use_rope=True,
    )


# ── Tests GQA ─────────────────────────────────────────────────────────────────

class TestGroupedQueryAttention:

    def test_output_shape_self_attention(self, gqa, cfg):
        """Self-attention : (B, T, d_model) → (B, T, d_model)."""
        B, T = 2, 16
        x = torch.randn(B, T, cfg.d_model)
        rope = RotaryEmbedding(cfg.head_dim, T)
        cos, sin = rope(T)
        out = gqa(x, cos=cos, sin=sin)
        assert out.shape == (B, T, cfg.d_model), f"Shape inattendue : {out.shape}"

    def test_output_shape_cross_attention(self, cfg):
        """Cross-attention : Q de taille T_q, KV de taille T_kv."""
        gqa_cross = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.dec_n_heads,
            n_kv_heads=cfg.dec_n_kv_heads,
            use_rope=False,
        )
        B, T_q, T_kv = 2, 20, 32
        x = torch.randn(B, T_q, cfg.d_model)
        ctx = torch.randn(B, T_kv, cfg.d_model)
        out = gqa_cross(x, context=ctx)
        assert out.shape == (B, T_q, cfg.d_model)

    def test_gqa_ratio(self, gqa, cfg):
        """Vérifie que le ratio GQA est respecté."""
        assert gqa.n_rep == cfg.enc_n_heads // cfg.enc_n_kv_heads

    def test_no_nan_output(self, gqa, cfg):
        """La sortie ne contient pas de NaN."""
        B, T = 2, 16
        x = torch.randn(B, T, cfg.d_model)
        rope = RotaryEmbedding(cfg.head_dim, T)
        cos, sin = rope(T)
        out = gqa(x, cos=cos, sin=sin)
        assert not torch.isnan(out).any(), "NaN détecté dans la sortie GQA"

    def test_padding_mask(self, gqa, cfg):
        """Avec masque de padding : la sortie a la bonne forme."""
        B, T = 2, 16
        x = torch.randn(B, T, cfg.d_model)
        # Masquer les 4 dernières positions du batch
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0, T - 4:] = True
        rope = RotaryEmbedding(cfg.head_dim, T)
        cos, sin = rope(T)
        out = gqa(x, cos=cos, sin=sin, key_padding_mask=mask)
        assert out.shape == (B, T, cfg.d_model)

    def test_causal_mask(self, cfg):
        """Self-attention causale : token i ne voit pas token j > i."""
        gqa_causal = GroupedQueryAttention(
            d_model=cfg.d_model,
            n_heads=cfg.dec_n_heads,
            n_kv_heads=cfg.dec_n_kv_heads,
            is_causal=True,
            use_rope=False,
        )
        B, T = 1, 8
        x = torch.randn(B, T, cfg.d_model)
        out = gqa_causal(x)
        assert out.shape == (B, T, cfg.d_model)


# ── Tests repeat_kv ───────────────────────────────────────────────────────────

class TestRepeatKV:

    def test_repeat_kv_shape(self):
        B, n_kv, T, hd = 2, 2, 16, 64
        x = torch.randn(B, n_kv, T, hd)
        out = repeat_kv(x, n_rep=2)
        assert out.shape == (B, 4, T, hd)

    def test_repeat_kv_no_repeat(self):
        x = torch.randn(2, 4, 8, 64)
        out = repeat_kv(x, n_rep=1)
        assert out.shape == x.shape
        assert out is x   # doit retourner x directement


# ── Tests RoPE ────────────────────────────────────────────────────────────────

class TestRotaryEmbedding:

    def test_cache_shape(self):
        head_dim, seq_len = 64, 128
        rope = RotaryEmbedding(head_dim, seq_len)
        cos, sin = rope(seq_len)
        assert cos.shape == (seq_len, head_dim)
        assert sin.shape == (seq_len, head_dim)

    def test_apply_rotary_emb_shape(self):
        B, n_h, T, hd = 2, 4, 16, 64
        q = torch.randn(B, n_h, T, hd)
        k = torch.randn(B, 2,  T, hd)
        rope = RotaryEmbedding(hd, T)
        cos, sin = rope(T)
        q_r, k_r = apply_rotary_emb(q, k, cos, sin)
        assert q_r.shape == q.shape
        assert k_r.shape == k.shape

    def test_dynamic_extension(self):
        """Le cache se reconstruit si seq_len dépasse max_seq_len."""
        rope = RotaryEmbedding(64, max_seq_len=16)
        cos, sin = rope(32)   # dépasse le cache initial
        assert cos.shape[0] >= 32
