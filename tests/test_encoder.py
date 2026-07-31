"""
Tests unitaires — TextEncoder avec GQA
"""

import pytest
import torch

from model.config import WaxalTTSConfig
from model.encoder import TextEncoder
from model.variance_adaptor import VarianceAdaptor, LengthRegulator


@pytest.fixture
def cfg():
    # Config réduite pour tests rapides (CPU)
    c = WaxalTTSConfig()
    c.enc_layers = 2   # réduit pour tests
    c.ffn_dim = 256
    return c


class TestTextEncoder:

    def test_output_shape(self, cfg):
        enc = TextEncoder(cfg)
        enc.eval()
        B, T = 2, 20
        tokens = torch.randint(4, cfg.vocab_size, (B, T))
        with torch.no_grad():
            out = enc(tokens)
        assert out.shape == (B, T, cfg.d_model)

    def test_padding_mask(self, cfg):
        enc = TextEncoder(cfg)
        enc.eval()
        B, T = 2, 20
        tokens = torch.randint(4, cfg.vocab_size, (B, T))
        mask = torch.zeros(B, T, dtype=torch.bool)
        mask[0, 15:] = True   # les 5 derniers tokens du premier exemple sont du padding
        with torch.no_grad():
            out = enc(tokens, src_key_padding_mask=mask)
        assert out.shape == (B, T, cfg.d_model)
        assert not torch.isnan(out).any()

    def test_gradient_flows(self, cfg):
        """Vérification que le gradient se propage jusqu'aux embeddings."""
        enc = TextEncoder(cfg)
        B, T = 2, 10
        tokens = torch.randint(4, cfg.vocab_size, (B, T))
        out = enc(tokens)
        loss = out.sum()
        loss.backward()
        assert enc.embed.embed.weight.grad is not None


class TestLengthRegulator:

    def test_expand_correct_length(self):
        lr = LengthRegulator()
        B, T_text, d = 1, 5, 16
        x = torch.randn(B, T_text, d)
        durations = torch.tensor([[2, 3, 1, 4, 2]])   # total = 12
        out, mel_len = lr(x, durations)
        assert mel_len == 12
        assert out.shape == (1, 12, d)

    def test_batch_padding(self):
        lr = LengthRegulator()
        d = 8
        x = torch.randn(2, 4, d)
        durations = torch.tensor([[2, 2, 2, 2], [3, 3, 3, 3]])   # 8 vs 12
        out, mel_len = lr(x, durations)
        assert mel_len == 12
        assert out.shape == (2, 12, d)


class TestVarianceAdaptor:

    def test_output_shape_with_gt(self, cfg):
        va = VarianceAdaptor(cfg.d_model, cfg.var_filter_size, cfg.var_kernel_size)
        va.eval()
        B, T_text = 2, 10
        T_mel = 50
        x = torch.randn(B, T_text, cfg.d_model)
        durations = torch.full((B, T_text), 5, dtype=torch.long)
        pitch = torch.rand(B, T_mel)
        energy = torch.rand(B, T_mel)
        with torch.no_grad():
            out, log_d, pitch_p, energy_p, mel_len = va(x, durations, pitch, energy)
        assert out.shape == (B, T_mel, cfg.d_model)
        assert log_d.shape == (B, T_text)
        assert pitch_p.shape == (B, T_mel)
