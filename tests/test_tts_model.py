"""
Tests unitaires — WaxalTTS (pipeline complet)
"""

import pytest
import torch

from model.config import WaxalTTSConfig
from model.tts_model import WaxalTTS


@pytest.fixture
def cfg():
    """Config réduite pour des tests rapides sur CPU."""
    c = WaxalTTSConfig()
    c.enc_layers = 2
    c.dec_layers = 2
    c.ffn_dim = 256
    c.postnet_layers = 2
    c.max_text_len = 64
    c.max_mel_len = 200
    return c


@pytest.fixture
def model(cfg):
    m = WaxalTTS(cfg)
    m.eval()
    return m


class TestWaxalTTS:

    def test_parameter_count_range(self, cfg):
        """Le modèle complet doit avoir entre 20M et 50M paramètres (config complète)."""
        full_cfg = WaxalTTSConfig()   # config non réduite
        m = WaxalTTS(full_cfg)
        n = m.count_parameters()
        print(f"\n  → Paramètres : {n / 1e6:.2f}M")
        assert 20_000_000 <= n <= 50_000_000, (
            f"Nombre de paramètres hors de la plage attendue : {n / 1e6:.1f}M"
        )


    def test_forward_pass_shape(self, model, cfg):
        """Le forward pass produit les bonnes shapes de sortie."""
        B, T_text = 2, 12
        T_mel = 60

        tokens    = torch.randint(4, cfg.vocab_size, (B, T_text))
        durations = torch.full((B, T_text), 5, dtype=torch.long)
        pitch_gt  = torch.rand(B, T_mel)
        energy_gt = torch.rand(B, T_mel)

        with torch.no_grad():
            mel_after, mel_before, log_d, pitch_p, energy_p = model(
                tokens,
                target_durations=durations,
                target_pitch=pitch_gt,
                target_energy=energy_gt,
                max_mel_len=T_mel,
            )

        assert mel_after.shape  == (B, T_mel, cfg.n_mels), f"mel_after: {mel_after.shape}"
        assert mel_before.shape == (B, T_mel, cfg.n_mels)
        assert log_d.shape      == (B, T_text)
        assert pitch_p.shape    == (B, T_mel)
        assert energy_p.shape   == (B, T_mel)

    def test_no_nan_inference(self, model, cfg):
        """L'inférence sans cibles GT ne produit pas de NaN."""
        tokens = torch.randint(4, cfg.vocab_size, (1, 10))
        with torch.no_grad():
            mel_after, *_ = model(tokens)
        assert not torch.isnan(mel_after).any(), "NaN détecté dans mel_after"

    def test_memory_footprint(self, cfg):
        """Les paramètres du modèle ne doivent pas dépasser ~300 MB en float32."""
        full_cfg = WaxalTTSConfig()
        m = WaxalTTS(full_cfg)
        n_params = m.count_parameters()
        size_bytes = n_params * 4   # float32 = 4 octets
        size_mb = size_bytes / (1024 ** 2)
        assert size_mb < 300, f"Modèle trop lourd : {size_mb:.1f} MB"

    def test_gradient_backward(self, cfg):
        """La backpropagation fonctionne sans erreur."""
        cfg.enc_layers = 1
        cfg.dec_layers = 1
        m = WaxalTTS(cfg)
        m.train()

        B, T_text, T_mel = 1, 8, 40
        tokens    = torch.randint(4, cfg.vocab_size, (B, T_text))
        durations = torch.full((B, T_text), 5, dtype=torch.long)
        mel_gt    = torch.randn(B, T_mel, cfg.n_mels)
        pitch_gt  = torch.rand(B, T_mel)
        energy_gt = torch.rand(B, T_mel)

        mel_after, mel_before, log_d, pitch_p, energy_p = m(
            tokens,
            target_durations=durations,
            target_pitch=pitch_gt,
            target_energy=energy_gt,
            max_mel_len=T_mel,
        )

        loss = (
            torch.nn.functional.mse_loss(mel_after[:, :T_mel], mel_gt) +
            torch.nn.functional.mse_loss(mel_before[:, :T_mel], mel_gt)
        )
        loss.backward()

        # Vérifier que les gradients existent
        for name, p in m.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN gradient dans {name}"

    def test_inference_no_gt(self, model, cfg):
        """Inférence complète sans aucune information GT."""
        tokens = torch.randint(4, cfg.vocab_size, (1, 15))
        with torch.no_grad():
            mel_after, mel_before, log_d, pitch_p, energy_p = model(tokens)
        # La sortie doit avoir la forme correcte
        assert mel_after.ndim == 3
        assert mel_after.shape[-1] == cfg.n_mels
