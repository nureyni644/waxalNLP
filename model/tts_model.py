"""
WaxalTTS — Pipeline TTS complet (waxalNLP)

Pipeline FastSpeech2-style non-autorégressif :
    texte (tokens)
      → TextEncoder       (GQA, RoPE, SwiGLU)
      → VarianceAdaptor   (duration, pitch, energy)
      → MelDecoder        (GQA self + cross, SwiGLU)
      → Linear(d_model → n_mels)
      → Postnet CNN       (raffinement mel)
      → mel_before, mel_after

Pertes d'entraînement (calculées côté train.py) :
    MSE(mel_after,  mel_gt)     — mel raffiné
    MSE(mel_before, mel_gt)     — mel brut
    MSE(log_d_pred, log_d_gt)   — duration
    MSE(pitch_pred, pitch_gt)   — pitch
    MSE(energy_pred, energy_gt) — énergie
"""

import torch
import torch.nn as nn
from torch import Tensor

from .config import WaxalTTSConfig
from .encoder import TextEncoder
from .variance_adaptor import VarianceAdaptor
from .decoder import MelDecoder
from .postnet import Postnet


class WaxalTTS(nn.Module):
    """
    Modèle TTS léger (~31–35M paramètres).

    Args:
        cfg: WaxalTTSConfig

    En entraînement (fournir les cibles GT) :
        mel, mel_before, log_d, pitch, energy = model(tokens, ...)
    En inférence :
        mel, *_ = model(tokens)   # mel_after est la sortie finale
    """

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.encoder = TextEncoder(cfg)
        self.variance_adaptor = VarianceAdaptor(
            d_model=cfg.d_model,
            filter_size=cfg.var_filter_size,
            kernel_size=cfg.var_kernel_size,
            dropout=cfg.dropout,
        )
        self.decoder = MelDecoder(cfg)
        self.mel_linear = nn.Linear(cfg.d_model, cfg.n_mels)
        self.postnet = Postnet(cfg)

    def forward(
        self,
        tokens: Tensor,
        src_key_padding_mask: Tensor | None = None,
        target_durations: Tensor | None = None,
        target_pitch: Tensor | None = None,
        target_energy: Tensor | None = None,
        max_mel_len: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """
        Args:
            tokens              : (B, T_text) — token ids
            src_key_padding_mask: (B, T_text) bool — True = padding
            target_durations    : (B, T_text) int — GT durées (entraînement)
            target_pitch        : (B, T_mel)  float — GT pitch (entraînement)
            target_energy       : (B, T_mel)  float — GT énergie (entraînement)
            max_mel_len         : int — longueur mel maximale explicite

        Returns:
            mel_after  : (B, T_mel, n_mels) — spectrogramme raffiné (sortie finale)
            mel_before : (B, T_mel, n_mels) — spectrogramme brut (pour loss)
            log_d_pred : (B, T_text)        — log-durées prédites (pour loss)
            pitch_pred : (B, T_mel)         — pitch prédit (pour loss)
            energy_pred: (B, T_mel)         — énergie prédite (pour loss)
        """
        # 1. Encodage du texte
        enc_out = self.encoder(tokens, src_key_padding_mask)            # (B, T_text, d_model)

        # 2. Variance Adaptor : text → mel frame-level
        mel_hidden, log_d_pred, pitch_pred, energy_pred, mel_len = self.variance_adaptor(
            enc_out,
            target_durations=target_durations,
            target_pitch=target_pitch,
            target_energy=target_energy,
            max_len=max_mel_len,
        )                                                                # (B, T_mel, d_model)

        # Masque padding mel
        B = tokens.shape[0]
        dec_key_padding_mask = self._make_mel_mask(B, mel_len, mel_hidden.shape[1], tokens.device)

        # 3. Décodage mel avec cross-attention sur enc_out
        dec_out = self.decoder(
            mel_hidden,
            enc_out,
            enc_key_padding_mask=src_key_padding_mask,
            dec_key_padding_mask=dec_key_padding_mask,
        )                                                                # (B, T_mel, d_model)

        # 4. Projection → espace mel
        mel_before = self.mel_linear(dec_out)                           # (B, T_mel, n_mels)

        # 5. Postnet — raffinement CNN
        mel_after, mel_before = self.postnet(mel_before)               # (B, T_mel, n_mels)

        return mel_after, mel_before, log_d_pred, pitch_pred, energy_pred

    @staticmethod
    def _make_mel_mask(
        batch_size: int,
        mel_len: int,
        max_len: int,
        device: torch.device,
    ) -> Tensor:
        """
        Construit un masque de padding mel.
        Returns:
            (B, max_len) bool — True = position de padding (au-delà de mel_len)
        """
        idx = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, -1)
        return idx >= mel_len

    def count_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
