"""
Variance Adaptor — waxalNLP TTS (FastSpeech2-style)

Composants :
  • DurationPredictor  : prédit log(durée) pour chaque token texte
  • LengthRegulator    : expand les encodings selon les durées prédites/cibles
  • PitchPredictor     : prédit le pitch (f0) par frame mel
  • EnergyPredictor    : prédit l'énergie par frame mel
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class VariancePredictor(nn.Module):
    """
    Prédicateur générique de variance (duration / pitch / energy).

    Architecture : Conv1D → ReLU → LN → Dropout × 2 → Linear(1)
    """

    def __init__(
        self,
        d_model: int,
        filter_size: int,
        kernel_size: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.convs = nn.Sequential(
            nn.Conv1d(d_model, filter_size, kernel_size, padding=pad),
            nn.ReLU(),
            nn.LayerNorm(filter_size),  # appliqué après transpose
            nn.Dropout(dropout),
            nn.Conv1d(filter_size, filter_size, kernel_size, padding=pad),
            nn.ReLU(),
            nn.LayerNorm(filter_size),
            nn.Dropout(dropout),
        )
        self.linear = nn.Linear(filter_size, 1)

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T) — valeur prédite (log-durée ou pitch ou énergie)
        """
        # Conv1D attend (B, C, T)
        out = x.transpose(1, 2)
        for layer in self.convs:
            if isinstance(layer, nn.LayerNorm):
                out = layer(out.transpose(1, 2)).transpose(1, 2)
            else:
                out = layer(out)
        out = out.transpose(1, 2)        # (B, T, filter_size)
        return self.linear(out).squeeze(-1)  # (B, T)


class LengthRegulator(nn.Module):
    """
    Expande les encodings textuels selon les durées (nombre de frames mel par token).

    En inférence, les durées sont prédites par DurationPredictor.
    En entraînement, les durées cibles (ground-truth) sont fournies.
    """

    def forward(
        self,
        x: Tensor,
        durations: Tensor,
        max_len: int | None = None,
    ) -> tuple[Tensor, int]:
        """
        Args:
            x        : (B, T_text, d_model)
            durations: (B, T_text) int — nombre de frames mel par token
            max_len  : longueur maximale de sortie (padding)
        Returns:
            expanded : (B, T_mel, d_model)
            mel_len  : longueur mel effective
        """
        outputs = []
        mel_lens = []

        for i in range(x.shape[0]):
            # Répétition de chaque token selon sa durée
            expanded = torch.repeat_interleave(x[i], durations[i], dim=0)
            outputs.append(expanded)
            mel_lens.append(expanded.shape[0])

        mel_len = max(mel_lens)
        if max_len is not None:
            mel_len = max(mel_len, max_len)

        # Padding pour former un batch uniforme
        padded = torch.zeros(x.shape[0], mel_len, x.shape[2], device=x.device, dtype=x.dtype)
        for i, out in enumerate(outputs):
            padded[i, : out.shape[0]] = out

        return padded, mel_len


class VarianceAdaptor(nn.Module):
    """
    Variance Adaptor complet.

    Pipeline :
        encodings_text
        → DurationPredictor  (log_d)
        → LengthRegulator    (expand)
        → PitchPredictor     (pitch embedding ajouté)
        → EnergyPredictor    (energy embedding ajouté)
        → encodings_mel
    """

    def __init__(
        self,
        d_model: int,
        filter_size: int = 256,
        kernel_size: int = 3,
        dropout: float = 0.1,
        pitch_min: float = 0.0,
        pitch_max: float = 800.0,
        energy_min: float = 0.0,
        energy_max: float = 400.0,
        n_bins: int = 256,
    ) -> None:
        super().__init__()

        self.duration_predictor = VariancePredictor(d_model, filter_size, kernel_size, dropout)
        self.length_regulator = LengthRegulator()

        self.pitch_predictor = VariancePredictor(d_model, filter_size, kernel_size, dropout)
        self.energy_predictor = VariancePredictor(d_model, filter_size, kernel_size, dropout)

        # Quantisation du pitch et de l'énergie en buckets discrets
        pitch_bins = torch.linspace(pitch_min, pitch_max, n_bins - 1)
        energy_bins = torch.linspace(energy_min, energy_max, n_bins - 1)
        self.register_buffer("pitch_bins", pitch_bins)
        self.register_buffer("energy_bins", energy_bins)

        self.pitch_embed = nn.Embedding(n_bins, d_model)
        self.energy_embed = nn.Embedding(n_bins, d_model)

    # ── Helpers ────────────────────────────────────────────────────────────────
    @staticmethod
    def _to_durations(log_d: Tensor) -> Tensor:
        """Convertit les log-durées prédites en durées entières ≥ 1."""
        return torch.clamp(torch.round(torch.exp(log_d) - 1).long(), min=1)

    def _bucket(self, values: Tensor, bins: Tensor) -> Tensor:
        return torch.bucketize(values, bins)

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(
        self,
        x: Tensor,
        target_durations: Tensor | None = None,
        target_pitch: Tensor | None = None,
        target_energy: Tensor | None = None,
        max_len: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
        """
        Args:
            x                : (B, T_text, d_model)
            target_durations : (B, T_text) int — GT durées (entraînement) ou None (inférence)
            target_pitch     : (B, T_mel)  float — GT pitch ou None
            target_energy    : (B, T_mel)  float — GT énergie ou None
            max_len          : longueur mel max explicite
        Returns:
            output      : (B, T_mel, d_model)
            log_d_pred  : (B, T_text) log-durées prédites
            pitch_pred  : (B, T_mel) pitch prédit
            energy_pred : (B, T_mel) énergie prédite
            mel_len     : longueur mel effective
        """
        # Prédiction des durées
        log_d_pred = self.duration_predictor(x)

        if target_durations is not None:
            durations = target_durations        # entraînement : GT
        else:
            durations = self._to_durations(log_d_pred)   # inférence

        # Expansion text → mel
        x, mel_len = self.length_regulator(x, durations, max_len)

        # Pitch
        pitch_pred = self.pitch_predictor(x)
        pitch_src = target_pitch if target_pitch is not None else pitch_pred
        pitch_ids = self._bucket(pitch_src.detach(), self.pitch_bins)
        x = x + self.pitch_embed(pitch_ids)

        # Energy
        energy_pred = self.energy_predictor(x)
        energy_src = target_energy if target_energy is not None else energy_pred
        energy_ids = self._bucket(energy_src.detach(), self.energy_bins)
        x = x + self.energy_embed(energy_ids)

        return x, log_d_pred, pitch_pred, energy_pred, mel_len
