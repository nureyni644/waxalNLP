"""
Postnet CNN — waxalNLP TTS

5 couches Conv1D qui raffinent le spectrogramme mel de sortie du décodeur.
Inspiré de Tacotron 2 : chaque couche sauf la dernière utilise Tanh + BatchNorm.

Architecture :
    mel_before → Conv1(80→256) → BN+Tanh
               → Conv2(256→256) → BN+Tanh
               → Conv3(256→256) → BN+Tanh
               → Conv4(256→256) → BN+Tanh
               → Conv5(256→80)
    mel_out = mel_before + postnet_out
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import WaxalTTSConfig


class Postnet(nn.Module):
    """
    CNN Postnet qui affine le mel de sortie.

    La sortie finale est : mel_before + Postnet(mel_before)
    """

    def __init__(self, cfg: WaxalTTSConfig) -> None:
        super().__init__()
        n_mels = cfg.n_mels
        ch = cfg.postnet_channels
        k = cfg.postnet_kernel_size
        pad = (k - 1) // 2
        n_layers = cfg.postnet_layers

        convs = []
        for i in range(n_layers):
            in_ch  = n_mels if i == 0 else ch
            out_ch = n_mels if i == n_layers - 1 else ch
            use_act = (i < n_layers - 1)

            block: list[nn.Module] = [
                nn.Conv1d(in_ch, out_ch, k, padding=pad, bias=False),
            ]
            if use_act:
                block.append(nn.BatchNorm1d(out_ch))
                block.append(nn.Tanh())
            convs.append(nn.Sequential(*block))

        self.convs = nn.ModuleList(convs)
        self.drop = nn.Dropout(0.5)   # dropout fort comme dans Tacotron 2

    def forward(self, mel_before: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            mel_before: (B, T_mel, n_mels)
        Returns:
            mel_after  : (B, T_mel, n_mels) — mel raffiné
            mel_before : (B, T_mel, n_mels) — mel brut (pour la loss MSE)
        """
        # Conv1D attend (B, C, T)
        x = mel_before.transpose(1, 2)
        for conv in self.convs:
            x = self.drop(conv(x))
        residual = x.transpose(1, 2)
        mel_after = mel_before + residual
        return mel_after, mel_before
