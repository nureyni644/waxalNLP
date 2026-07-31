"""
Tokenizer BPE — waxalNLP TTS

Wrapper autour de sentencepiece.SentencePieceProcessor.
Fournit :
  • encode(text)  → List[int]
  • decode(ids)   → str
  • tokens spéciaux : <pad>=0, <bos>=1, <eos>=2, <unk>=3
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import sentencepiece as spm


class WaxalTokenizer:
    """
    Tokenizer BPE basé sur SentencePiece.

    Usage :
        tok = WaxalTokenizer.from_file("tokenizer/waxal.model")
        ids = tok.encode("bonjour tout le monde")
        text = tok.decode(ids)
    """

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, model_path: str | Path) -> None:
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(str(model_path))

    # ── Factories ─────────────────────────────────────────────────────────────
    @classmethod
    def from_file(cls, model_path: str | Path) -> "WaxalTokenizer":
        return cls(model_path)

    # ── Properties ────────────────────────────────────────────────────────────
    @property
    def vocab_size(self) -> int:
        return self._sp.GetPieceSize()

    # ── Encode / Decode ───────────────────────────────────────────────────────
    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """
        Encode un texte en liste d'ids.

        Args:
            text    : texte brut
            add_bos : ajouter <bos> en début de séquence
            add_eos : ajouter <eos> en fin de séquence
        Returns:
            liste d'entiers
        """
        ids: list[int] = self._sp.EncodeAsIds(text)
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        """
        Décode une liste d'ids en texte.
        Filtre automatiquement les tokens spéciaux.
        """
        filtered = [i for i in ids if i not in (self.PAD_ID, self.BOS_ID, self.EOS_ID)]
        return self._sp.DecodeIds(filtered)

    def pad(self, sequences: list[list[int]], pad_id: int | None = None) -> list[list[int]]:
        """
        Padde une liste de séquences à la longueur maximale.

        Args:
            sequences : liste de listes d'ids
            pad_id    : id de padding (défaut : PAD_ID)
        Returns:
            liste de listes d'ids paddings
        """
        pid = pad_id if pad_id is not None else self.PAD_ID
        max_len = max(len(s) for s in sequences)
        return [s + [pid] * (max_len - len(s)) for s in sequences]
