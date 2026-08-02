"""
WaxalTTSDataset — Dataset réel pour l'entraînement de WaxalTTS

Charge les données depuis les fichiers Parquet du dataset google/WaxalNLP.
Pour chaque exemple :
  • Tokenise le texte avec le tokenizer BPE
  • Extrait le mel spectrogram depuis les bytes audio (librosa)
  • Extrait le pitch f0 (librosa.yin)
  • Extrait l'énergie (RMS frame-level)
  • Calcule des durées uniformes (total_frames / n_tokens)
    → Remplacer par MFA pour un alignement précis en production.
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader

import polars as pl

logger = logging.getLogger(__name__)


def _discover_split_parquets(data_dir: Path, lang: str, task: str, split: str) -> list[Path]:
    """Retourne les fichiers parquet d'un split depuis .parquet.parts (ou fallback .parquet)."""
    parts_dir = data_dir / f"{lang}_{task}_{split}.parquet.parts"
    parquet_file = data_dir / f"{lang}_{task}_{split}.parquet"

    if parts_dir.is_dir():
        files = sorted(p for p in parts_dir.iterdir() if p.is_file() and p.suffix == ".parquet")
        if not files:
            logger.warning(f"Aucun fichier .parquet valide dans {parts_dir} — ignoré")
        return files

    if parquet_file.is_file():
        # Compatibilité rétroactive avec un split déjà fusionné.
        return [parquet_file]

    return []


# ── Constantes audio par défaut ───────────────────────────────────────────────
SAMPLE_RATE  = 22_050
N_FFT        = 1024
HOP_LENGTH   = 256
WIN_LENGTH   = 1024
N_MELS       = 80
FMIN         = 0.0
FMAX         = 8_000.0
F0_MIN       = 60.0     # Hz — fréquence fondamentale min (voix humaine)
F0_MAX       = 800.0    # Hz — fréquence fondamentale max


# ── Extraction audio ──────────────────────────────────────────────────────────

def _load_audio(wav_bytes: bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Décode des bytes WAV en tableau numpy float32 mono."""
    import soundfile as sf
    import librosa

    data, sr = sf.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)              # stéréo → mono
    if sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
    return data.astype(np.float32)


def _extract_mel(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    """
    Calcule le mel spectrogram en dB, normalisé dans [-1, 1].
    Retourne (T_mel, n_mels).
    """
    import librosa

    mel = librosa.feature.melspectrogram(
        y=wav, sr=sr, n_fft=n_fft, hop_length=hop_length,
        win_length=win_length, n_mels=n_mels, fmin=fmin, fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)   # (n_mels, T)
    # Normaliser dans [-1, 1]
    mel_norm = np.clip(mel_db / 80.0 + 1.0, -1.0, 1.0).T  # (T, n_mels)
    return mel_norm.astype(np.float32)


def _extract_pitch(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    f0_min: float = F0_MIN,
    f0_max: float = F0_MAX,
    n_frames: int | None = None,
) -> np.ndarray:
    """
    Extrait le pitch (f0) frame par frame avec librosa.yin.
    Retourne (T_mel,) en Hz, 0.0 pour les frames non voisées.
    """
    import librosa

    f0 = librosa.yin(wav, fmin=f0_min, fmax=f0_max, hop_length=hop_length)
    # Mettre à zéro les frames silencieuses (f0 non fiable)
    f0 = np.where(f0 < f0_min, 0.0, f0).astype(np.float32)
    if n_frames is not None:
        f0 = _resize_1d(f0, n_frames)
    return f0


def _extract_energy(
    wav: np.ndarray,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
    n_frames: int | None = None,
) -> np.ndarray:
    """
    Extrait l'énergie RMS frame par frame.
    Retourne (T_mel,).
    """
    import librosa

    energy = librosa.feature.rms(
        y=wav, frame_length=win_length, hop_length=hop_length
    )[0]                                    # (T,)
    energy = energy.astype(np.float32)
    if n_frames is not None:
        energy = _resize_1d(energy, n_frames)
    return energy


def _uniform_durations(n_tokens: int, n_frames: int) -> np.ndarray:
    """
    Durées uniformes : distribue n_frames équitablement sur n_tokens.
    Retourne (n_tokens,) entiers, somme == n_frames.
    """
    base = n_frames // n_tokens
    remainder = n_frames % n_tokens
    durations = np.full(n_tokens, base, dtype=np.int64)
    durations[:remainder] += 1             # distribue le reste sur les premiers tokens
    return durations


def _resize_1d(arr: np.ndarray, target_len: int) -> np.ndarray:
    """Réduit ou étend un tableau 1D par interpolation linéaire."""
    if len(arr) == target_len:
        return arr
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, arr).astype(arr.dtype)


def _normalize_feature(values: np.ndarray) -> np.ndarray:
    """Normalise une série 1D par z-score avec protection contre la variance nulle."""
    values = values.astype(np.float32)
    if values.size == 0:
        return values
    mean = values.mean()
    std = values.std()
    if std < 1e-6:
        return np.zeros_like(values)
    return (values - mean) / std


# ── Dataset ───────────────────────────────────────────────────────────────────

class WaxalTTSDataset(Dataset):
    """
    Dataset TTS chargé depuis les fichiers Parquet du projet waxalNLP.

    Args:
        parquet_paths  : liste de fichiers .parquet à charger
        tokenizer      : WaxalTokenizer (BPE SentencePiece)
        max_text_len   : longueur maximale de texte (filtrage)
        max_mel_len    : longueur maximale mel en frames (filtrage)
        sample_rate    : fréquence d'échantillonnage audio cible
    """

    def __init__(
        self,
        parquet_paths: list[str | Path],
        tokenizer,
        max_text_len: int = 256,
        max_mel_len: int = 1_000,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.tokenizer   = tokenizer
        self.max_text_len = max_text_len
        self.max_mel_len  = max_mel_len
        self.sample_rate  = sample_rate

        # Charger et concaténer tous les parquets
        dfs = []
        for p in parquet_paths:
            p = Path(p)
            if not p.exists():
                logger.warning(f"Fichier introuvable : {p} — ignoré")
                continue
            try:
                df = pl.read_parquet(p)
            except Exception as e:
                logger.warning(f"Fichier parquet invalide : {p} — ignoré ({e})")
                continue
            dfs.append(df)
            logger.info(f"  Chargé {len(df)} exemples depuis {p.name}")

        if not dfs:
            raise FileNotFoundError(
                f"Aucun fichier parquet valide trouvé parmi : {parquet_paths}"
            )

        self.df = pl.concat(dfs, how="diagonal")

        # Identifier la colonne texte (text ou transcription)
        for col in ("text", "transcription", "sentence"):
            if col in self.df.columns:
                self._text_col = col
                break
        else:
            raise ValueError(
                f"Aucune colonne texte trouvée. Colonnes : {self.df.columns}"
            )

        logger.info(f"Dataset total : {len(self.df)} exemples (colonne texte : '{self._text_col}')")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict | None:
        """
        Retourne un exemple TTS ou None si l'exemple est invalide
        (audio corrompu, texte vide, séquence trop longue...).
        """
        row = self.df.row(idx, named=True)

        # ── Texte ─────────────────────────────────────────────────────────────
        text = row.get(self._text_col) or ""
        text = text.strip()
        if not text:
            return None

        token_ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        if len(token_ids) > self.max_text_len:
            return None
        tokens = torch.tensor(token_ids, dtype=torch.long)

        # ── Audio → mel / pitch / energy ──────────────────────────────────────
        try:
            audio_field = row.get("audio") or {}
            wav_bytes = audio_field.get("bytes") if isinstance(audio_field, dict) else None
            if wav_bytes is None:
                return None

            wav = _load_audio(wav_bytes, target_sr=self.sample_rate)
            mel = _extract_mel(wav)          # (T_mel, n_mels)

            if mel.shape[0] > self.max_mel_len:
                return None

            T_mel = mel.shape[0]
            pitch  = _extract_pitch(wav, n_frames=T_mel)    # (T_mel,)
            energy = _extract_energy(wav, n_frames=T_mel)   # (T_mel,)

            # Normaliser les caractéristiques auxiliaires pour stabiliser l'entraînement.
            pitch = _normalize_feature(pitch)
            energy = _normalize_feature(energy)

        except Exception as e:
            logger.debug(f"Exemple {idx} ignoré (erreur audio) : {e}")
            return None

        # ── Durées uniformes ──────────────────────────────────────────────────
        n_tokens = len(token_ids)
        durations = _uniform_durations(n_tokens, T_mel)

        return {
            "tokens":    tokens,
            "durations": torch.tensor(durations, dtype=torch.long),
            "mel_gt":    torch.tensor(mel,    dtype=torch.float32),
            "pitch_gt":  torch.tensor(pitch,  dtype=torch.float32),
            "energy_gt": torch.tensor(energy, dtype=torch.float32),
            "log_d_gt":  torch.log(torch.tensor(durations, dtype=torch.float32) + 1),
            "text":      text,
        }


# ── Collate ───────────────────────────────────────────────────────────────────

def collate_tts(batch: list[dict | None]) -> dict | None:
    """
    Collate avec filtrage des exemples None (invalides).
    Padde tokens, durées, mel, pitch, energy à la longueur maximale du batch.
    """
    # Filtrer les exemples invalides
    batch = [b for b in batch if b is not None]
    if not batch:
        return None

    def pad_1d(seqs: list[Tensor], pad_val: float = 0.0) -> tuple[Tensor, Tensor]:
        max_len = max(s.shape[0] for s in seqs)
        padded = torch.stack([
            F.pad(s, (0, max_len - s.shape[0]), value=pad_val) for s in seqs
        ])
        mask = torch.stack([
            torch.arange(max_len) >= s.shape[0] for s in seqs
        ])
        return padded, mask

    def pad_2d(seqs: list[Tensor]) -> Tensor:
        max_len = max(s.shape[0] for s in seqs)
        d = seqs[0].shape[1]
        out = torch.zeros(len(seqs), max_len, d)
        for i, s in enumerate(seqs):
            out[i, :s.shape[0]] = s
        return out

    tokens,    src_mask = pad_1d([b["tokens"]    for b in batch], pad_val=0)
    durations, _        = pad_1d([b["durations"] for b in batch], pad_val=0)
    log_d_gt,  _        = pad_1d([b["log_d_gt"]  for b in batch])
    pitch_gt,  _        = pad_1d([b["pitch_gt"]  for b in batch])
    energy_gt, _        = pad_1d([b["energy_gt"] for b in batch])
    mel_gt              = pad_2d([b["mel_gt"]     for b in batch])

    return {
        "tokens":    tokens.long(),
        "src_mask":  src_mask,
        "durations": durations.long(),
        "log_d_gt":  log_d_gt,
        "mel_gt":    mel_gt,
        "pitch_gt":  pitch_gt,
        "energy_gt": energy_gt,
    }


# ── Factory : construit train/val DataLoaders depuis data/ ───────────────────

def build_dataloaders(
    data_dir: str,
    lang: str,
    task: str,
    tokenizer,
    cfg,
    batch_size: int = 4,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader | None]:
    """
    Construit les DataLoader train et validation depuis les parquets locaux.

    Cherche les fichiers :
        data/{lang}_{task}_train.parquet.parts
        data/{lang}_{task}_validation.parquet.parts
        data/{lang}_{task}_test.parquet.parts    (ajouté au train si présent)

    Returns:
        train_loader, val_loader (val_loader peut être None)
    """
    data_dir = Path(data_dir)

    # ── Train : train + test ──────────────────────────────────────────────────
    train_files: list[Path] = []
    for split in ("train", "test"):
        train_files.extend(_discover_split_parquets(data_dir, lang, task, split))

    if not train_files:
        raise FileNotFoundError(
            f"Aucun fichier parquet train/test trouvé dans {data_dir}. "
            f"Lancez d'abord : uv run python main.py download --lang {lang} --task {task}"
        )

    train_dataset = WaxalTTSDataset(
        parquet_paths=train_files,
        tokenizer=tokenizer,
        max_text_len=cfg.max_text_len,
        max_mel_len=cfg.max_mel_len,
        sample_rate=SAMPLE_RATE,
    )

    # ── Validation ────────────────────────────────────────────────────────────
    val_files = _discover_split_parquets(data_dir, lang, task, "validation")
    val_dataset = None
    if val_files:
        val_dataset = WaxalTTSDataset(
            parquet_paths=val_files,
            tokenizer=tokenizer,
            max_text_len=cfg.max_text_len,
            max_mel_len=cfg.max_mel_len,
            sample_rate=SAMPLE_RATE,
        )

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_tts,
        num_workers=num_workers,
        drop_last=False,
    )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_tts,
            num_workers=num_workers,
        )

    n_train = len(train_dataset)
    n_val   = len(val_dataset) if val_dataset else 0
    print(f"Dataset — train: {n_train} ex. | val: {n_val} ex.")
    return train_loader, val_loader
