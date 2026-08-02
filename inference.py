"""
Inférence TTS — waxalNLP

Synthétise du texte en audio (fichier WAV) via :
    texte → WaxalTTS → mel spectrogram → Griffin-Lim → WAV

Usage :
    uv run python inference.py \\
        --text "bonjour tout le monde" \\
        --checkpoint checkpoints/waxal_tts_epoch010.pt \\
        --tokenizer tokenizer/waxal.model \\
        --output output.wav
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
import numpy as np

from model.config import WaxalTTSConfig
from model.tts_model import WaxalTTS


def mel_to_wav_griffin_lim(
    mel: np.ndarray,
    sample_rate: int = 22_050,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    n_mels: int = 80,
    n_iter: int = 60,
    fmin: float = 0.0,
    fmax: float = 8_000.0,
) -> np.ndarray:
    """
    Convertit un spectrogramme mel (log) en signal WAV via Griffin-Lim.

    Args:
        mel        : (T, n_mels) — mel en dB ou log
        sample_rate: fréquence d'échantillonnage
        n_iter     : itérations Griffin-Lim
    Returns:
        signal WAV (float32)
    """
    try:
        import librosa
    except ImportError:
        raise ImportError("Installer librosa : uv add librosa")

    # Dé-normalisation du mel (assumption : valeurs normalisées entre -1 et 1)
    mel_db = mel * 80.0 - 20.0  # approximation inverse normalisation
    mel_power = librosa.db_to_power(mel_db)  # (T, n_mels) → linéaire

    # Inversion du filtre mel
    mel_basis = librosa.filters.mel(
        sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    # pseudo-inverse : (n_fft//2+1, T)
    spec = np.dot(np.linalg.pinv(mel_basis), mel_power.T)
    spec = np.maximum(spec, 1e-10)

    # Griffin-Lim
    wav = librosa.griffinlim(
        spec, n_iter=n_iter, hop_length=hop_length, win_length=win_length
    )
    return wav.astype(np.float32)


def synthesize(
    text: str,
    model: WaxalTTS,
    tokenizer,                      # WaxalTokenizer | None
    sample_rate: int = 22_050,
) -> np.ndarray:
    """
    Synthétise un texte en tableau audio numpy.

    Args:
        text       : texte à synthétiser
        model      : WaxalTTS chargé
        tokenizer  : WaxalTokenizer (None → ids aléatoires pour test)
        sample_rate: fréquence d'échantillonnage de sortie
    Returns:
        (N,) float32 — signal audio
    """
    model.eval()

    with torch.no_grad():
        if tokenizer is not None:
            ids = tokenizer.encode(text)
        else:
            # Fallback debug : encode naïf caractère par caractère
            ids = [ord(c) % 100 + 4 for c in text]
            ids = [1] + ids + [2]

        tokens = torch.tensor([ids], dtype=torch.long)   # (1, T_text)

        mel_after, *_ = model(tokens)                    # (1, T_mel, 80)
        mel = mel_after[0].cpu().numpy()                 # (T_mel, 80)

    wav = mel_to_wav_griffin_lim(mel, sample_rate=sample_rate, n_mels=model.cfg.n_mels)
    return wav


def save_wav(wav: np.ndarray, path: str, sample_rate: int = 22_050) -> None:
    """Sauvegarde le signal audio en fichier WAV."""
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("Installer soundfile : uv add soundfile")
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path_obj, wav, sample_rate)
    print(f"Audio sauvegardé : {path}  ({len(wav)/sample_rate:.2f}s)")


def resolve_output_paths(output: str, reference_audio: str | None = None) -> tuple[Path, Path | None]:
    """Résout les chemins de sortie pour la prédiction et l'audio original."""
    output_path = Path(output)

    if reference_audio is None:
        return output_path, None

    if output_path.suffix:
        prediction_path = output_path
        reference_path = output_path.with_name(f"{output_path.stem}_original{output_path.suffix}")
        return prediction_path, reference_path

    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / "prediction.wav", output_path / "original.wav"


def save_reference_audio(reference_audio: str, output_path: Path) -> None:
    """Copie l'audio original vers le chemin de sortie choisi."""
    source_path = Path(reference_audio)
    if not source_path.exists():
        raise FileNotFoundError(f"Audio original introuvable : {reference_audio}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, output_path)
    print(f"Audio original sauvegardé : {output_path}")


def load_model(checkpoint_path: str, cfg: WaxalTTSConfig | None = None) -> WaxalTTS:
    """Charge un modèle depuis un checkpoint .pt."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if cfg is None:
        cfg = WaxalTTSConfig(**ckpt["config"])
    model = WaxalTTS(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Modèle chargé depuis {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthèse vocale WaxalTTS")
    parser.add_argument("--text",        required=True,           help="Texte à synthétiser")
    parser.add_argument("--checkpoint",  default=None,            help="Checkpoint .pt")
    parser.add_argument("--tokenizer",   default=None,            help="Modèle SentencePiece .model")
    parser.add_argument("--output",      default="output.wav",    help="Fichier WAV de sortie")
    parser.add_argument("--reference_audio", default=None, help="Audio original à sauvegarder en parallèle")
    parser.add_argument("--sample_rate", default=22_050, type=int)
    args = parser.parse_args()

    cfg = WaxalTTSConfig()

    if args.checkpoint and Path(args.checkpoint).exists():
        model = load_model(args.checkpoint, cfg)
    else:
        print("[WARN] Aucun checkpoint fourni — modèle non entraîné (pour test uniquement)")
        model = WaxalTTS(cfg)
        model.eval()

    tokenizer = None
    if args.tokenizer and Path(args.tokenizer).exists():
        from tokenizer.tokenizer import WaxalTokenizer
        tokenizer = WaxalTokenizer.from_file(args.tokenizer)
        print(f"Tokenizer chargé : vocab={tokenizer.vocab_size}")

    wav = synthesize(args.text, model, tokenizer, sample_rate=args.sample_rate)
    prediction_path, reference_path = resolve_output_paths(args.output, args.reference_audio)
    save_wav(wav, str(prediction_path), sample_rate=args.sample_rate)

    if reference_path is not None and args.reference_audio is not None:
        save_reference_audio(args.reference_audio, reference_path)


if __name__ == "__main__":
    main()
