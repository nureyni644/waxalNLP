"""
Boucle d'entraînement — waxalNLP TTS

Utilise les données réelles (train + test) pour l'entraînement,
et le split validation pour l'évaluation.

Si les fichiers parquet sont absents, bascule automatiquement sur
un dataset factice (DummyTTSDataset) pour débogage.

Usage :
    # Avec les données réelles (après download)
    uv run python train.py --lang wol --task tts --tokenizer tokenizer/waxal.model

    # Débogage sans données
    uv run python train.py --dummy
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from model.config import WaxalTTSConfig
from model.tts_model import WaxalTTS
from tts_dataset import build_dataloaders

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── Dummy Dataset (fallback si aucune donnée réelle disponible) ───────────────

class DummyTTSDataset(Dataset):
    """Dataset factice pour tests / débogage sans données réelles."""

    def __init__(self, size: int = 64, cfg: WaxalTTSConfig | None = None) -> None:
        self.size = size
        self.cfg = cfg or WaxalTTSConfig()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        T_text = torch.randint(20, self.cfg.max_text_len // 2, (1,)).item()
        T_mel  = T_text * 5
        durations = torch.ones(T_text, dtype=torch.long) * 5
        return {
            "tokens":    torch.randint(4, self.cfg.vocab_size, (T_text,)),
            "durations": durations,
            "mel_gt":    torch.randn(T_mel, self.cfg.n_mels),
            "pitch_gt":  torch.rand(T_mel) * 400,
            "energy_gt": torch.rand(T_mel) * 200,
            "log_d_gt":  torch.log(durations.float() + 1),
        }


def _dummy_collate(batch: list[dict]) -> dict:
    """Collate minimal pour DummyTTSDataset."""
    def pad_1d(seqs, pad_val=0.0):
        mx = max(s.shape[0] for s in seqs)
        padded = torch.stack([F.pad(s, (0, mx - s.shape[0]), value=pad_val) for s in seqs])
        mask   = torch.stack([torch.arange(mx) >= s.shape[0] for s in seqs])
        return padded, mask

    def pad_2d(seqs):
        mx, d = max(s.shape[0] for s in seqs), seqs[0].shape[1]
        out = torch.zeros(len(seqs), mx, d)
        for i, s in enumerate(seqs):
            out[i, :s.shape[0]] = s
        return out

    tokens, src_mask = pad_1d([b["tokens"]    for b in batch], 0)
    durations, _     = pad_1d([b["durations"] for b in batch], 0)
    log_d_gt, _      = pad_1d([b["log_d_gt"]  for b in batch])
    pitch_gt, _      = pad_1d([b["pitch_gt"]  for b in batch])
    energy_gt, _     = pad_1d([b["energy_gt"] for b in batch])
    return {
        "tokens":    tokens.long(),
        "src_mask":  src_mask,
        "durations": durations.long(),
        "log_d_gt":  log_d_gt,
        "mel_gt":    pad_2d([b["mel_gt"] for b in batch]),
        "pitch_gt":  pitch_gt,
        "energy_gt": energy_gt,
    }


# ── Checkpoints ─────────────────────────────────────────────────────────────

def _discover_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """Retourne le chemin du dernier checkpoint enregistré."""
    pattern = os.path.join(checkpoint_dir, "waxal_tts_epoch*.pt")
    checkpoints = sorted(glob.glob(pattern))
    return checkpoints[-1] if checkpoints else None


def _load_checkpoint(
    model: WaxalTTS,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    checkpoint_path: str,
) -> int:
    """Recharge un checkpoint et retourne l'epoch de départ."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None and "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    return int(checkpoint.get("epoch", 0))


# ── Loss ──────────────────────────────────────────────────────────────────────

def tts_loss(
    mel_after:   torch.Tensor,
    mel_before:  torch.Tensor,
    mel_gt:      torch.Tensor,
    log_d_pred:  torch.Tensor,
    log_d_gt:    torch.Tensor,
    pitch_pred:  torch.Tensor,
    pitch_gt:    torch.Tensor,
    energy_pred: torch.Tensor,
    energy_gt:   torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Loss robuste pour stabiliser l'entraînement TTS."""
    T_mel  = mel_gt.shape[1]
    T_text = log_d_gt.shape[1]

    mel_after   = mel_after [:, :T_mel]
    mel_before  = mel_before[:, :T_mel]
    pitch_pred  = pitch_pred [:, :T_mel]
    energy_pred = energy_pred[:, :T_mel]

    loss_mel_a  = F.l1_loss(mel_after,  mel_gt)
    loss_mel_b  = F.l1_loss(mel_before, mel_gt)
    loss_dur    = F.l1_loss(log_d_pred[:, :T_text], log_d_gt)
    loss_pitch  = F.l1_loss(pitch_pred,  pitch_gt[:, :T_mel])
    loss_energy = F.l1_loss(energy_pred, energy_gt[:, :T_mel])

    total = 1.0 * loss_mel_a + 0.5 * loss_mel_b + 0.2 * loss_dur + 0.1 * loss_pitch + 0.1 * loss_energy
    return total, {
        "mel_after":  loss_mel_a.item(),
        "mel_before": loss_mel_b.item(),
        "duration":   loss_dur.item(),
        "pitch":      loss_pitch.item(),
        "energy":     loss_energy.item(),
    }


# ── Boucle d'entraînement ─────────────────────────────────────────────────────

def _run_batch(model, batch, optimizer, grad_clip, training: bool):
    """Exécute un forward (+backward si training) sur un batch."""
    tokens    = batch["tokens"]
    src_mask  = batch["src_mask"]
    durations = batch["durations"]
    mel_gt    = batch["mel_gt"]
    pitch_gt  = batch["pitch_gt"]
    energy_gt = batch["energy_gt"]
    log_d_gt  = batch["log_d_gt"]

    mel_after, mel_before, log_d_pred, pitch_pred, energy_pred = model(
        tokens,
        src_key_padding_mask=src_mask,
        target_durations=durations,
        target_pitch=pitch_gt,
        target_energy=energy_gt,
        max_mel_len=mel_gt.shape[1],
    )
    loss, details = tts_loss(
        mel_after, mel_before, mel_gt,
        log_d_pred, log_d_gt,
        pitch_pred, pitch_gt,
        energy_pred, energy_gt,
    )
    if training:
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
    return loss.item(), details


# ── Early Stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    """Gestionnaire d'arrêt précoce basé sur la perte de validation."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: float | None = None
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Met à jour le compteur d'EarlyStopping. Retourne True si une amélioration a lieu."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False


def train(
    cfg: WaxalTTSConfig,
    data_dir: str = "data/",
    lang: str = "wol",
    task: str = "tts",
    tokenizer_path: str | None = None,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-3,
    grad_clip: float = 1.0,
    checkpoint_dir: str = "checkpoints/",
    log_dir: str = "runs/",
    log_every: int = 10,
    patience: int = 5,
    use_dummy: bool = False,
    resume: bool = False,
    resume_from: str | None = None,
) -> None:
    """Boucle d'entraînement principale avec suivi TensorBoard et Early Stopping."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)
    early_stopper = EarlyStopping(patience=patience) if patience > 0 else None

    print("=== WaxalTTS — Entraînement CPU ===")
    model = WaxalTTS(cfg)
    print(f"Paramètres : {model.count_parameters() / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=max(lr, 1e-4), weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch = 1
    checkpoint_path: str | None = None
    if resume_from is not None:
        checkpoint_path = resume_from
    elif resume:
        checkpoint_path = _discover_latest_checkpoint(checkpoint_dir)

    if checkpoint_path is not None and Path(checkpoint_path).exists():
        print(f"Reprise depuis le checkpoint : {checkpoint_path}")
        resumed_epoch = _load_checkpoint(model, optimizer, scheduler, checkpoint_path)
        start_epoch = resumed_epoch + 1
    elif resume or resume_from is not None:
        print("Aucun checkpoint valide trouvé pour la reprise. Démarrage depuis le début.")

    # ── Chargement des données ─────────────────────────────────────────────────
    val_loader: DataLoader | None = None

    if use_dummy:
        print("[MODE DUMMY] Utilisation de données synthétiques.")
        dummy = DummyTTSDataset(size=128, cfg=cfg)
        train_loader: DataLoader = DataLoader(
            dummy, batch_size=batch_size, shuffle=True, collate_fn=_dummy_collate
        )
    else:
        # Charger le tokenizer BPE
        tokenizer = None
        if tokenizer_path and Path(tokenizer_path).exists():
            from tokenizer.tokenizer import WaxalTokenizer
            tokenizer = WaxalTokenizer.from_file(tokenizer_path)
            print(f"Tokenizer BPE chargé : vocab={tokenizer.vocab_size}")
        else:
            print("[WARN] Tokenizer absent → mode dummy activé.")
            use_dummy = True

        if not use_dummy:
            try:
                train_loader, val_loader = build_dataloaders(
                    data_dir=data_dir,
                    lang=lang,
                    task=task,
                    tokenizer=tokenizer,
                    cfg=cfg,
                    batch_size=batch_size,
                )
            except FileNotFoundError as e:
                print(f"[WARN] {e}")
                print("→ Bascule sur dataset dummy.")
                dummy = DummyTTSDataset(size=128, cfg=cfg)
                train_loader = DataLoader(
                    dummy, batch_size=batch_size, shuffle=True, collate_fn=_dummy_collate
                )
        else:
            dummy = DummyTTSDataset(size=128, cfg=cfg)
            train_loader = DataLoader(
                dummy, batch_size=batch_size, shuffle=True, collate_fn=_dummy_collate
            )

    global_step = 0

    # ── Boucle epochs ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        t0 = time.time()

        for step, batch in enumerate(train_loader, 1):
            if batch is None:
                continue
            global_step += 1
            loss, details = _run_batch(model, batch, optimizer, grad_clip, training=True)
            total_loss += loss
            n_batches  += 1

            # Enregistrement métriques par pas TensorBoard
            writer.add_scalar("Loss/train_step", loss, global_step)
            writer.add_scalar("Loss_details/mel_after", details["mel_after"], global_step)
            writer.add_scalar("Loss_details/mel_before", details["mel_before"], global_step)
            writer.add_scalar("Loss_details/duration", details["duration"], global_step)
            writer.add_scalar("Loss_details/pitch", details["pitch"], global_step)
            writer.add_scalar("Loss_details/energy", details["energy"], global_step)

            if step % log_every == 0:
                print(
                    f"Epoch {epoch:03d} | Step {step:04d} | Loss {loss:.4f} | "
                    f"mel={details['mel_after']:.3f} "
                    f"dur={details['duration']:.3f} "
                    f"pitch={details['pitch']:.3f}"
                )

        scheduler.step()
        avg_train = total_loss / max(n_batches, 1)
        elapsed   = time.time() - t0

        writer.add_scalar("Loss/train_epoch", avg_train, epoch)
        writer.add_scalar("LearningRate", scheduler.get_last_lr()[0], epoch)

        print(f"── Epoch {epoch:03d} | Train: {avg_train:.4f} | {elapsed:.1f}s")

        # ── Validation ─────────────────────────────────────────────────────────
        monitored_loss = avg_train
        if val_loader is not None:
            model.eval()
            val_loss, n_val = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    if batch is None:
                        continue
                    loss, _ = _run_batch(model, batch, optimizer, grad_clip, training=False)
                    val_loss += loss
                    n_val += 1
            monitored_loss = val_loss / max(n_val, 1)
            writer.add_scalar("Loss/val_epoch", monitored_loss, epoch)
            print(f"              Val:   {monitored_loss:.4f}")

        # ── Checkpoints (Régulier & Best Model) ──────────────────────────────
        ckpt_data = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "config": cfg.__dict__,
        }
        ckpt = os.path.join(checkpoint_dir, f"waxal_tts_epoch{epoch:03d}.pt")
        torch.save(ckpt_data, ckpt)
        print(f"   Checkpoint → {ckpt}")

        # Early Stopping check & sauvegarde du meilleur modèle
        if early_stopper is not None:
            is_best = early_stopper.step(monitored_loss)
            if is_best:
                best_ckpt = os.path.join(checkpoint_dir, "waxal_tts_best.pt")
                torch.save(ckpt_data, best_ckpt)
                print(f"   ★ Meilleur modèle sauvegardé → {best_ckpt}")

            if early_stopper.should_stop:
                print(
                    f"\n[EarlyStopping] Arrêt précoce déclenché à l'époque {epoch:03d}. "
                    f"Aucune amélioration depuis {early_stopper.patience} époques."
                )
                break

    writer.flush()
    writer.close()
    print(f"Journaux TensorBoard enregistrés dans : {log_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner WaxalTTS")
    parser.add_argument("--data_dir",       default="data/",      help="Répertoire des fichiers parquet")
    parser.add_argument("--lang",           default="wol",        help="Code langue (défaut: wol)")
    parser.add_argument("--task",           default="tts",        help="Tâche (défaut: tts)")
    parser.add_argument("--tokenizer",      default=None,         help="Modèle SentencePiece .model")
    parser.add_argument("--epochs",         default=10, type=int)
    parser.add_argument("--batch_size",     default=4,  type=int)
    parser.add_argument("--lr",             default=1e-3, type=float)
    parser.add_argument("--checkpoint_dir", default="checkpoints/")
    parser.add_argument("--log_dir",        default="runs/",      help="Répertoire des journaux TensorBoard")
    parser.add_argument("--patience",       default=5,  type=int,  help="Patience pour Early Stopping (0 pour désactiver)")
    parser.add_argument("--dummy",          action="store_true",  help="Données synthétiques (debug)")
    parser.add_argument("--resume",         action="store_true",  help="Reprendre depuis le dernier checkpoint")
    parser.add_argument("--resume_from",    default=None,         help="Chemin exact du checkpoint à charger")
    args = parser.parse_args()

    cfg = WaxalTTSConfig()
    train(
        cfg,
        data_dir=args.data_dir,
        lang=args.lang,
        task=args.task,
        tokenizer_path=args.tokenizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        patience=args.patience,
        use_dummy=args.dummy,
        resume=args.resume,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()

