import os
import tempfile

import torch

from model.config import WaxalTTSConfig
from model.tts_model import WaxalTTS
from train import _discover_latest_checkpoint, _load_checkpoint


def test_discover_latest_checkpoint_and_resume(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()

    cfg = WaxalTTSConfig()
    model = WaxalTTS(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)

    first = checkpoint_dir / "waxal_tts_epoch001.pt"
    torch.save(
        {
            "epoch": 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        first,
    )

    second = checkpoint_dir / "waxal_tts_epoch002.pt"
    torch.save(
        {
            "epoch": 2,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        second,
    )

    latest = _discover_latest_checkpoint(str(checkpoint_dir))
    assert latest == str(second)

    new_model = WaxalTTS(cfg)
    new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=1e-3)
    new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(new_optimizer, T_max=3)
    resumed_epoch = _load_checkpoint(new_model, new_optimizer, new_scheduler, latest)

    assert resumed_epoch == 2
    assert torch.equal(new_model.state_dict()["mel_linear.weight"], model.state_dict()["mel_linear.weight"])
