import numpy as np
import polars as pl

from model.config import WaxalTTSConfig
from tts_dataset import _normalize_feature, build_dataloaders


class _FakeTokenizer:
    def encode(self, text, add_bos=True, add_eos=True):
        return [1, 2, 3]


def test_normalize_feature_standardizes_values():
    values = np.array([100.0, 200.0, 300.0], dtype=np.float32)

    normalized = _normalize_feature(values)

    assert normalized.shape == values.shape
    assert np.isclose(normalized.mean(), 0.0, atol=1e-6)
    assert np.isclose(normalized.std(), 1.0, atol=1e-6)


def test_build_dataloaders_skips_invalid_parquet(tmp_path, monkeypatch):
    train_parts = tmp_path / "wol_tts_train.parquet.parts"
    test_parts = tmp_path / "wol_tts_test.parquet.parts"
    train_parts.mkdir()
    test_parts.mkdir()
    (train_parts / "part_000000000000_000000000001.parquet").touch()
    (test_parts / "part_000000000000_000000000001.parquet").touch()

    good_frame = pl.DataFrame(
        {
            "text": ["hello"],
            "audio": [{"bytes": b"fake"}],
        }
    )

    def fake_read_parquet(path):
        if "wol_tts_train.parquet.parts" in str(path):
            raise pl.exceptions.ComputeError("parquet: File out of specification")
        return good_frame

    monkeypatch.setattr("tts_dataset.pl.read_parquet", fake_read_parquet)

    train_loader, val_loader = build_dataloaders(
        data_dir=str(tmp_path),
        lang="wol",
        task="tts",
        tokenizer=_FakeTokenizer(),
        cfg=WaxalTTSConfig(),
        batch_size=1,
    )

    assert len(train_loader.dataset) == 1
    assert val_loader is None
