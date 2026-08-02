import polars as pl

from tokenizer.train_tokenizer import export_texts_from_parquet


def test_export_texts_from_parquet_parts_without_merge(tmp_path):
    train_parts_dir = tmp_path / "wol_tts_train.parquet.parts"
    train_parts_dir.mkdir()
    output_text = tmp_path / "all_texts.txt"

    pl.DataFrame({"text": ["a", " "]}).write_parquet(
        train_parts_dir / "part_000000000000_000000000002.parquet"
    )
    pl.DataFrame({"text": ["b"]}).write_parquet(
        train_parts_dir / "part_000000000002_000000000003.parquet"
    )

    export_texts_from_parquet(str(tmp_path), str(output_text))

    assert output_text.exists()
    lines = output_text.read_text(encoding="utf-8").splitlines()
    assert lines == ["a", "b"]