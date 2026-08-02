import sys

import pytest

import main


def test_main_download_uses_cli_args(monkeypatch, tmp_path):
    calls = {}

    def fake_load_examples(**kwargs):
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(main, "load_examples", fake_load_examples)
    monkeypatch.setattr(main, "load_all_splits", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "download",
            "--lang",
            "wol",
            "--task",
            "tts",
            "--split",
            "train",
            "--output",
            str(tmp_path / "download.parquet"),
        ],
    )

    main.main()

    assert calls["lang"] == "wol"
    assert calls["task"] == "tts"
    assert calls["split"] == "train"
    assert calls["output_path"] == str(tmp_path / "download.parquet")


def test_main_reports_download_errors_cleanly(monkeypatch, capsys):
    def fake_load_examples(**kwargs):
        raise RuntimeError("network timeout")

    monkeypatch.setattr(main, "load_examples", fake_load_examples)
    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "download", "--lang", "wol", "--task", "tts", "--split", "train"],
    )

    with pytest.raises(SystemExit) as excinfo:
        main.main()

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "Erreur" in captured.err
    assert "network timeout" in captured.err
