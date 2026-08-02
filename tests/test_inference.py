from pathlib import Path

from inference import resolve_output_paths, save_reference_audio


def test_resolve_output_paths_with_reference_file():
    prediction_path, reference_path = resolve_output_paths("out.wav", "ref.wav")

    assert prediction_path == Path("out.wav")
    assert reference_path == Path("out_original.wav")


def test_resolve_output_paths_with_reference_directory(tmp_path):
    prediction_path, reference_path = resolve_output_paths(str(tmp_path / "pairs"), "ref.wav")

    assert prediction_path == tmp_path / "pairs" / "prediction.wav"
    assert reference_path == tmp_path / "pairs" / "original.wav"


def test_save_reference_audio_copies_file(tmp_path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"fake wav data")

    target = tmp_path / "nested" / "reference.wav"
    save_reference_audio(str(source), target)

    assert target.read_bytes() == b"fake wav data"