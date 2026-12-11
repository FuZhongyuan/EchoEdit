import json

import pytest
import soundfile as sf
import torch

from echoedit.cli import main
from echoedit.datasets import iter_dataset
from echoedit.sa3 import StableAudio3Editor


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "datasets"
    audio_dir = root / "audios" / "rep"
    audio_dir.mkdir(parents=True)
    records = [
        {"Uid": "clip", "Original_prompt": "Rain", "Target_prompt": "Snow"},
        {"Uid": "missing", "Original_prompt": "Rain", "Target_prompt": "Snow"},
    ]
    (root / "rep_meta.json").write_text(json.dumps(records), encoding="utf-8")
    sf.write(audio_dir / "clip.wav", [0.0, 0.1, -0.1], 16000)
    return root


def test_dataset_pairs_and_missing_waveform(dataset) -> None:
    records = iter_dataset(dataset, "rep")
    first = next(records)
    assert (first.uid, first.source_prompt, first.target_prompt) == (
        "clip",
        "Rain",
        "Snow",
    )
    assert first.audio_path == dataset / "audios" / "rep" / "clip.wav"
    with pytest.raises(FileNotFoundError, match="missing.wav"):
        next(records)


def test_dataset_cli_routes_selected_method_and_writes_audio(
    dataset, tmp_path, monkeypatch
):
    class TestEditor:
        device = torch.device("cpu")

        def edit_waveform(self, waveform, rate, source_prompt, target_prompt, **kwargs):
            assert waveform.shape == (1, 3)
            assert (source_prompt, target_prompt) == ("Rain", "Snow")
            assert kwargs["method"] == "echoedit+"
            assert kwargs["config"].active_steps == 6
            assert kwargs["generator"].initial_seed() == 42
            return waveform, rate

    monkeypatch.setattr(
        StableAudio3Editor, "from_pretrained", lambda *args, **kwargs: TestEditor()
    )
    output = tmp_path / "output"
    main(
        [
            "dataset",
            "--method",
            "echoedit+",
            "--dataset-dir",
            str(dataset),
            "--category",
            "rep",
            "--limit",
            "1",
            "--output-dir",
            str(output),
            "--steps",
            "8",
            "--n-max",
            "6",
        ]
    )
    info = sf.info(output / "echoedit+" / "rep" / "clip.wav")
    assert (info.samplerate, info.channels, info.frames) == (16000, 1, 3)
