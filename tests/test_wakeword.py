"""Tests for the isolated wake-word detector."""
from pathlib import Path

import numpy as np
import pytest

from jarvis.voice import wakeword


def _model_files(directory: Path) -> None:
    """Create non-empty stand-ins for the three model files."""
    for name in (
        wakeword.WAKEWORD_MODEL_NAME,
        wakeword.EMBEDDING_MODEL_NAME,
        wakeword.MELSPECTROGRAM_MODEL_NAME,
    ):
        (directory / name).write_bytes(b"onnx")


class FakeModel:
    """Minimal openWakeWord-compatible model double."""

    def __init__(self, score: float = 0.0) -> None:
        self.score = score
        self.predictions = []
        self.reset_count = 0

    def predict(self, audio: np.ndarray) -> dict[str, float]:
        """Record the frame and return a deterministic score."""
        self.predictions.append(audio)
        return {"hey_jarvis_v0.1": self.score}

    def reset(self) -> None:
        """Record a state reset."""
        self.reset_count += 1


def _detector(tmp_path: Path, score: float = 0.0) -> tuple[wakeword.WakeWordDetector, FakeModel, list[tuple[Path, Path, Path]]]:
    """Build a detector with a fake model and capture its local paths."""
    _model_files(tmp_path)
    fake = FakeModel(score)
    paths: list[tuple[Path, Path, Path]] = []

    def loader(wakeword_path: Path, embedding_path: Path, melspectrogram_path: Path) -> FakeModel:
        """Capture the paths passed to the model loader."""
        paths.append((wakeword_path, embedding_path, melspectrogram_path))
        return fake

    detector = wakeword.WakeWordDetector(model_directory=tmp_path, model_loader=loader)
    return detector, fake, paths


def test_model_loads_with_the_three_local_paths(tmp_path):
    """The detector passes all required local ONNX paths to the loader."""
    detector, _, paths = _detector(tmp_path)
    assert paths == [
        (tmp_path / wakeword.WAKEWORD_MODEL_NAME, tmp_path / wakeword.EMBEDDING_MODEL_NAME, tmp_path / wakeword.MELSPECTROGRAM_MODEL_NAME)
    ]
    detector.close()


def test_missing_model_file_has_actionable_error(tmp_path):
    """A missing model explains where the files must be placed."""
    with pytest.raises(FileNotFoundError, match="models/wakeword"):
        wakeword.WakeWordDetector(model_directory=tmp_path, model_loader=lambda *_: FakeModel())


def test_valid_int16_mono_audio_is_accepted(tmp_path):
    """A valid 16 kHz mono PCM frame reaches the model."""
    detector, fake, _ = _detector(tmp_path, score=0.7)
    audio = np.zeros(1600, dtype=np.int16)
    result = detector.detect(audio)
    assert result.detected is True
    assert result.score == pytest.approx(0.7)
    assert fake.predictions == [audio]
    assert detector.processed_frames == 1
    assert detector.last_inference_seconds >= 0
    assert detector.last_score == pytest.approx(0.7)


def test_slow_inference_duration_is_recorded(tmp_path, monkeypatch):
    """Inference timing remains available without retaining audio data."""
    detector, _, _ = _detector(tmp_path, score=0.7)
    clock = iter((10.0, 10.125))
    monkeypatch.setattr(wakeword.time, "perf_counter", lambda: next(clock))
    detector.detect(np.zeros(1280, dtype=np.int16))
    assert detector.last_inference_seconds == pytest.approx(0.125)


@pytest.mark.parametrize("audio", [np.zeros(1600, dtype=np.float32), np.zeros((2, 1600), dtype=np.int16)])
def test_invalid_audio_is_rejected(tmp_path, audio):
    """Non-int16 or non-mono frames are rejected before prediction."""
    detector, fake, _ = _detector(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        detector.detect(audio)
    assert fake.predictions == []


def test_invalid_sample_rate_and_empty_audio_are_rejected(tmp_path):
    """The fixed sample-rate contract and non-empty frame requirement are enforced."""
    detector, _, _ = _detector(tmp_path)
    with pytest.raises(ValueError, match="16000"):
        detector.detect(np.zeros(1600, dtype=np.int16), sample_rate=8000)
    with pytest.raises(ValueError, match="empty"):
        detector.detect(np.array([], dtype=np.int16))


def test_detection_threshold_and_below_threshold_result(tmp_path):
    """Scores at or above the configured threshold detect the wake word."""
    detector, _, _ = _detector(tmp_path, score=0.5)
    assert detector.detect(np.zeros(1280, dtype=np.int16)).detected is True
    detector.close()

    detector, _, _ = _detector(tmp_path, score=0.49)
    result = detector.detect(np.zeros(1280, dtype=np.int16))
    assert result.detected is False
    assert result.threshold == 0.5


def test_threshold_configuration_works(tmp_path):
    """A custom threshold changes the detection decision and is returned."""
    detector, _, _ = _detector(tmp_path, score=0.6)
    detector.threshold = 0.7
    result = detector.detect(np.zeros(1280, dtype=np.int16))
    assert result == wakeword.WakeWordResult(False, 0.6, 0.7)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_threshold_is_rejected(tmp_path, threshold):
    """Invalid thresholds cannot weaken detection safeguards."""
    _model_files(tmp_path)
    with pytest.raises(ValueError):
        wakeword.WakeWordDetector(threshold=threshold, model_directory=tmp_path, model_loader=lambda *_: FakeModel())


def test_reset_resets_prediction_state(tmp_path):
    """Reset delegates to the openWakeWord state reset."""
    detector, fake, _ = _detector(tmp_path)
    detector.reset()
    assert fake.reset_count == 1


def test_close_is_idempotent_and_detect_after_close_is_clear(tmp_path):
    """Repeated cleanup is safe and closed detectors cannot predict."""
    detector, _, _ = _detector(tmp_path)
    detector.close()
    detector.close()
    with pytest.raises(RuntimeError, match="closed"):
        detector.detect(np.zeros(1280, dtype=np.int16))
