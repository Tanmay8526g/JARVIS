"""Offline Hey JARVIS wake-word detection."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

SAMPLE_RATE = 16000
DEFAULT_THRESHOLD = 0.5
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models" / "wakeword"
WAKEWORD_MODEL_NAME = "hey_jarvis_v0.1.onnx"
EMBEDDING_MODEL_NAME = "embedding_model.onnx"
MELSPECTROGRAM_MODEL_NAME = "melspectrogram.onnx"


@dataclass(frozen=True)
class WakeWordResult:
    """Represent one wake-word prediction."""

    detected: bool
    score: float
    threshold: float


def _load_model(
    wakeword_path: Path,
    embedding_path: Path,
    melspectrogram_path: Path,
) -> Any:
    """Load openWakeWord with the explicitly selected local ONNX models."""
    from openwakeword.model import Model

    return Model(
        wakeword_models=[str(wakeword_path)],
        inference_framework="onnx",
        embedding_model_path=str(embedding_path),
        melspec_model_path=str(melspectrogram_path),
    )


class WakeWordDetector:
    """Detect Hey JARVIS from caller-provided 16 kHz mono PCM frames."""

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        model_directory: Path | str | None = None,
        model_loader: Callable[[Path, Path, Path], Any] | None = None,
    ) -> None:
        """Load local ONNX models without opening an audio device or downloading files."""
        self._threshold = self._validate_threshold(threshold)
        directory = Path(model_directory) if model_directory is not None else MODEL_DIRECTORY
        paths = (
            directory / WAKEWORD_MODEL_NAME,
            directory / EMBEDDING_MODEL_NAME,
            directory / MELSPECTROGRAM_MODEL_NAME,
        )
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing wake-word model: {path}. "
                    "Place the three ONNX files in models/wakeword."
                )
            if path.stat().st_size <= 0:
                raise ValueError(f"Wake-word model is empty: {path}")
        loader = model_loader or _load_model
        self._model = loader(paths[0], paths[1], paths[2])
        self._model_label = Path(paths[0]).stem
        self._processed_frames = 0
        self._last_inference_seconds = 0.0
        self._last_score = 0.0

    @property
    def processed_frames(self) -> int:
        """Return the number of audio frames scored by the detector."""
        return self._processed_frames

    @property
    def last_inference_seconds(self) -> float:
        """Return the duration of the most recent model inference."""
        return self._last_inference_seconds

    @property
    def last_score(self) -> float:
        """Return the most recent wake-word score."""
        return self._last_score

    @property
    def threshold(self) -> float:
        """Return the configured detection threshold."""
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        """Validate and update the detection threshold."""
        self._threshold = self._validate_threshold(value)

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        """Return a finite detection threshold between zero and one."""
        try:
            value = float(threshold)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Wake-word threshold must be a finite number from 0 to 1") from error
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Wake-word threshold must be a finite number from 0 to 1")
        return value

    def detect(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> WakeWordResult:
        """Score one non-empty 1-D int16 mono frame at 16 kHz."""
        if self._model is None:
            raise RuntimeError("Wake-word detector is closed")
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Wake-word audio must use {SAMPLE_RATE} Hz")
        if not isinstance(audio, np.ndarray):
            raise TypeError("Wake-word audio must be a NumPy array")
        if audio.dtype != np.int16:
            raise TypeError("Wake-word audio must use int16 PCM samples")
        if audio.ndim != 1:
            raise ValueError("Wake-word audio must be a 1-D mono array")
        if audio.size == 0:
            raise ValueError("Wake-word audio frame must not be empty")

        started = time.perf_counter()
        predictions = self._model.predict(audio)
        self._last_inference_seconds = time.perf_counter() - started
        self._processed_frames += 1
        if not isinstance(predictions, dict) or self._model_label not in predictions:
            raise ValueError("Wake-word model returned no Hey JARVIS prediction")
        try:
            score = float(predictions[self._model_label])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Wake-word model returned an invalid prediction score") from error
        if not np.isfinite(score):
            raise ValueError("Wake-word model returned a non-finite prediction score")
        self._last_score = score
        return WakeWordResult(detected=score >= self.threshold, score=score, threshold=self.threshold)

    def reset(self) -> None:
        """Clear the openWakeWord prediction and feature buffers."""
        if self._model is not None:
            self._model.reset()

    def close(self) -> None:
        """Release the detector reference; repeated cleanup is safe."""
        self._model = None
