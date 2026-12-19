"""Offline faster-whisper speech recognition."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import config

LOGGER = logging.getLogger("jarvis")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_MODEL: Any = None
_MODEL_SIZE: str | None = None
_LAST_SPEECH_SECONDS = 0.0
_LAST_TRANSCRIPT = ""
_MODEL_SIZES = {"tiny": "about 75 MB", "base": "about 145 MB", "small": "about 465 MB"}

try:
    from faster_whisper import WhisperModel
except Exception as error:
    WhisperModel = None
    LOGGER.error(
        "stt success=false reason=faster_whisper_import_error error_type=%s error=%s",
        type(error).__name__,
        str(error),
    )


def _error(reason: str, error: Exception | None = None) -> None:
    """Log only a safe error type or reason."""
    if error is not None:
        LOGGER.error(
            "stt success=false reason=%s error_type=%s error=%s",
            reason,
            type(error).__name__,
            str(error),
        )
        return
    LOGGER.error("stt success=false reason=%s", reason)


def model_status() -> str:
    """Return safe STT engine status text."""
    if WhisperModel is None:
        return "faster-whisper unavailable (install faster-whisper)"
    return f"faster-whisper, model={config.STT_MODEL_SIZE}"


def ensure_model(confirm: Callable[[str], bool] | None = None) -> bool:
    """Load the selected model after typed approval for its first download."""
    global _MODEL, _MODEL_SIZE
    if WhisperModel is None:
        _error("faster_whisper_import_error")
        return False
    size = str(config.STT_MODEL_SIZE).lower()
    if size not in _MODEL_SIZES:
        _error("invalid_model_size")
        return False
    if _MODEL is not None and _MODEL_SIZE == size:
        return True
    try:
        # Loading locally first avoids a prompt and never contacts the network.
        _MODEL = WhisperModel(size, device="cpu", compute_type="int8", local_files_only=True)
        _MODEL_SIZE = size
        LOGGER.info("stt model_ready=true model=%s", size)
        return True
    except Exception as error:
        _error("local_model_load_failed", error)
        _MODEL = None
        _MODEL_SIZE = None
    prompt = f"The offline speech model '{size}' is {_MODEL_SIZES[size]} and may download once. Download it now? (y/n)"
    if confirm is None or not confirm(prompt):
        LOGGER.info("stt model_download=declined model=%s", size)
        return False
    try:
        _MODEL = WhisperModel(size, device="cpu", compute_type="int8")
        _MODEL_SIZE = size
        LOGGER.info("stt model_download=success model=%s", size)
        return True
    except Exception as error:
        _error("model_download_failed", error)
        return False


def transcribe(audio: Any) -> str:
    """Transcribe audio offline and never raise an exception."""
    global _LAST_SPEECH_SECONDS, _LAST_TRANSCRIPT
    _LAST_SPEECH_SECONDS = 0.0
    _LAST_TRANSCRIPT = ""
    if audio is None or _MODEL is None:
        _error("model_not_ready")
        return ""
    try:
        language = None if config.STT_LANGUAGE == "auto" else config.STT_LANGUAGE
        segments, _ = _MODEL.transcribe(audio, language=language, vad_filter=True, vad_parameters={"threshold": float(config.STT_VAD_THRESHOLD)})
        segment_list = list(segments)
        if not segment_list:
            samples = np.asarray(audio, dtype="float32")
            sample_count = samples.shape[0] if samples.ndim else samples.size
            values = samples.reshape(-1)
            duration = sample_count / 16000
            peak = float(np.max(np.abs(values))) if values.size else 0.0
            rms = float(np.sqrt(np.mean(np.square(values)))) if values.size else 0.0
            LOGGER.warning(
                "stt success=true segments=0 duration=%.3fs peak=%.6f rms=%.6f",
                duration,
                peak,
                rms,
            )
        _LAST_SPEECH_SECONDS = sum(max(0.0, float(getattr(segment, "end", 0)) - float(getattr(segment, "start", 0))) for segment in segment_list)
        text = " ".join(str(segment.text).strip() for segment in segment_list).strip()
        _LAST_TRANSCRIPT = text
        LOGGER.info("stt success=true model=%s", config.STT_MODEL_SIZE)
        return text
    except Exception as error:
        _error("transcription_failed", error)
        return ""


def list_models_cache() -> list[Path]:
    """Return no private model details; retained for safe diagnostics."""
    return []


def debug_info() -> tuple[float, str]:
    """Return the last diagnostic transcription without logging it."""
    return _LAST_SPEECH_SECONDS, _LAST_TRANSCRIPT


def clear_debug_info() -> None:
    """Clear temporary diagnostic transcription state."""
    global _LAST_SPEECH_SECONDS, _LAST_TRANSCRIPT
    _LAST_SPEECH_SECONDS = 0.0
    _LAST_TRANSCRIPT = ""
