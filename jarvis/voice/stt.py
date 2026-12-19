"""Offline faster-whisper speech recognition."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable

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
except Exception:
    WhisperModel = None


def _error(reason: str) -> None:
    """Log only a safe error type or reason."""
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
    except Exception:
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
        _error(type(error).__name__)
        return False


def transcribe(audio: Any) -> str:
    """Transcribe audio offline and never raise an exception."""
    global _LAST_SPEECH_SECONDS, _LAST_TRANSCRIPT
    if audio is None or _MODEL is None:
        _error("model_not_ready")
        return ""
    try:
        language = None if config.STT_LANGUAGE == "auto" else config.STT_LANGUAGE
        segments, _ = _MODEL.transcribe(audio, language=language, vad_filter=True, vad_parameters={"threshold": float(config.STT_VAD_THRESHOLD)})
        segment_list = list(segments)
        _LAST_SPEECH_SECONDS = sum(max(0.0, float(getattr(segment, "end", 0)) - float(getattr(segment, "start", 0))) for segment in segment_list)
        text = " ".join(str(segment.text).strip() for segment in segment_list).strip()
        _LAST_TRANSCRIPT = text
        LOGGER.info("stt success=true model=%s", config.STT_MODEL_SIZE)
        return text
    except Exception as error:
        _error(type(error).__name__)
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
