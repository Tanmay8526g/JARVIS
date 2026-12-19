"""Offline microphone recording with energy-based silence detection."""
from __future__ import annotations

import logging
import time
import wave
from pathlib import Path
from typing import Any

from .. import config
from . import tts

LOGGER = logging.getLogger("jarvis")
SAMPLE_RATE = 16000
CHANNELS = 1
MIN_ACTIVE_CHANNEL_RMS = 1e-3
_LAST_ERROR = ""
_LAST_SETTINGS = {
    "sample_rate": SAMPLE_RATE,
    "channels": CHANNELS,
    "device_index": None,
    "device_name": "system default",
    "channel_analysis": [],
    "noise_floor": None,
    "speech_start_threshold": config.STT_SILENCE_THRESHOLD,
    "silence_stop_threshold": config.STT_SILENCE_THRESHOLD,
    "calibration_used": False,
    "stop_reason": "not_started",
}
_HIDDEN_DEVICE_WORDS = ("virtual", "stereo mix", "intelligo", "system virtual line", "pc speaker")

try:
    import numpy as np
    import sounddevice as sd
except Exception:
    np = None
    sd = None


def _set_error(error_type: str) -> None:
    """Store and log only a safe error type."""
    global _LAST_ERROR
    _LAST_ERROR = error_type
    LOGGER.error("recording success=false error_type=%s", error_type)


def last_error() -> str:
    """Return the latest safe recording error type."""
    return _LAST_ERROR


def _all_devices() -> list[dict[str, Any]]:
    """Return all sounddevice entries with stable user numbers."""
    if sd is None:
        return []
    devices = sd.query_devices()
    return [{"number": number, "raw_index": raw_index, "name": str(device.get("name", "")), "inputs": int(device.get("max_input_channels", 0) or 0), "rate": float(device.get("default_samplerate", 0) or 0)} for number, (raw_index, device) in enumerate(enumerate(devices), 1)]


def list_microphones(include_all: bool = False) -> list[tuple[int, str]]:
    """Return stable user numbers and names, hiding unusable entries by default."""
    try:
        devices = _all_devices()
        result = []
        for device in devices:
            hidden = device["inputs"] <= 0 or any(word in device["name"].casefold() for word in _HIDDEN_DEVICE_WORDS)
            if include_all or not hidden:
                result.append((device["number"], device["name"]))
        return result
    except Exception as error:
        _set_error(type(error).__name__)
        return []


def device_for_number(number: int) -> tuple[int, str, int] | None:
    """Resolve one stable user number to a raw device index and input count."""
    try:
        for device in _all_devices():
            if device["number"] == number:
                return device["raw_index"], device["name"], device["inputs"]
    except Exception as error:
        _set_error(type(error).__name__)
    return None


def selected_device() -> tuple[int | None, int | None, str]:
    """Return the selected stable number, raw index, and name."""
    try:
        raw = _device()
        if raw is None and sd is not None:
            default = sd.default.device
            raw = default[0] if isinstance(default, (tuple, list)) else default
        for device in _all_devices():
            if device["raw_index"] == raw:
                return device["number"], raw, device["name"]
    except Exception as error:
        _set_error(type(error).__name__)
    return None, raw if isinstance(raw, int) else None, "system default"


def best_microphone() -> tuple[int, int, str] | None:
    """Choose the default usable input, or the first usable input."""
    try:
        devices = [device for device in _all_devices() if device["inputs"] > 0 and not any(word in device["name"].casefold() for word in _HIDDEN_DEVICE_WORDS)]
        if not devices:
            return None
        default_number, default_raw, _ = selected_device()
        for device in devices:
            if device["raw_index"] == default_raw:
                return device["number"], device["raw_index"], device["name"]
        device = max(devices, key=lambda item: (item["rate"], item["inputs"]))
        return device["number"], device["raw_index"], device["name"]
    except Exception as error:
        _set_error(type(error).__name__)
        return None


def _device() -> int | None:
    """Convert the configured device setting to a sounddevice value."""
    if str(config.STT_DEVICE_INDEX).strip() == "":
        return None
    try:
        return int(config.STT_DEVICE_INDEX)
    except (TypeError, ValueError):
        return None


def _device_info(device_index: int | None = None) -> tuple[int, int, str]:
    """Read the selected input device's native rate, channels, and name."""
    if sd is None:
        raise OSError("sounddevice_unavailable")
    selected = _device() if device_index is None else device_index
    info = sd.query_devices(selected, "input")
    rate = int(float(info.get("default_samplerate") or 48000))
    channels = max(1, int(info.get("max_input_channels") or 1))
    return rate, channels, str(info.get("name", "system default"))


def last_settings() -> dict[str, Any]:
    """Return the settings used by the most recent recording."""
    return dict(_LAST_SETTINGS)


def device_settings(device_index: int | None = None) -> dict[str, Any]:
    """Return the selected device's default settings without opening it."""
    rate, channels, name = _device_info(device_index)
    return {"sample_rate": rate, "channels": channels, "device_index": _device() if device_index is None else device_index, "device_name": name}


def _channel_matrix(samples: Any) -> Any:
    """Return samples as rows with one column per channel."""
    values = np.asarray(samples, dtype="float32")
    if values.size == 0:
        return np.empty((0, 1), dtype="float32")
    if values.ndim == 0:
        return values.reshape(1, 1)
    if values.ndim == 1:
        return values.reshape(-1, 1)
    return values.reshape(values.shape[0], -1)


def analyze_channels(samples: Any) -> list[dict[str, float | int | bool]]:
    """Return RMS, peak, and clipping metadata for every channel."""
    channels = _channel_matrix(samples)
    if channels.size == 0:
        return []
    try:
        threshold = float(config.STT_CLIP_THRESHOLD)
        if not np.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        threshold = 0.99
    return [
        {
            "channel": index,
            "rms": float(np.sqrt(np.mean(np.square(channel)))),
            "peak": float(np.max(np.abs(channel))),
            "clipped": bool(np.any(np.abs(channel) >= threshold)),
        }
        for index, channel in enumerate(channels.T)
    ]


def select_mono(samples: Any, strategy: str | None = None) -> Any:
    """Select or average channels using the configured safe strategy."""
    channels = _channel_matrix(samples)
    if channels.size == 0:
        return np.array([], dtype="float32")
    selected = str(strategy if strategy is not None else config.STT_CHANNEL_STRATEGY).casefold()
    if selected == "average":
        return np.mean(channels, axis=1).astype("float32")
    if selected == "loudest":
        rms = np.sqrt(np.mean(np.square(channels), axis=0))
        active_channels = np.flatnonzero(rms >= MIN_ACTIVE_CHANNEL_RMS)
        if active_channels.size == 0:
            return np.zeros(channels.shape[0], dtype="float32")
        loudest = active_channels[int(np.argmax(rms[active_channels]))]
        return channels[:, int(loudest)].astype("float32")
    raise ValueError("Invalid channel strategy")


def _mono_resample(samples: Any, source_rate: int) -> Any:
    """Select channels and resample audio to Whisper's 16 kHz input."""
    mono = select_mono(samples)
    if source_rate == SAMPLE_RATE or mono.size == 0:
        return mono.astype("float32")
    target_length = max(1, int(round(len(mono) * SAMPLE_RATE / source_rate)))
    old_positions = np.linspace(0, len(mono) - 1, len(mono))
    new_positions = np.linspace(0, len(mono) - 1, target_length)
    return np.interp(new_positions, old_positions, mono).astype("float32")


def _finite_positive(value: Any, fallback: float) -> float:
    """Return a finite positive setting or its safe fallback."""
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return value if np.isfinite(value) and value > 0 else fallback


def _noise_gate_thresholds(
    block_levels: list[float],
    fixed_threshold: float,
    start_multiplier: float,
    stop_multiplier: float,
) -> tuple[float | None, float, float, bool]:
    """Derive adaptive thresholds, falling back when calibration contains a loud start."""
    if not block_levels:
        return None, fixed_threshold, fixed_threshold, False
    noise_floor = float(np.median(block_levels))
    loud_start_limit = fixed_threshold * start_multiplier
    loud_start = (
        noise_floor >= loud_start_limit
        or max(block_levels) >= max(loud_start_limit, noise_floor * start_multiplier)
    )
    if loud_start:
        return None, fixed_threshold, fixed_threshold, False
    return (
        noise_floor,
        max(fixed_threshold, noise_floor * start_multiplier),
        max(fixed_threshold, noise_floor * stop_multiplier),
        True,
    )


def _finite_peak_ceiling(value: Any, fallback: float) -> float:
    """Return a finite peak ceiling in (0, 1] or its safe fallback."""
    value = _finite_positive(value, fallback)
    return value if value <= 1 else fallback


def normalize_audio(samples: Any) -> Any:
    """Apply conservative bounded RMS gain to mono audio without mutating it."""
    audio = np.asarray(samples, dtype="float32").reshape(-1).copy()
    if audio.size == 0:
        return audio

    target_rms = _finite_positive(config.STT_NORMALIZE_TARGET_RMS, 0.05)
    max_gain = _finite_positive(config.STT_NORMALIZE_MAX_GAIN, 4.0)
    peak_ceiling = _finite_peak_ceiling(config.STT_NORMALIZE_PEAK_CEILING, 0.95)
    min_rms = _finite_positive(config.STT_NORMALIZE_MIN_RMS, 0.01)
    audio = np.nan_to_num(audio, nan=0.0, posinf=peak_ceiling, neginf=-peak_ceiling)
    rms = float(np.sqrt(np.mean(np.square(audio))))
    if not np.isfinite(rms) or rms == 0.0:
        return audio.astype("float32")

    gain = 1.0
    if min_rms < rms < target_rms:
        gain = min(max_gain, target_rms / rms)
    output = audio * gain
    output_peak = float(np.max(np.abs(output)))
    if np.isfinite(output_peak) and output_peak > peak_ceiling:
        output *= peak_ceiling / output_peak
    return np.nan_to_num(output, nan=0.0, posinf=peak_ceiling, neginf=-peak_ceiling).astype("float32")


def save_audio(samples: Any, path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    """Write a mono WAV file to an explicitly approved workspace path."""
    if np is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes((np.asarray(samples).reshape(-1) * 32767).astype(np.int16).tobytes())


def _save_audio(samples: Any, sample_rate: int = SAMPLE_RATE) -> None:
    """Save audio only when the user explicitly enabled it."""
    if not config.STT_SAVE_AUDIO or np is None:
        return
    folder = config.ROOT / "workspace" / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"recording_{time.strftime('%Y%m%d_%H%M%S')}.wav"
    save_audio(samples, path, sample_rate)


def record_audio(max_seconds: float | None = None, device_index: int | None = None, save_path: Path | None = None) -> Any:
    """Record one utterance and stop on silence or the time limit."""
    if not config.STT_ENABLED or sd is None or np is None:
        _set_error("microphone_unavailable")
        return None
    if tts.is_speaking():
        _set_error("speech_output_active")
        return None
    global _LAST_SETTINGS
    chunks: list[Any] = []
    started = False
    silent_for = 0.0
    limit = float(max_seconds if max_seconds is not None else config.STT_MAX_SECONDS)
    block_seconds = 0.1
    calibration_block_count = max(1, int(round(0.3 / block_seconds)))
    fixed_threshold = _finite_positive(config.STT_SILENCE_THRESHOLD, 0.01)
    start_multiplier = _finite_positive(config.STT_NOISE_START_MULTIPLIER, 3.0)
    stop_multiplier = _finite_positive(config.STT_NOISE_STOP_MULTIPLIER, 1.5)
    calibration_levels: list[float] = []
    calibration_retried = False
    calibrated = False
    noise_floor: float | None = None
    speech_start_threshold = fixed_threshold
    silence_stop_threshold = fixed_threshold
    calibration_used = False
    stop_reason = "max_time"
    stream = None
    started_at = time.monotonic()
    try:
        native_rate, native_channels, device_name = _device_info(device_index)
        rates = [native_rate, 48000, 44100]
        for rate in rates:
            try:
                stream = sd.InputStream(samplerate=rate, channels=native_channels, dtype="float32", device=_device() if device_index is None else device_index, blocksize=int(rate * block_seconds))
                stream.start()
                native_rate = rate
                break
            except Exception:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                stream = None
        if stream is None:
            raise OSError("no_supported_sample_rate")
        _LAST_SETTINGS = {
            "sample_rate": native_rate,
            "channels": native_channels,
            "device_index": _device() if device_index is None else device_index,
            "device_name": device_name,
            "channel_analysis": [],
            "noise_floor": None,
            "speech_start_threshold": fixed_threshold,
            "silence_stop_threshold": fixed_threshold,
            "calibration_used": False,
            "stop_reason": stop_reason,
        }

        def process_level(level: float) -> bool:
            nonlocal started, silent_for, stop_reason
            if not started and level >= speech_start_threshold:
                started = True
                silent_for = 0.0
            elif started and level >= silence_stop_threshold:
                silent_for = 0.0
            elif started:
                silent_for += block_seconds
                if silent_for >= float(config.STT_SILENCE_SECONDS):
                    stop_reason = "silence"
                    return True
            return False

        def finish_calibration() -> bool:
            nonlocal calibrated, noise_floor, speech_start_threshold, silence_stop_threshold, calibration_used
            noise_floor, speech_start_threshold, silence_stop_threshold, calibration_used = _noise_gate_thresholds(
                calibration_levels,
                fixed_threshold,
                start_multiplier,
                stop_multiplier,
            )
            calibrated = True
            _LAST_SETTINGS.update(
                {
                    "noise_floor": noise_floor,
                    "speech_start_threshold": speech_start_threshold,
                    "silence_stop_threshold": silence_stop_threshold,
                    "calibration_used": calibration_used,
                }
            )
            for calibration_level in calibration_levels:
                if process_level(calibration_level):
                    return True
            return False

        while time.monotonic() - started_at < limit:
            data, _ = stream.read(int(native_rate * block_seconds))
            chunk = np.asarray(data)
            mono = select_mono(chunk)
            chunks.append(chunk)
            level = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
            if not calibrated:
                calibration_levels.append(level)
                if len(calibration_levels) >= calibration_block_count:
                    if (
                        not calibration_retried
                        and float(np.median(calibration_levels)) < MIN_ACTIVE_CHANNEL_RMS
                        and max(calibration_levels) < fixed_threshold
                    ):
                        calibration_levels.clear()
                        calibration_retried = True
                    elif finish_calibration():
                        break
                continue
            if process_level(level):
                break
        if not calibrated:
            finish_calibration()
        _LAST_SETTINGS.update(
            {
                "noise_floor": noise_floor,
                "speech_start_threshold": speech_start_threshold,
                "silence_stop_threshold": silence_stop_threshold,
                "calibration_used": calibration_used,
                "stop_reason": stop_reason,
            }
        )
        samples = np.concatenate(chunks, axis=0) if chunks else np.array([], dtype="float32")
        _LAST_SETTINGS["channel_analysis"] = analyze_channels(samples)
        samples = _mono_resample(samples, native_rate)
        if config.STT_NORMALIZE_ENABLED is True:
            samples = normalize_audio(samples)
        if save_path is not None:
            save_audio(samples, save_path)
        else:
            _save_audio(samples)
        LOGGER.info("recording success=true duration=%.2f model=%s", time.monotonic() - started_at, config.STT_MODEL_SIZE)
        return samples
    except KeyboardInterrupt:
        _set_error("cancelled")
        return None
    except Exception as error:
        _set_error(type(error).__name__)
        return None
    finally:
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
