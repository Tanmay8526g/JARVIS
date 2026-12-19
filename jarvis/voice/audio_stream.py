"""Bounded 16 kHz microphone streaming for wake-word consumers."""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any

from . import audio

LOGGER = logging.getLogger("jarvis")
DEFAULT_FRAME_SAMPLES = 1280
DEFAULT_MAX_BUFFER_FRAMES = 24


class AudioStreamError(RuntimeError):
    """Report a microphone stream lifecycle or callback failure."""

    def __init__(self, message: str, *, recoverable: bool = False) -> None:
        """Create an error and identify transient callback conditions."""
        super().__init__(message)
        self.recoverable = recoverable


class MicrophoneStream:
    """Capture bounded 16 kHz mono int16 frames from one input stream."""

    _stream_lock = threading.Lock()

    def __init__(
        self,
        frame_samples: int = DEFAULT_FRAME_SAMPLES,
        max_buffer_frames: int = DEFAULT_MAX_BUFFER_FRAMES,
        device_index: int | None = None,
    ) -> None:
        """Configure a stream without opening the microphone."""
        if frame_samples <= 0:
            raise ValueError("frame_samples must be positive")
        if max_buffer_frames <= 0:
            raise ValueError("max_buffer_frames must be positive")
        self.frame_samples = int(frame_samples)
        self.max_buffer_frames = int(max_buffer_frames)
        self.device_index = device_index
        self._buffer: deque[Any] = deque(maxlen=self.max_buffer_frames)
        self._condition = threading.Condition()
        self._stream: Any = None
        self._started = False
        self._lock_held = False
        self._callback_error: str | None = None
        self._callback_error_recoverable = False
        self._dropped_frames = 0
        self._overflow_events = 0
        self._closed = False

    @property
    def dropped_frames(self) -> int:
        """Return the number of frames discarded because the buffer was full."""
        with self._condition:
            return self._dropped_frames

    @property
    def overflow_events(self) -> int:
        """Return the number of recoverable input-overflow callback events."""
        with self._condition:
            return self._overflow_events

    def start(self) -> None:
        """Open and start the configured microphone stream."""
        if self._closed:
            raise AudioStreamError("microphone stream is closed")
        if self._started:
            return
        if audio.sd is None or audio.np is None:
            raise AudioStreamError("sounddevice or NumPy is unavailable")
        if not self._stream_lock.acquire(blocking=False):
            raise AudioStreamError("another microphone stream is already active")
        self._lock_held = True
        try:
            if self._stream is None:
                selected_device = self.device_index if self.device_index is not None else audio._device()
                self._stream = audio.sd.InputStream(
                    samplerate=audio.SAMPLE_RATE,
                    channels=audio.CHANNELS,
                    dtype="int16",
                    device=selected_device,
                    blocksize=self.frame_samples,
                    callback=self._callback,
                )
            self._stream.start()
            self._started = True
        except Exception as error:
            self._cleanup_failed_start()
            raise AudioStreamError(f"microphone stream initialization failed: {type(error).__name__}") from error

    def read_frame(self, timeout: float | None = None) -> Any:
        """Return the next complete frame or raise a clear stream error."""
        if not self._started:
            raise AudioStreamError("microphone stream is not started")
        with self._condition:
            ready = self._condition.wait_for(lambda: bool(self._buffer) or self._callback_error is not None, timeout)
            if not ready:
                raise TimeoutError("timed out waiting for microphone audio")
            if self._callback_error is not None:
                error_type = self._callback_error
                recoverable = self._callback_error_recoverable
                self._callback_error = None
                self._callback_error_recoverable = False
                raise AudioStreamError(f"microphone callback failed: {error_type}", recoverable=recoverable)
            return self._buffer.popleft()

    def stop(self) -> None:
        """Stop capture while retaining the stream for a later restart."""
        stream = self._stream
        self._started = False
        stop_error: AudioStreamError | None = None
        if stream is not None:
            try:
                stream.stop()
            except Exception as error:
                stop_error = AudioStreamError(f"microphone stream stop failed: {type(error).__name__}")
        self._release_stream_lock()
        with self._condition:
            self._condition.notify_all()
        if stop_error is not None:
            raise stop_error

    def close(self) -> None:
        """Stop and close the stream; repeated cleanup is safe."""
        if self._closed:
            return
        stop_error: AudioStreamError | None = None
        if self._started:
            try:
                self.stop()
            except AudioStreamError as error:
                stop_error = error
        stream = self._stream
        self._stream = None
        self._closed = True
        if stream is not None:
            try:
                stream.close()
            except Exception as error:
                if stop_error is None:
                    stop_error = AudioStreamError(f"microphone stream close failed: {type(error).__name__}")
        self._release_stream_lock()
        with self._condition:
            self._buffer.clear()
            self._condition.notify_all()
        if stop_error is not None:
            raise stop_error

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """Copy one callback frame into the bounded buffer."""
        del time_info
        if status:
            input_overflow = bool(getattr(status, "input_overflow", False))
            other_status = any(
                bool(getattr(status, name, False))
                for name in ("input_underflow", "output_underflow", "output_overflow", "priming_output")
            )
            if input_overflow and not other_status:
                LOGGER.warning("microphone callback status=input_overflow")
                with self._condition:
                    self._overflow_events += 1
            else:
                LOGGER.warning("microphone callback status=%s", type(status).__name__)
                with self._condition:
                    self._callback_error = type(status).__name__
                    self._callback_error_recoverable = False
                    self._condition.notify_all()
                return
        try:
            if audio.np is None:
                raise AudioStreamError("NumPy is unavailable")
            frame = audio.np.array(indata, dtype=audio.np.int16, copy=True)
            if frame.ndim != 1:
                frame = frame.reshape(-1)
            if frames != self.frame_samples or frame.size != self.frame_samples:
                raise ValueError("unexpected_frame_length")
            with self._condition:
                if len(self._buffer) >= self.max_buffer_frames:
                    self._dropped_frames += 1
                self._buffer.append(frame)
                self._condition.notify()
        except Exception as error:
            with self._condition:
                self._callback_error = type(error).__name__
                self._callback_error_recoverable = False
                self._condition.notify_all()

    def _cleanup_failed_start(self) -> None:
        """Close a partially initialized stream and release its lock."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        self._release_stream_lock()

    def _release_stream_lock(self) -> None:
        """Release the process-local active stream lock once."""
        if self._lock_held:
            self._lock_held = False
            self._stream_lock.release()
