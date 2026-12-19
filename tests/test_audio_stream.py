"""Tests for the isolated microphone streaming abstraction."""
import pytest

from jarvis.voice import audio
from jarvis.voice.audio_stream import AudioStreamError, MicrophoneStream


class FakeInputStream:
    """A sounddevice InputStream double that exposes its callback."""

    instances = []
    fail_on_start = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.stop_calls = 0
        self.close_calls = 0
        self.__class__.instances.append(self)

    def start(self):
        """Start the fake stream."""
        if self.fail_on_start:
            raise OSError("device unavailable")
        self.started = True

    def stop(self):
        """Stop the fake stream."""
        self.stop_calls += 1
        self.started = False

    def close(self):
        """Close the fake stream."""
        self.close_calls += 1


class CallbackStatus:
    """Small sounddevice callback-status double."""

    def __init__(self, *, input_overflow: bool = False) -> None:
        self.input_overflow = input_overflow


@pytest.fixture
def fake_stream(monkeypatch):
    """Install and reset the fake sounddevice stream."""
    FakeInputStream.instances = []
    FakeInputStream.fail_on_start = False
    monkeypatch.setattr(audio.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(audio, "_device", lambda: None)
    yield FakeInputStream
    for stream in FakeInputStream.instances:
        assert stream.close_calls <= 1


def test_stream_initialization_requests_16khz_mono_int16(fake_stream):
    """The stream is configured for openWakeWord-compatible PCM."""
    stream = MicrophoneStream(frame_samples=1280, device_index=4)
    stream.start()
    created = fake_stream.instances[0]
    assert created.kwargs["samplerate"] == 16000
    assert created.kwargs["channels"] == 1
    assert created.kwargs["dtype"] == "int16"
    assert created.kwargs["blocksize"] == 1280
    assert created.kwargs["device"] == 4
    stream.close()


def test_read_frame_returns_16khz_mono_int16_output(fake_stream):
    """Callback audio is copied as a one-dimensional int16 frame."""
    stream = MicrophoneStream(frame_samples=4)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1, -2, 3, -4], 4, None, None)
    frame = stream.read_frame(timeout=0)
    assert frame.dtype == audio.np.int16
    assert frame.shape == (4,)
    assert frame.tolist() == [1, -2, 3, -4]
    stream.close()


def test_buffer_is_bounded_to_configured_frame_count(fake_stream):
    """Old frames are discarded when the bounded buffer fills."""
    stream = MicrophoneStream(frame_samples=2, max_buffer_frames=2)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1, 1], 2, None, None)
    callback([2, 2], 2, None, None)
    callback([3, 3], 2, None, None)
    assert stream.read_frame(timeout=0).tolist() == [2, 2]
    assert stream.read_frame(timeout=0).tolist() == [3, 3]
    assert stream.dropped_frames == 1
    stream.close()


def test_default_buffer_is_larger_than_original_eight_frame_capacity():
    """The default remains bounded while allowing more inference headroom."""
    assert MicrophoneStream().max_buffer_frames > 8


def test_input_overflow_is_recoverable_and_counted(fake_stream):
    """PortAudio input overflow does not terminate a usable stream."""
    stream = MicrophoneStream(frame_samples=2)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1, 2], 2, None, CallbackStatus(input_overflow=True))
    assert stream.overflow_events == 1
    assert stream.read_frame(timeout=0).tolist() == [1, 2]
    stream.close()


def test_non_overflow_callback_status_is_fatal(fake_stream):
    """Unknown or fatal callback statuses still require safe shutdown."""
    stream = MicrophoneStream(frame_samples=2)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1, 2], 2, None, object())
    with pytest.raises(AudioStreamError) as error:
        stream.read_frame(timeout=0)
    assert error.value.recoverable is False
    stream.close()


def test_stop_and_close_are_safe(fake_stream):
    """Stop and repeated close clean up one stream."""
    stream = MicrophoneStream(frame_samples=2)
    stream.start()
    created = fake_stream.instances[0]
    stream.stop()
    stream.close()
    stream.close()
    assert created.stop_calls == 1
    assert created.close_calls == 1


def test_repeated_start_stop_reuses_one_stream_without_leak(fake_stream):
    """Repeated lifecycle cycles do not create simultaneous streams."""
    stream = MicrophoneStream(frame_samples=2)
    stream.start()
    stream.stop()
    stream.start()
    stream.stop()
    assert len(fake_stream.instances) == 1
    stream.close()


def test_second_active_stream_is_rejected(fake_stream):
    """The process-local guard prevents simultaneous microphone streams."""
    first = MicrophoneStream(frame_samples=2)
    second = MicrophoneStream(frame_samples=2)
    first.start()
    with pytest.raises(AudioStreamError, match="already active"):
        second.start()
    first.close()
    second.close()


def test_initialization_error_cleans_up_and_allows_retry(fake_stream):
    """A failed start closes its partial stream and releases the guard."""
    fake_stream.fail_on_start = True
    stream = MicrophoneStream(frame_samples=2)
    with pytest.raises(AudioStreamError, match="initialization failed"):
        stream.start()
    assert fake_stream.instances[0].close_calls == 1
    stream.close()

    fake_stream.fail_on_start = False
    retry = MicrophoneStream(frame_samples=2)
    retry.start()
    retry.close()


def test_callback_error_is_reported_without_raw_audio_logging(fake_stream, caplog):
    """Invalid callback frames become safe errors and do not expose samples."""
    stream = MicrophoneStream(frame_samples=4)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1, 2], 2, None, None)
    with pytest.raises(AudioStreamError, match="callback failed"):
        stream.read_frame(timeout=0)
    assert "1, 2" not in caplog.text
    stream.close()


def test_read_error_and_close_after_error_are_safe(fake_stream):
    """Read and cleanup failures do not leave the stream active."""
    stream = MicrophoneStream(frame_samples=2)
    stream.start()
    callback = fake_stream.instances[0].kwargs["callback"]
    callback([1], 1, None, None)
    with pytest.raises(AudioStreamError):
        stream.read_frame(timeout=0)
    stream.close()
    stream.close()
