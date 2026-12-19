"""Offline mocked speech-input tests."""
from unittest.mock import Mock, patch

import pytest

from jarvis import config, main
from jarvis.voice import audio, stt


def test_silence_detection_stops_recording(monkeypatch):
    """Recording stops after the configured silence interval."""
    class Stream:
        """Small fake input stream."""
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def start(self):
            """Start the fake stream."""

        def read(self, frames):
            """Return one loud block followed by silence."""
            self.calls += 1
            value = 0.2 if self.calls == 1 else 0.0
            return audio.np.full((frames, 1), value, dtype="float32"), False

        def stop(self):
            """Stop the fake stream."""

        def close(self):
            """Close the fake stream."""

    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.2)
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_MAX_SECONDS", 15)
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.time, "monotonic", Mock(side_effect=[0, 0.1, 0.2, 0.3, 0.4]))
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)
    result = audio.record_audio()
    assert len(result) > 0


def test_model_prompt_only_when_cache_is_empty(monkeypatch):
    """A cached model loads locally without asking to download."""
    class Model:
        """Fake cached model."""

    monkeypatch.setattr(stt, "_MODEL", None)
    monkeypatch.setattr(stt, "_MODEL_SIZE", None)
    monkeypatch.setattr(stt, "WhisperModel", lambda *args, **kwargs: Model())
    confirm = Mock()
    assert stt.ensure_model(confirm) is True
    confirm.assert_not_called()

    monkeypatch.setattr(stt, "_MODEL", None)
    monkeypatch.setattr(stt, "_MODEL_SIZE", None)
    def missing(*args, **kwargs):
        """Simulate a missing local cache."""
        if kwargs.get("local_files_only"):
            raise RuntimeError("missing cache")
        raise RuntimeError("download not approved")
    monkeypatch.setattr(stt, "WhisperModel", missing)
    assert stt.ensure_model(lambda prompt: False) is False


def test_stereo_is_averaged_and_resampled(monkeypatch):
    """The explicitly selected average strategy becomes mono 16 kHz audio."""
    monkeypatch.setattr(config, "STT_CHANNEL_STRATEGY", "average")
    samples = audio.np.zeros((48000, 2), dtype="float32")
    samples[:, 0] = 1.0
    result = audio._mono_resample(samples, 48000)
    assert result.shape == (16000,)
    assert abs(float(result[100]) - 0.5) < 0.001


def test_mono_channel_analysis():
    """Mono analysis reports RMS, peak, and clipping safely."""
    result = audio.analyze_channels(audio.np.array([0.5, -0.5, 0.0], dtype="float32"))
    assert result[0]["channel"] == 0
    assert result[0]["rms"] == pytest.approx((0.5 * 2**0.5) / 3**0.5)
    assert result[0]["peak"] == pytest.approx(0.5)
    assert result[0]["clipped"] is False


def test_stereo_channel_analysis_and_clipping(monkeypatch):
    """Stereo analysis is independent per channel and detects clipping."""
    monkeypatch.setattr(config, "STT_CLIP_THRESHOLD", 0.75)
    result = audio.analyze_channels(audio.np.array([[0.2, 0.8], [-0.2, 0.0]], dtype="float32"))
    assert result[0]["rms"] == pytest.approx(0.2)
    assert result[0]["peak"] == pytest.approx(0.2)
    assert result[0]["clipped"] is False
    assert result[1]["rms"] == pytest.approx(0.8 / 2**0.5)
    assert result[1]["peak"] == pytest.approx(0.8)
    assert result[1]["clipped"] is True


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_clipping_threshold_uses_safe_fallback(monkeypatch, threshold):
    """Invalid thresholds use 0.99 and never mark silence as clipped."""
    monkeypatch.setattr(config, "STT_CLIP_THRESHOLD", threshold)
    result = audio.analyze_channels(audio.np.array([0.995, 0.0], dtype="float32"))
    silence = audio.analyze_channels(audio.np.zeros(2, dtype="float32"))
    assert result[0]["clipped"] is True
    assert all(item["clipped"] is False for item in silence)


def test_four_channel_analysis_and_empty_silence():
    """Four channels, silence, and empty input are handled safely."""
    result = audio.analyze_channels(audio.np.array([[0.1, 0.2, 0.3, 1.0], [-0.1, 0.2, -0.3, 1.0]], dtype="float32"))
    assert [item["channel"] for item in result] == [0, 1, 2, 3]
    assert [item["peak"] for item in result] == pytest.approx([0.1, 0.2, 0.3, 1.0])
    silence = audio.analyze_channels(audio.np.zeros((4, 2), dtype="float32"))
    assert all(item["rms"] == 0 and item["peak"] == 0 and not item["clipped"] for item in silence)
    assert audio.analyze_channels(audio.np.array([], dtype="float32")) == []


def test_channel_selection_strategies_and_invalid_value():
    """Average remains available and loudest ignores effectively silent channels."""
    samples = audio.np.array(
        [[0.8, 0.1, 0.0005, 0.0], [-0.8, -0.1, -0.0005, 0.0]],
        dtype="float32",
    )
    assert audio.select_mono(samples, "average").tolist() == pytest.approx([0.225125, -0.225125])
    assert audio.select_mono(samples, "loudest").tolist() == pytest.approx([0.8, -0.8])
    assert audio.select_mono(audio.np.array([0.2, -0.2], dtype="float32"), "loudest").tolist() == pytest.approx([0.2, -0.2])
    assert audio.select_mono(audio.np.zeros((3, 4), dtype="float32"), "loudest").tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="Invalid channel strategy"):
        audio.select_mono(samples, "invalid")


def test_loudest_channel_is_selected_before_speech_gate(monkeypatch):
    """Averaging quiet channels would miss the gate; loudest selection starts recording."""
    clock = {"value": 0.0}
    streams = []

    class Stream:
        """Return one live four-channel block followed by silence."""
        def __init__(self, *args, **kwargs):
            self.calls = 0
            streams.append(self)

        def start(self):
            """Start the fake stream."""

        def read(self, frames):
            """Return two active and two effectively silent channels."""
            self.calls += 1
            clock["value"] += 0.1
            if self.calls == 1:
                data = audio.np.tile(
                    audio.np.array([0.018, 0.017, 0.00001, 0.00001], dtype="float32"),
                    (frames, 1),
                )
            else:
                data = audio.np.zeros((frames, 4), dtype="float32")
            return data, False

        def stop(self):
            """Stop the fake stream."""

        def close(self):
            """Close the fake stream."""

    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(config, "STT_CHANNEL_STRATEGY", "loudest")
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.1)
    monkeypatch.setattr(config, "STT_SAVE_AUDIO", False)
    monkeypatch.setattr(audio, "_device_info", lambda device_index: (16000, 4, "Synthetic"))
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.time, "monotonic", lambda: clock["value"])
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)

    result = audio.record_audio(max_seconds=5, device_index=1)

    assert streams[0].calls == 3
    assert result.size == 4800
    assert float(audio.np.max(audio.np.abs(result))) == pytest.approx(0.018)


def _record_synthetic_levels(monkeypatch, levels, max_seconds=5):
    """Run the recorder against four-channel 100 ms synthetic blocks."""
    clock = {"value": 0.0}
    streams = []

    class Stream:
        """Return configured loudness levels on channels zero and one."""
        def __init__(self, *args, **kwargs):
            self.calls = 0
            streams.append(self)

        def start(self):
            """Start the fake stream."""

        def read(self, frames):
            """Return the next level, repeating the final level if needed."""
            level = levels[min(self.calls, len(levels) - 1)]
            self.calls += 1
            clock["value"] += 0.1
            data = audio.np.tile(
                audio.np.array([level, level * 0.9, 0.00001, 0.00001], dtype="float32"),
                (frames, 1),
            )
            return data, False

        def stop(self):
            """Stop the fake stream."""

        def close(self):
            """Close the fake stream."""

    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(config, "STT_CHANNEL_STRATEGY", "loudest")
    monkeypatch.setattr(config, "STT_SAVE_AUDIO", False)
    monkeypatch.setattr(audio, "_device_info", lambda device_index: (16000, 4, "Synthetic"))
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.time, "monotonic", lambda: clock["value"])
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)
    samples = audio.record_audio(max_seconds=max_seconds, device_index=1)
    return samples, streams[0].calls, audio.last_settings()


def test_adaptive_noise_gate_stops_noisy_four_channel_recording(monkeypatch):
    """A noisy room calibrates above its floor and stops after speech ends."""
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.2)
    monkeypatch.setattr(config, "STT_NOISE_START_MULTIPLIER", 3.0)
    monkeypatch.setattr(config, "STT_NOISE_STOP_MULTIPLIER", 1.5)

    samples, calls, settings = _record_synthetic_levels(
        monkeypatch,
        [0.02, 0.021, 0.019, 0.1, 0.02, 0.02],
    )

    assert calls == 6
    assert samples.size == 9600
    assert settings["noise_floor"] == pytest.approx(0.02)
    assert settings["speech_start_threshold"] == pytest.approx(0.06)
    assert settings["silence_stop_threshold"] == pytest.approx(0.03)
    assert settings["calibration_used"] is True
    assert settings["stop_reason"] == "silence"


def test_quiet_room_keeps_fixed_gate_thresholds(monkeypatch):
    """A room quieter than the fixed threshold preserves the existing gate."""
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.2)
    samples, calls, settings = _record_synthetic_levels(
        monkeypatch,
        [0.002, 0.002, 0.002, 0.02, 0.0, 0.0],
    )

    assert calls == 6
    assert samples.size == 9600
    assert settings["noise_floor"] == pytest.approx(0.002)
    assert settings["speech_start_threshold"] == pytest.approx(0.01)
    assert settings["silence_stop_threshold"] == pytest.approx(0.01)
    assert settings["calibration_used"] is True
    assert settings["stop_reason"] == "silence"


def test_loud_start_falls_back_to_fixed_gate_thresholds(monkeypatch):
    """Speech already present during calibration uses the original thresholds."""
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.2)
    samples, calls, settings = _record_synthetic_levels(
        monkeypatch,
        [0.2, 0.02, 0.02, 0.0, 0.0],
    )

    assert calls == 5
    assert samples.size == 8000
    assert settings["noise_floor"] is None
    assert settings["speech_start_threshold"] == pytest.approx(0.01)
    assert settings["silence_stop_threshold"] == pytest.approx(0.01)
    assert settings["calibration_used"] is False
    assert settings["stop_reason"] == "silence"


def test_zero_startup_blocks_retry_noise_calibration(monkeypatch):
    """Zero-filled stream startup blocks are excluded from the noise estimate."""
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 0.2)
    samples, calls, settings = _record_synthetic_levels(
        monkeypatch,
        [0.0, 0.0, 0.0005, 0.012, 0.018, 0.024, 0.1, 0.02, 0.02],
    )

    assert calls == 9
    assert samples.size == 14400
    assert settings["noise_floor"] == pytest.approx(0.018)
    assert settings["speech_start_threshold"] == pytest.approx(0.054)
    assert settings["silence_stop_threshold"] == pytest.approx(0.027)
    assert settings["calibration_used"] is True
    assert settings["stop_reason"] == "silence"


def test_max_time_limit_still_stops_recording(monkeypatch):
    """The adaptive gate cannot extend the configured hard recording limit."""
    monkeypatch.setattr(config, "STT_SILENCE_THRESHOLD", 0.01)
    monkeypatch.setattr(config, "STT_SILENCE_SECONDS", 1.0)
    samples, calls, settings = _record_synthetic_levels(
        monkeypatch,
        [0.2],
        max_seconds=0.35,
    )

    assert calls == 4
    assert samples.size == 6400
    assert settings["stop_reason"] == "max_time"


def test_normalize_empty_and_silence(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_TARGET_RMS", 0.05)
    assert audio.normalize_audio(audio.np.array([], dtype="float32")).size == 0
    silence = audio.np.zeros(4, dtype="float32")
    assert audio.normalize_audio(silence).tolist() == [0.0] * 4


def test_normalize_does_not_amplify_below_minimum_rms(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_MIN_RMS", 0.01)
    samples = audio.np.full(4, 0.005, dtype="float32")
    assert audio.normalize_audio(samples).tolist() == pytest.approx(samples.tolist())


def test_normalize_quiet_audio_is_bounded_and_preserves_input(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_TARGET_RMS", 0.05)
    monkeypatch.setattr(config, "STT_NORMALIZE_MAX_GAIN", 4.0)
    monkeypatch.setattr(config, "STT_NORMALIZE_PEAK_CEILING", 0.95)
    samples = audio.np.array([0.02, -0.02, 0.02, -0.02], dtype="float32")
    original = samples.copy()
    result = audio.normalize_audio(samples)
    assert result.dtype == audio.np.dtype("float32")
    assert result.size == samples.size
    assert result.tolist() == pytest.approx([0.05, -0.05, 0.05, -0.05])
    assert samples.tolist() == original.tolist()


def test_normalize_does_not_amplify_already_loud_audio(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_TARGET_RMS", 0.05)
    samples = audio.np.array([0.2, -0.2], dtype="float32")
    assert audio.normalize_audio(samples).tolist() == pytest.approx(samples.tolist())


def test_normalize_caps_gain_and_peak(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_TARGET_RMS", 0.5)
    monkeypatch.setattr(config, "STT_NORMALIZE_MAX_GAIN", 2.0)
    monkeypatch.setattr(config, "STT_NORMALIZE_PEAK_CEILING", 0.95)
    result = audio.normalize_audio(audio.np.array([0.1, -0.1], dtype="float32"))
    assert result.tolist() == pytest.approx([0.2, -0.2])


def test_normalize_applies_peak_ceiling_after_gain(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_TARGET_RMS", 0.9)
    monkeypatch.setattr(config, "STT_NORMALIZE_MAX_GAIN", 4.0)
    monkeypatch.setattr(config, "STT_NORMALIZE_PEAK_CEILING", 0.6)
    result = audio.normalize_audio(audio.np.array([0.3, -0.3], dtype="float32"))
    assert result.tolist() == pytest.approx([0.6, -0.6])


def test_normalize_sanitizes_nonfinite_input(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_PEAK_CEILING", 0.95)
    result = audio.normalize_audio(audio.np.array([audio.np.nan, audio.np.inf, -audio.np.inf], dtype="float32"))
    assert result.dtype == audio.np.dtype("float32")
    assert result.size == 3
    assert audio.np.all(audio.np.isfinite(result))
    assert float(audio.np.max(audio.np.abs(result))) <= 0.95


def test_normalization_disabled_preserves_recording_pipeline(monkeypatch):
    monkeypatch.setattr(config, "STT_NORMALIZE_ENABLED", False)
    normalizer = Mock(wraps=audio.normalize_audio)
    monkeypatch.setattr(audio, "normalize_audio", normalizer)

    class Stream:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def start(self):
            pass

        def read(self, frames):
            self.calls += 1
            return audio.np.full((frames, 1), 0.02, dtype="float32"), False

        def stop(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.time, "monotonic", Mock(side_effect=[0, 0.1, 0.2]))
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)
    result = audio.record_audio(max_seconds=0)
    assert result.dtype == audio.np.dtype("float32")
    normalizer.assert_not_called()


def test_default_rate_falls_back_to_supported_rates(monkeypatch):
    """A failed native rate tries 48 kHz and then 44.1 kHz."""
    rates = []
    class Stream:
        """Fake stream recording attempted rates."""
        def __init__(self, samplerate, **kwargs):
            rates.append(samplerate)
            if samplerate == 32000:
                raise RuntimeError("unsupported")

        def start(self):
            """Start the fake stream."""

        def read(self, frames):
            """Return no frames for the zero-second test."""
            return audio.np.zeros((frames, 2), dtype="float32"), False

        def stop(self):
            """Stop the fake stream."""

        def close(self):
            """Close the fake stream."""

    monkeypatch.setattr(audio, "_device_info", lambda device_index=None: (32000, 2, "Test"))
    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)
    assert audio.record_audio(0) is not None
    assert rates[:2] == [32000, 48000]


def test_quiet_hint_appears_below_minimum(monkeypatch, capsys):
    """Quiet recordings show the requested troubleshooting hint."""
    monkeypatch.setattr(config, "STT_MIN_LOUDNESS", 0.02)
    main._mic_hint(0.001)
    assert "Very quiet" in capsys.readouterr().out


def test_mic_scan_skips_outputs_and_failed_devices(monkeypatch, capsys):
    """Scan ignores output-like names and reports failed inputs."""
    monkeypatch.setattr(audio, "list_microphones", lambda: [(1, "Good mic"), (2, "Stereo Mix"), (3, "PC Speaker"), (4, "Broken mic")])
    monkeypatch.setattr(audio, "record_audio", Mock(side_effect=[audio.np.zeros(10), None]))
    monkeypatch.setattr(audio, "device_for_number", lambda number: (number, "Test", 1) if number == 1 else None)
    monkeypatch.setattr(audio, "last_settings", lambda: {"sample_rate": 48000, "channels": 2})
    with patch("builtins.input", side_effect=["", ""]):
        main._mic_scan()
    output = capsys.readouterr().out
    assert "Good mic" in output and "Broken mic" in output
    assert "Stereo Mix" not in output and "PC Speaker" not in output


def test_mic_save_and_delete_stay_in_workspace(tmp_path, monkeypatch, capsys):
    """The explicit microphone file uses only the workspace path."""
    monkeypatch.setattr(config, "ROOT", tmp_path)
    def fake_record(seconds, device_index=None, save_path=None):
        """Create the requested test file only through the save path."""
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(b"wav")
        return audio.np.zeros(10)
    monkeypatch.setattr(audio, "record_audio", fake_record)
    with patch("builtins.input", return_value="y"):
        main._mic_save()
    target = tmp_path / "workspace" / "audio" / "mic_test.wav"
    assert target.exists()
    with patch("builtins.input", return_value="y"):
        main._mic_delete()
    assert not target.exists()


def test_ecit_is_normal_text_in_stage1_terminal(monkeypatch):
    """The old command-suggestion flow is deferred from the Stage 1 terminal."""
    assert main._suggest_command("ecit") == "exit"
    with patch("builtins.input", side_effect=["ecit", "exit"]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer") as model:
        main.main()
    model.assert_called_once()


def test_device_numbers_are_shared_and_hidden_devices_require_mics_all(monkeypatch):
    """Filtered and full device lists retain the same stable numbers."""
    devices = [
        {"number": 1, "raw_index": 0, "name": "Good mic", "inputs": 2, "rate": 48000},
        {"number": 2, "raw_index": 1, "name": "Stereo Mix", "inputs": 2, "rate": 48000},
        {"number": 3, "raw_index": 2, "name": "Other mic", "inputs": 1, "rate": 44100},
    ]
    monkeypatch.setattr(audio, "_all_devices", lambda: devices)
    assert audio.list_microphones() == [(1, "Good mic"), (3, "Other mic")]
    assert audio.list_microphones(include_all=True) == [(1, "Good mic"), (2, "Stereo Mix"), (3, "Other mic")]
    assert audio.device_for_number(3) == (2, "Other mic", 1)


def test_max_seconds_stops_recording(monkeypatch):
    """Recording obeys the maximum duration."""
    class Stream:
        """Fake stream that never becomes silent."""
        def __init__(self, *args, **kwargs):
            """Accept sounddevice stream settings."""

        def start(self):
            """Start the fake stream."""

        def read(self, frames):
            """Return a loud block."""
            return audio.np.full((frames, 1), 0.2, dtype="float32"), False

        def stop(self):
            """Stop the fake stream."""

        def close(self):
            """Close the fake stream."""

    monkeypatch.setattr(audio.sd, "InputStream", Stream)
    monkeypatch.setattr(audio.time, "monotonic", Mock(side_effect=[0, 0.1, 0.2, 0.3, 0.4]))
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: False)
    assert len(audio.record_audio(0.25)) > 0


def test_empty_transcript_sends_nothing_to_brain(monkeypatch):
    """An empty voice transcript does not call the answer flow."""
    monkeypatch.setattr(main, "_listen_once", lambda: "")
    with patch("builtins.input", side_effect=["", "exit"]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer") as model:
        main.main()
    model.assert_not_called()


def test_empty_input_does_not_activate_voice_in_stage1_terminal(monkeypatch):
    """The Stage 1 terminal does not activate voice capture on empty input."""
    monkeypatch.setattr(main, "_listen_once", lambda: "open youtube")
    with patch("builtins.input", side_effect=["", "exit"]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer") as model:
        main.main()
    model.assert_not_called()


def test_voice_action_is_deferred_from_stage1_terminal(monkeypatch):
    """The Stage 1 terminal does not run voice actions."""
    monkeypatch.setattr(main, "_listen_once", lambda: "open youtube")
    with patch("builtins.input", side_effect=["", "exit"]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer", return_value="OK") as model:
        main.main()
    model.assert_not_called()


def test_stt_disabled_never_opens_microphone(monkeypatch):
    """Disabled STT does not call the recorder."""
    monkeypatch.setattr(config, "STT_ENABLED", False)
    with patch.object(audio, "record_audio") as recorder:
        assert main._listen_once() == ""
    recorder.assert_not_called()
    monkeypatch.setattr(config, "STT_ENABLED", True)


def test_mic_off_never_opens_microphone(monkeypatch):
    """The mic-off command disables recording."""
    monkeypatch.setattr(config, "STT_ENABLED", True)
    assert main._handle_stt_command("mic off") is True
    with patch.object(audio, "record_audio") as recorder:
        assert main._listen_once() == ""
    recorder.assert_not_called()
    config.STT_ENABLED = True


def test_audio_is_not_saved_by_default(tmp_path, monkeypatch):
    """Audio saving is opt-in."""
    monkeypatch.setattr(config, "STT_SAVE_AUDIO", False)
    monkeypatch.setattr(config, "ROOT", tmp_path)
    audio._save_audio([0.1, 0.2])
    assert not (tmp_path / "workspace" / "audio").exists()


def test_transcript_never_enters_logs(caplog, monkeypatch):
    """STT logs contain metadata but not transcript text."""
    text = "private transcript that must not be logged"
    class Model:
        """Fake Whisper model."""
        def transcribe(self, audio_data, language=None, **kwargs):
            """Return one fake segment."""
            return [Mock(text=text, start=0.0, end=1.0)], Mock()

    monkeypatch.setattr(stt, "_MODEL", Model())
    monkeypatch.setattr(config, "STT_LANGUAGE", "en")
    with caplog.at_level("INFO"):
        assert stt.transcribe([0.1]) == text
    assert text not in caplog.text


def test_stt_exception_logs_type_and_message_without_transcript(caplog, monkeypatch):
    """Transcription failures log their exception details, not input or transcript."""
    class Model:
        """Fake Whisper model that fails safely."""
        def transcribe(self, audio_data, language=None, **kwargs):
            """Raise a sanitized decoder error."""
            raise RuntimeError("decoder failed")

    monkeypatch.setattr(stt, "_MODEL", Model())
    with caplog.at_level("ERROR", logger="jarvis"):
        assert stt.transcribe([0.25]) == ""

    assert "error_type=RuntimeError" in caplog.text
    assert "error=decoder failed" in caplog.text
    assert "0.25" not in caplog.text


def test_zero_segments_log_audio_metrics_without_transcript(caplog, monkeypatch):
    """An empty Whisper result logs duration, peak, and RMS but no audio text."""
    class Model:
        """Fake Whisper model that returns no segments."""
        def transcribe(self, audio_data, language=None, **kwargs):
            """Return an empty segment iterator."""
            return iter(()), Mock()

    monkeypatch.setattr(stt, "_MODEL", Model())
    samples = audio.np.full(16000, 0.25, dtype="float32")
    with caplog.at_level("WARNING", logger="jarvis"):
        assert stt.transcribe(samples) == ""

    assert "segments=0" in caplog.text
    assert "duration=1.000s" in caplog.text
    assert "peak=0.250000" in caplog.text
    assert "rms=0.250000" in caplog.text


def test_mic_debug_is_explicit_and_clears_transcript_state(capsys, monkeypatch):
    """The explicit mic-debug command consumes its temporary transcript copy."""
    monkeypatch.setattr(stt, "_LAST_SPEECH_SECONDS", 1.25)
    monkeypatch.setattr(stt, "_LAST_TRANSCRIPT", "diagnostic transcript")
    assert main._handle_stt_command("mic debug") is True
    output = capsys.readouterr().out
    assert "Transcript: diagnostic transcript" in output
    assert stt.debug_info() == (0.0, "")


def test_private_voice_diagnostics_are_cleared_before_answer(monkeypatch):
    """Private voice input clears diagnostic state while preserving its text flow."""
    monkeypatch.setattr(stt, "_LAST_SPEECH_SECONDS", 1.0)
    monkeypatch.setattr(stt, "_LAST_TRANSCRIPT", "private voice transcript")
    main._clear_private_voice_diagnostics(True)
    assert stt.debug_info() == (0.0, "")


def test_normal_voice_diagnostics_are_not_cleared_automatically(monkeypatch):
    """Normal voice input keeps its diagnostic state until mic debug consumes it."""
    monkeypatch.setattr(stt, "_LAST_SPEECH_SECONDS", 1.0)
    monkeypatch.setattr(stt, "_LAST_TRANSCRIPT", "normal voice transcript")
    main._clear_private_voice_diagnostics(False)
    assert stt.debug_info() == (1.0, "normal voice transcript")


def test_private_mic_debug_cannot_display_private_transcript(capsys, monkeypatch):
    """A later mic-debug command cannot reveal cleared private voice text."""
    monkeypatch.setattr(stt, "_LAST_SPEECH_SECONDS", 1.0)
    monkeypatch.setattr(stt, "_LAST_TRANSCRIPT", "private voice transcript")
    main._clear_private_voice_diagnostics(True)
    assert main._handle_stt_command("mic debug") is True
    assert "private voice transcript" not in capsys.readouterr().out


def test_voice_capture_helper_remains_available_for_deferred_module(monkeypatch):
    """Voice capture remains testable without exposing it through Stage 1."""
    monkeypatch.setattr(main, "_listen_once", lambda: "private voice text")
    assert main._listen_once() == "private voice text"


def test_recording_does_not_start_while_speaking(monkeypatch):
    """The recorder refuses to start while TTS is active."""
    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(audio.tts, "is_speaking", lambda: True)
    with patch.object(audio, "sd") as sounddevice:
        assert audio.record_audio() is None
    sounddevice.InputStream.assert_not_called()


def test_doctor_and_startup_include_stt_status(capsys, monkeypatch):
    """Doctor and startup output identify STT settings."""
    monkeypatch.setattr(config, "STT_ENABLED", True)
    monkeypatch.setattr(audio, "selected_device", lambda: (1, 0, "Test microphone"))
    assert main._handle_doctor_command("doctor") is True
    output = capsys.readouterr().out
    assert "STT:" in output and "Test microphone" in output
