"""Offline tests for the Stage 1 terminal interface."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from jarvis import main


def run_terminal(monkeypatch, inputs, answer_result="reply", answer_side_effect=None):
    """Run the terminal loop with mocked input, status, and brain calls."""
    values = iter(inputs)
    monkeypatch.setattr(main.config, "VOICE_ENABLED", False)
    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", False)

    def fake_input(_prompt):
        """Return the next test input."""
        value = next(values)
        if isinstance(value, BaseException):
            raise value
        return value

    with patch("builtins.input", side_effect=fake_input), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(
        main.PROVIDER_MANAGER,
        "status_lines",
        return_value=["Gemini: configured", "Ollama: configured"],
    ), patch.object(main, "answer", return_value=answer_result, side_effect=answer_side_effect) as mocked:
        main.main()
    return mocked


def test_startup_enters_voice_mode_before_text_input(monkeypatch):
    """Startup delegates to voice mode before accepting typed input."""
    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", True)
    calls = []

    def start_voice(history, private_mode):
        """Record startup voice entry and return to text mode."""
        calls.append((history, private_mode))
        return private_mode, False

    with patch("builtins.input", side_effect=["exit"]), patch.object(main, "_start_voice_mode", side_effect=start_voice), patch.object(main.PROVIDER_MANAGER, "status_lines", return_value=[]):
        main.main()
    assert len(calls) == 1
    assert calls[0][1] is False


def test_disabled_voice_input_starts_typed_without_loading_models(monkeypatch, capsys):
    """Disabled startup goes straight to typing without microphone or model calls."""
    prompts = []

    def fake_input(prompt):
        prompts.append(prompt)
        return "exit"

    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", False)
    with patch("builtins.input", side_effect=fake_input), patch.object(
        main.PROVIDER_MANAGER, "status_lines", return_value=[]
    ), patch.object(main, "_start_voice_mode") as startup_voice, patch.object(
        main, "_listen_once"
    ) as listen, patch.object(main.stt, "ensure_model") as whisper_model, patch.object(
        main.audio, "record_audio"
    ) as recorder, patch.object(main, "_wake_mode") as wake_mode:
        main.main()

    output = capsys.readouterr().out
    assert prompts == ["You: "]
    assert "Listening..." not in output
    startup_voice.assert_not_called()
    listen.assert_not_called()
    whisper_model.assert_not_called()
    recorder.assert_not_called()
    wake_mode.assert_not_called()


def test_voice_input_enabled_can_be_overridden_by_config_json(monkeypatch, tmp_path):
    """The normal config.json setting can opt startup back into voice input."""
    config_path = tmp_path / "config.json"
    config_path.write_text('{"VOICE_INPUT_ENABLED": true}', encoding="utf-8")
    monkeypatch.setattr(main.config, "CONFIG_FILE", config_path)
    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", False)

    main.config.load_config()

    assert main.config.VOICE_INPUT_ENABLED is True


def test_text_and_voice_dispatch_share_one_memory_session(monkeypatch):
    """The startup voice dispatcher and later text turn receive one context object."""
    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", True)
    contexts = []

    def start_voice(history, private_mode):
        """Capture the startup session object."""
        contexts.append(history)
        return private_mode, False

    def fake_answer(text, history, private_mode):
        """Capture the text-mode session object."""
        contexts.append(history)
        return "reply"

    with patch("builtins.input", side_effect=["hello", "exit"]), patch.object(main, "_start_voice_mode", side_effect=start_voice), patch.object(main.PROVIDER_MANAGER, "status_lines", return_value=[]), patch.object(main, "answer", side_effect=fake_answer), patch.object(main, "_speak_reply"):
        main.main()
    assert len(contexts) == 2
    assert contexts[0] is contexts[1]


def test_startup_voice_failure_falls_back_to_text_mode(monkeypatch):
    """A startup microphone/STT failure returns to the normal text loop."""
    monkeypatch.setattr(main.config, "VOICE_INPUT_ENABLED", True)
    monkeypatch.setattr(main, "_listen_once", lambda: "")
    with patch("builtins.input", side_effect=["hello", "exit"]), patch.object(main.PROVIDER_MANAGER, "status_lines", return_value=[]), patch.object(main, "answer", return_value="reply") as answer:
        main.main()
    answer.assert_called_once()
    assert answer.call_args.args[0] == "hello"


def test_startup_voice_text_mode_transition_returns_to_text(monkeypatch):
    """Spoken text mode exits startup voice mode without opening another loop."""
    monkeypatch.setattr(main, "_listen_once", lambda: "text mode")
    assert main._start_voice_mode([], False) == (False, False)


def test_startup_banner_and_safe_provider_status(capsys, monkeypatch):
    """Startup identifies the app and providers without exposing extra commands."""
    run_terminal(monkeypatch, ["exit"])
    output = capsys.readouterr().out
    assert "JARVIS v" in output
    assert "Gemini online primary | Ollama local fallback" in output
    assert "Gemini: configured" in output
    assert "Ollama: configured" in output
    assert "voice on" not in output.casefold()
    assert "provider gemini" not in output.casefold()


def test_normal_text_input_uses_existing_brain(capsys, monkeypatch):
    """Normal text is passed to the existing brain."""
    mocked = run_terminal(monkeypatch, ["hello", "quit"])
    assert mocked.call_count == 1
    assert mocked.call_args.args[0] == "hello"
    assert mocked.call_args.args[2] is False
    assert "JARVIS: reply" in capsys.readouterr().out


def test_text_mode_answer_is_spoken_once(monkeypatch):
    """Typed answers use the existing speech helper exactly once."""
    with patch("builtins.input", side_effect=["hello", "exit"]), patch.object(main.PROVIDER_MANAGER, "status_lines", return_value=[]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer", return_value="typed reply"), patch.object(main, "_speak_reply") as speech:
        main.main()
    speech.assert_called_once_with("typed reply")


def test_text_response_remains_visible_when_speech_fails(monkeypatch, capsys):
    """Speech failures do not discard the displayed typed answer."""
    monkeypatch.setattr(main.config, "VOICE_ENABLED", True)
    with patch("builtins.input", side_effect=["hello", "exit"]), patch.object(main.PROVIDER_MANAGER, "status_lines", return_value=[]), patch.object(main, "_start_voice_mode", return_value=(False, False)), patch.object(main, "answer", return_value="visible reply"), patch.object(main, "speak", side_effect=RuntimeError("tts failure")):
        main.main()
    assert "JARVIS: visible reply" in capsys.readouterr().out


def test_empty_input_is_ignored(monkeypatch):
    """Empty input does not invoke the brain or voice features."""
    mocked = run_terminal(monkeypatch, ["", "   ", "exit"])
    mocked.assert_not_called()


@pytest.mark.parametrize("command", ["exit", "quit"])
def test_exit_commands(monkeypatch, capsys, command):
    """Both supported exit commands stop the loop."""
    mocked = run_terminal(monkeypatch, [command])
    mocked.assert_not_called()
    assert "Goodbye" in capsys.readouterr().out


@pytest.mark.parametrize("signal", [KeyboardInterrupt(), EOFError()])
def test_ctrl_c_and_eof_are_graceful(monkeypatch, capsys, signal):
    """Ctrl+C and EOF leave the terminal cleanly."""
    mocked = run_terminal(monkeypatch, [signal])
    mocked.assert_not_called()
    assert "Goodbye" in capsys.readouterr().out


def test_provider_error_is_sanitized(capsys, monkeypatch):
    """Provider failures show safe diagnostics and do not crash the loop."""
    mocked = run_terminal(monkeypatch, ["hello", "exit"], answer_side_effect=RuntimeError("secret-token"))
    assert mocked.call_count == 1
    output = capsys.readouterr().out
    assert "configured AI providers" in output
    assert "error_type=RuntimeError" in output
    assert "secret-token" not in output


def test_private_mode_is_preserved(monkeypatch):
    """The retained private-mode command reaches the brain correctly."""
    mocked = run_terminal(monkeypatch, ["private on", "hello", "private off", "exit"])
    assert mocked.call_count == 1
    assert mocked.call_args.args[2] is True


def test_voice_mode_routes_transcript_to_brain_and_speech(monkeypatch):
    """Voice mode sends a transcript through the existing brain and TTS helpers."""
    transcripts = iter(["hello from microphone", "text mode"])
    monkeypatch.setattr(main, "_listen_once", lambda: next(transcripts))
    with patch.object(main, "_speak_reply") as speech:
        mocked = run_terminal(monkeypatch, ["voice mode", "exit"], answer_result="spoken reply")
    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "hello from microphone"
    assert mocked.call_args.args[2] is False
    speech.assert_called_once_with("spoken reply")


def test_voice_mode_returns_to_text_mode(monkeypatch):
    """The explicit voice-mode command returns control to the text loop."""
    monkeypatch.setattr(main, "_listen_once", lambda: "text mode")
    mocked = run_terminal(monkeypatch, ["voice mode", "hello", "exit"])
    mocked.assert_called_once()
    assert mocked.call_args.args[0] == "hello"
    assert mocked.call_args.args[2] is False


def test_voice_mode_private_state_reaches_brain(monkeypatch):
    """Private mode remains effective for transcripts captured in voice mode."""
    transcripts = iter(["private on", "private question", "private off", "text mode"])
    monkeypatch.setattr(main, "_listen_once", lambda: next(transcripts))
    with patch.object(main, "_speak_reply"):
        mocked = run_terminal(monkeypatch, ["voice mode", "exit"], answer_result="local reply")
    assert mocked.call_args.args[0] == "private question"
    assert mocked.call_args.args[2] is True


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("text mode", "text_mode"),
        ("SWITCH TO TEXT MODE.", "text_mode"),
        ("go to text mode!", "text_mode"),
        ("Enter text mode...", "text_mode"),
        ("stop voice mode", "text_mode"),
        ("Hey JARVIS, switch to text mode", "text_mode"),
        ("  hey jarvis ... go to text mode!!!  ", "text_mode"),
        ("exit", "exit"),
        ("QUIT", "exit"),
        ("exit JARVIS!", "exit"),
        ("quit, JARVIS", "exit"),
        ("close JARVIS.", "exit"),
    ],
)
def test_voice_control_aliases_are_normalized_exactly(spoken, expected):
    """Supported spoken aliases normalize to local control commands."""
    assert main._voice_control_command(spoken) == expected


@pytest.mark.parametrize("spoken", ["What is text mode?", "Can you quit the application?", "Should I exit now?"])
def test_ordinary_questions_do_not_trigger_voice_control(monkeypatch, spoken):
    """Words resembling controls do not match inside ordinary questions."""
    assert main._voice_control_command(spoken) is None
    transcripts = iter([spoken, "text mode"])
    monkeypatch.setattr(main, "_listen_once", lambda: next(transcripts))
    with patch.object(main, "answer", return_value="reply") as answer, patch.object(main, "_speak_reply"):
        result = main._voice_mode([], False)
    assert result == (False, False)
    answer.assert_called_once_with(spoken, [], False)


@pytest.mark.parametrize("spoken", ["text mode", "switch to text mode", "go to text mode", "enter text mode", "stop voice mode"])
def test_voice_text_mode_aliases_return_without_calling_brain(monkeypatch, spoken):
    """Every text-mode alias returns locally before answer()."""
    monkeypatch.setattr(main, "_listen_once", lambda: spoken)
    with patch.object(main, "answer") as answer:
        result = main._voice_mode([], True)
    assert result == (True, False)
    answer.assert_not_called()


@pytest.mark.parametrize("spoken", ["Hey JARVIS, switch to text mode", "  Hey JARVIS, go to text mode!!!  "])
def test_wake_prefix_text_mode_aliases_return_without_calling_brain(monkeypatch, spoken):
    """Wake-word prefixes do not prevent local text-mode handling."""
    monkeypatch.setattr(main, "_listen_once", lambda: spoken)
    with patch.object(main, "answer") as answer:
        result = main._voice_mode([], True)
    assert result == (True, False)
    answer.assert_not_called()


@pytest.mark.parametrize("spoken", ["exit", "quit", "exit JARVIS", "quit JARVIS", "close JARVIS"])
def test_voice_exit_aliases_terminate_without_calling_brain(monkeypatch, spoken):
    """Every exit alias terminates locally before answer()."""
    monkeypatch.setattr(main, "_listen_once", lambda: spoken)
    with patch.object(main, "answer") as answer:
        result = main._voice_mode([], False)
    assert result == (False, True)
    answer.assert_not_called()


def test_voice_input_failure_offers_text_fallback_without_crashing(monkeypatch, capsys):
    """Microphone failure can leave voice mode without terminating the app unexpectedly."""
    monkeypatch.setattr(main, "_listen_once", lambda: "")
    with patch.object(main, "answer") as model:
        run_terminal(monkeypatch, ["voice mode", "text mode", "exit"])
    model.assert_not_called()
    assert "return to text mode" in capsys.readouterr().out.casefold()


def test_wake_mode_is_disabled_by_default(monkeypatch, capsys):
    """The wake command does not open models or microphones when disabled."""
    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", False)
    with patch("jarvis.voice.wakeword.WakeWordDetector") as detector, patch("jarvis.voice.audio_stream.MicrophoneStream") as stream:
        result = main._wake_mode([], False)
    assert result == (False, False)
    detector.assert_not_called()
    stream.assert_not_called()
    output = capsys.readouterr().out.casefold()
    assert "temporarily disabled" in output
    assert "voice mode" in output


def test_wake_mode_command_enters_the_opt_in_loop(monkeypatch):
    """The typed wake command delegates to the isolated wake loop."""
    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", True)
    with patch.object(main, "_wake_mode", return_value=(False, False)) as wake_loop:
        run_terminal(monkeypatch, ["wake mode", "exit"])
    wake_loop.assert_called_once()


def test_wake_mode_routes_detection_to_existing_voice_pipeline(monkeypatch):
    """A detection stops streaming, recognizes once, answers once, and resumes."""
    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", True)
    monkeypatch.setattr(main.config, "WAKE_POST_TTS_COOLDOWN", 0.25)
    fake_detector = Mock()
    fake_detector.detect.side_effect = [SimpleNamespace(detected=False), SimpleNamespace(detected=True), SimpleNamespace(detected=True)]
    fake_stream = Mock()
    fake_stream.read_frame.side_effect = ["frame-1", "frame-2", "frame-3"]
    calls = {"listen": 0}

    def listen():
        """Return one deterministic command and then cancel wake mode."""
        calls["listen"] += 1
        return "what time is it" if calls["listen"] == 1 else "text mode"

    monkeypatch.setattr(main, "_listen_once", listen)
    with patch("jarvis.voice.wakeword.WakeWordDetector", return_value=fake_detector), patch("jarvis.voice.audio_stream.MicrophoneStream", return_value=fake_stream), patch.object(main, "answer", return_value="reply") as answer, patch.object(main, "_speak_reply") as speech, patch.object(main.time, "sleep") as sleep:
        result = main._wake_mode([], False)
    assert result == (False, False)
    assert fake_detector.detect.call_args_list[0].args == ("frame-1",)
    assert fake_detector.detect.call_args_list[1].args == ("frame-2",)
    assert answer.call_count == 1
    assert answer.call_args.args[0] == "what time is it"
    speech.assert_called_once_with("reply")
    assert fake_stream.stop.call_count == 2
    assert fake_stream.start.call_count == 2
    sleep.assert_called_once_with(0.25)
    fake_stream.close.assert_called_once()
    fake_detector.close.assert_called_once()


def test_wake_mode_preserves_private_state_and_cleans_up_on_error(monkeypatch):
    """Private mode reaches the existing brain and stream errors clean up."""
    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", True)
    fake_detector = Mock()
    fake_detector.detect.return_value = SimpleNamespace(detected=True)
    fake_stream = Mock()
    fake_stream.read_frame.side_effect = OSError("device disconnected")
    with patch("jarvis.voice.wakeword.WakeWordDetector", return_value=fake_detector), patch("jarvis.voice.audio_stream.MicrophoneStream", return_value=fake_stream):
        result = main._wake_mode([], True)
    assert result == (True, False)
    fake_stream.close.assert_called_once()
    fake_detector.close.assert_called_once()


def test_wake_mode_continues_after_recoverable_stream_overflow(monkeypatch):
    """A transient input overflow does not lose the next wake decision."""
    from jarvis.voice.audio_stream import AudioStreamError

    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", True)
    fake_detector = Mock()
    fake_detector.detect.return_value = SimpleNamespace(detected=True, score=0.9)
    fake_stream = Mock()
    fake_stream.read_frame.side_effect = [AudioStreamError("input overflow", recoverable=True), "frame"]
    monkeypatch.setattr(main, "_listen_once", lambda: "text mode")
    with patch("jarvis.voice.wakeword.WakeWordDetector", return_value=fake_detector), patch("jarvis.voice.audio_stream.MicrophoneStream", return_value=fake_stream):
        result = main._wake_mode([], False)
    assert result == (False, False)
    fake_detector.detect.assert_called_once_with("frame")
    fake_stream.close.assert_called_once()


def test_wake_mode_exits_on_fatal_stream_error(monkeypatch):
    """Fatal microphone failures still leave wake mode safely."""
    from jarvis.voice.audio_stream import AudioStreamError

    monkeypatch.setattr(main.config, "WAKE_MODE_ENABLED", True)
    fake_detector = Mock()
    fake_stream = Mock()
    fake_stream.read_frame.side_effect = AudioStreamError("device disconnected")
    with patch("jarvis.voice.wakeword.WakeWordDetector", return_value=fake_detector), patch("jarvis.voice.audio_stream.MicrophoneStream", return_value=fake_stream):
        result = main._wake_mode([], True)
    assert result == (True, False)
    fake_detector.detect.assert_not_called()
    fake_stream.close.assert_called_once()


@pytest.mark.parametrize("deferred_command", ["voice on", "listen", "provider gemini", "mode local_only", "create task test", "plan my day"])
def test_deferred_commands_are_not_handled_by_stage1_loop(monkeypatch, deferred_command):
    """Deferred commands are treated as normal text, not active terminal commands."""
    mocked = run_terminal(monkeypatch, [deferred_command, "exit"])
    assert mocked.call_count == 1
    assert mocked.call_args.args[0] == deferred_command
