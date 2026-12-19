"""Terminal chat loop."""
from __future__ import annotations
from difflib import get_close_matches
from typing import Any
import logging
import re
import time
from pathlib import Path
from .brain import _clean_user_text, answer
from .brain import PROVIDER_MANAGER
from . import config
from .config import LOG_FILE
from .voice import clean_for_speech, list_voices, speak
from .voice import audio, stt
from .brain import _action_request
from .memory import ConversationMemory

logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_VOICE_TEXT_MODE_ALIASES = {
    "text mode",
    "switch to text mode",
    "go to text mode",
    "enter text mode",
    "stop voice mode",
}
_VOICE_EXIT_ALIASES = {"exit", "quit", "exit jarvis", "quit jarvis", "close jarvis"}


def _voice_control_command(transcript: str) -> str | None:
    """Return an exact voice control command after safe punctuation cleanup."""
    normalized = re.sub(r"[^\w\s]+", " ", str(transcript).casefold())
    normalized = " ".join(normalized.split())
    for prefix in ("hey jarvis", "jarvis"):
        if normalized.startswith(f"{prefix} "):
            normalized = normalized[len(prefix):].strip()
            break
    if normalized in _VOICE_TEXT_MODE_ALIASES:
        return "text_mode"
    if normalized in _VOICE_EXIT_ALIASES:
        return "exit"
    return None


def _stt_error_message() -> str:
    """Return a short safe microphone error message."""
    messages = {
        "microphone_unavailable": "Microphone unavailable. Install the STT packages and check Windows microphone permissions.",
        "speech_output_active": "Speech is still playing. Please try again after it finishes.",
        "cancelled": "Recording cancelled.",
        "PermissionError": "Microphone permission denied. Check Windows Settings > Privacy & security > Microphone.",
        "PortAudioError": "Microphone is busy or unavailable. Close other audio apps and check Windows microphone permissions.",
        "OSError": "Microphone unavailable. Check Windows Settings > Privacy & security > Microphone.",
    }
    return messages.get(audio.last_error(), "Microphone error. Check Windows Settings > Privacy & security > Microphone.")


def _download_approved(prompt: str) -> bool:
    """Ask for typed approval before downloading the offline model."""
    try:
        print(prompt)
        return input("Download model? (y/n) ").strip().lower() in {"y", "yes"}
    except (EOFError, KeyboardInterrupt):
        return False


def _listen_once(max_seconds: float | None = None, quiet: bool = False) -> str:
    """Record and transcribe one utterance after typed model approval."""
    if not config.STT_ENABLED:
        print("Microphone is off. Type 'mic on' to enable it.")
        return ""
    if not stt.ensure_model(_download_approved):
        print("Offline speech model is not ready. Approve its download or check the STT installation.")
        return ""
    if not quiet:
        print("Listening...")
    samples = audio.record_audio(max_seconds)
    if samples is None:
        print(_stt_error_message())
        return ""
    if not quiet:
        print("Processing...")
    text = stt.transcribe(samples).strip()
    if len(text) < 3:
        print("I didn't catch that.")
        return ""
    return text


def _clear_private_voice_diagnostics(private_mode: bool) -> None:
    """Remove diagnostic speech state after a private voice capture."""
    if private_mode:
        stt.clear_debug_info()


def _microphone_name() -> str:
    """Return the configured microphone name without opening it."""
    number, _, name = audio.selected_device()
    return f"{number}: {name}" if number is not None else name


def _mic_hint(peak: float) -> None:
    """Print a hint when the microphone signal is too quiet."""
    if peak < float(config.STT_MIN_LOUDNESS):
        print("Very quiet. Check that the microphone is not muted, try another with 'mics' and 'mic <number>', and check Windows Settings > Privacy & security > Microphone.")


def _countdown() -> None:
    """Show the short recording countdown."""
    print("3... 2... 1... Speak now")


def _recording_levels(samples: Any) -> tuple[float, float]:
    """Return peak and RMS loudness for mono samples."""
    if getattr(audio, "np", None) is None or samples is None or len(samples) == 0:
        return 0.0, 0.0
    values = audio.np.asarray(samples).reshape(-1)
    return float(audio.np.max(audio.np.abs(values))), float(audio.np.sqrt(audio.np.mean(audio.np.square(values))))


def _mic_test() -> None:
    """Run the five-second microphone test and print its result."""
    if not stt.ensure_model(_download_approved):
        print("Offline speech model is not ready. Approve its download or check the STT installation.")
        return
    try:
        planned = audio.device_settings()
        print(f"Microphone: {planned['device_name']}; sample rate: {planned['sample_rate']} Hz; channels: {planned['channels']}")
    except Exception:
        pass
    _countdown()
    samples = audio.record_audio(5)
    if samples is None:
        print(_stt_error_message())
        return
    settings = audio.last_settings()
    peak, rms = _recording_levels(samples)
    transcript = stt.transcribe(samples)
    print(f"Used: {settings['device_name']}; sample rate: {settings['sample_rate']} Hz; channels: {settings['channels']}")
    print(f"Peak loudness: {peak:.4f}")
    print(f"RMS loudness: {rms:.4f}")
    print(f"Transcript: {transcript or '(empty)'}")
    _mic_hint(peak)


def _mic_scan() -> None:
    """Record briefly from each distinct physical input device."""
    blocked = ("stereo mix", "pc speaker", "virtual")
    devices: list[tuple[int, str]] = []
    seen: set[str] = set()
    for number, name in audio.list_microphones():
        key = name.casefold()
        if any(word in key for word in blocked) or key in seen:
            continue
        seen.add(key)
        devices.append((number, name))
    print("Device | Name | Sample rate | Channels | Peak loudness")
    for number, name in devices:
        try:
            input(f"Speak now on: {name} (press Enter)")
            device = audio.device_for_number(number)
            if device is None or device[2] <= 0:
                print(f"{number} | {name} | skipped: not an input device")
                continue
            samples = audio.record_audio(2, device_index=device[0])
            if samples is None:
                print(f"{number} | {name} | skipped: {audio.last_error()}")
                continue
            settings = audio.last_settings()
            peak, _ = _recording_levels(samples)
            print(f"{number} | {name} | {settings['sample_rate']} | {settings['channels']} | {peak:.4f}")
        except (KeyboardInterrupt, EOFError):
            print(f"{number} | {name} | skipped: cancelled")


def _mic_save() -> None:
    """Record five seconds to the explicit microphone-test WAV path."""
    target = config.ROOT / "workspace" / "audio" / "mic_test.wav"
    try:
        if input("Save a five-second microphone recording? (y/n) ").strip().lower() not in {"y", "yes"}:
            print("OK, cancelled.")
            return
    except (KeyboardInterrupt, EOFError):
        print("OK, cancelled.")
        return
    _countdown()
    samples = audio.record_audio(5, save_path=target)
    if samples is None:
        print(_stt_error_message())
        return
    print(f"Saved microphone recording to {target}")
    print("This file contains your voice and will be deleted when you type 'mic delete'.")


def _mic_delete() -> None:
    """Delete the explicit microphone-test WAV after typed confirmation."""
    target = config.ROOT / "workspace" / "audio" / "mic_test.wav"
    if not target.exists():
        print("No microphone test recording exists.")
        return
    try:
        if input("Delete mic_test.wav? (y/n) ").strip().lower() not in {"y", "yes"}:
            print("OK, cancelled.")
            return
    except (KeyboardInterrupt, EOFError):
        print("OK, cancelled.")
        return
    try:
        target.unlink()
        print(f"Deleted {target}")
    except OSError as error:
        print(f"Could not delete recording: {type(error).__name__}")


def _handle_stt_command(user_text: str) -> bool:
    """Handle microphone commands without calling a model."""
    command = _clean_user_text(user_text).lower()
    if command == "mic on":
        config.STT_ENABLED = True
        print("Microphone on.")
        return True
    if command == "mic off":
        config.STT_ENABLED = False
        print("Microphone off.")
        return True
    if command == "mics":
        microphones = audio.list_microphones()
        if not microphones:
            print("No microphones found. Check Windows Settings > Privacy & security > Microphone.")
        else:
            for number, name in microphones:
                print(f"{number}. {name}")
        return True
    if command == "mics all":
        devices = audio.list_microphones(include_all=True)
        if not devices:
            print("No audio devices found.")
        else:
            for number, name in devices:
                print(f"{number}. {name}")
        return True
    if command.startswith("mic ") and command.removeprefix("mic ").isdigit():
        try:
            number = int(command.removeprefix("mic "))
            device = audio.device_for_number(number)
            if device is None or device[2] <= 0:
                raise ValueError
            raw_index, name, _ = device
            config.STT_DEVICE_INDEX = str(raw_index)
            print(f"Microphone {number} selected: {name}.")
        except (IndexError, ValueError):
            print("That microphone number was not found.")
        return True
    if command == "mic use best":
        device = audio.best_microphone()
        if device is None:
            print("No usable microphone was found.")
        else:
            number, raw_index, name = device
            config.STT_DEVICE_INDEX = str(raw_index)
            print(f"Microphone {number} selected: {name}.")
        return True
    if command == "mic test":
        _mic_test()
        return True
    if command == "mic scan":
        _mic_scan()
        return True
    if command == "mic save":
        _mic_save()
        return True
    if command == "mic delete":
        _mic_delete()
        return True
    if command == "mic debug":
        seconds, transcript = stt.debug_info()
        print(f"Voice-activity speech seconds: {seconds:.2f}")
        print(f"Transcript: {transcript or '(empty)'}")
        stt.clear_debug_info()
        return True
    return False

def main() -> None:
    """Run the terminal chat loop with optional voice input."""
    history = ConversationMemory(max_messages=getattr(config, "MEMORY_MAX_MESSAGES", config.MAX_MESSAGES))
    private_mode = False
    print(f"JARVIS v{config.APP_VERSION}")
    print("Hybrid AI assistant: Gemini online primary | Ollama local fallback")
    for status_line in PROVIDER_MANAGER.status_lines():
        print(status_line)
    print("Type a message, 'voice mode', 'wake mode', 'private on', 'private off', 'exit', or 'quit'.")
    if config.VOICE_INPUT_ENABLED:
        private_mode, exit_requested = _start_voice_mode(history, private_mode)
        if exit_requested:
            return
    while True:
        prompt = "[private] You: " if private_mode else "You: "
        try:
            raw_input = input(prompt)
        except (KeyboardInterrupt, EOFError):
            print("\nJARVIS: Goodbye!")
            break
        user_text = _clean_user_text(raw_input)
        if not user_text:
            continue
        if user_text.casefold() in {"exit", "quit"}:
            print("JARVIS: Goodbye!")
            break
        if user_text.casefold() == "voice mode":
            private_mode, exit_requested = _voice_mode(history, private_mode)
            if exit_requested:
                break
            continue
        if user_text.casefold() == "wake mode":
            private_mode, exit_requested = _wake_mode(history, private_mode)
            if exit_requested:
                break
            continue
        private_command = _handle_private_command(user_text, private_mode)
        if private_command is not None:
            private_mode = private_command
            continue
        try:
            reply = answer(user_text, history, private_mode)
            print("JARVIS:", reply)
            _speak_reply(reply)
        except Exception as error:
            print("JARVIS: I can't reach the configured AI providers right now.")
            status = getattr(error, "status_code", None) or getattr(error, "code", None) or "unknown"
            print(f"Details: error_type={type(error).__name__}, status={status}")


def _speak_reply(reply: str) -> None:
    """Speak a normal reply only when voice output is enabled."""
    if config.VOICE_ENABLED:
        try:
            if not speak(clean_for_speech(reply)):
                print("Speech output was unavailable; the response remains on screen.")
        except Exception as error:
            print(f"Speech output failed ({type(error).__name__}); the response remains on screen.")


def _start_voice_mode(history: list[dict[str, Any]], private_mode: bool) -> tuple[bool, bool]:
    """Enter voice mode once at startup and return to the text dispatcher."""
    return _voice_mode(history, private_mode, startup=True)


def _voice_mode(history: list[dict[str, Any]], private_mode: bool, startup: bool = False) -> tuple[bool, bool]:
    """Run the opt-in voice loop and return the updated mode and exit flag."""
    print("Voice mode active. Say 'text mode' to return to text mode, or 'exit' to quit.")
    while True:
        try:
            transcript = _listen_once()
        except Exception as error:
            print(f"Voice input failed ({type(error).__name__}).")
            transcript = ""
        if not transcript:
            if startup:
                print("Voice mode is unavailable. Returning to text mode.")
                return private_mode, False
            print("Voice input is unavailable or empty. Type 'text mode' to return to text mode, or press Enter to try again.")
            try:
                fallback = _clean_user_text(input("Voice fallback: "))
            except (KeyboardInterrupt, EOFError):
                print("\nReturning to text mode.")
                return private_mode, False
            control = _voice_control_command(fallback)
            if control == "text_mode":
                print("Text mode active.")
                return private_mode, False
            if control == "exit":
                print("JARVIS: Goodbye!")
                return private_mode, True
            if fallback:
                print("Still in voice mode. Use 'text mode' to return to typed input.")
            continue

        control = _voice_control_command(transcript)
        print(f"[STT DEBUG] Recognized: {transcript!r}")
        print(f"[STT DEBUG] Control command: {control!r}")
        if control == "text_mode":
            print("Text mode active.")
            return private_mode, False
        if control == "exit":
            print("JARVIS: Goodbye!")
            return private_mode, True
        private_command = _handle_private_command(transcript, private_mode)
        if private_command is not None:
            private_mode = private_command
            continue
        if _handle_voice_command(transcript) or _handle_stt_command(transcript):
            continue
        try:
            reply = answer(transcript, history, private_mode)
            print("JARVIS:", reply)
            _speak_reply(reply)
        except Exception as error:
            print("JARVIS: I can't reach the configured AI providers right now.")
            status = getattr(error, "status_code", None) or getattr(error, "code", None) or "unknown"
            print(f"Details: error_type={type(error).__name__}, status={status}")


def _wake_mode(history: list[dict[str, Any]], private_mode: bool) -> tuple[bool, bool]:
    """Run opt-in wake-word listening while reusing the existing voice pipeline."""
    if not config.WAKE_MODE_ENABLED:
        print("Wake mode is temporarily disabled. Use 'voice mode' instead.")
        return private_mode, False
    from .voice.audio_stream import MicrophoneStream
    from .voice.wakeword import WakeWordDetector

    detector = None
    stream = None
    print("Wake mode active. Say 'Hey JARVIS', then speak your command. Press Ctrl+C to cancel.")
    try:
        detector = WakeWordDetector(threshold=config.WAKE_WORD_THRESHOLD)
        stream = MicrophoneStream(max_buffer_frames=config.WAKE_AUDIO_BUFFER_FRAMES)
        stream.start()
        while True:
            try:
                frame = stream.read_frame(timeout=1.0)
                result = detector.detect(frame)
            except TimeoutError:
                continue
            except Exception as error:
                if getattr(error, "recoverable", False):
                    continue
                print(f"Wake-word microphone failed ({type(error).__name__}). Returning to text mode.")
                return private_mode, False
            if config.WAKE_DIAGNOSTICS:
                score = getattr(result, "score", None)
                duration = getattr(detector, "last_inference_seconds", None)
                dropped = getattr(stream, "dropped_frames", None)
                print(f"Wake diagnostic: score={score!r}, inference_seconds={duration!r}, dropped_frames={dropped!r}")
            if not result.detected:
                continue

            stream.stop()
            try:
                transcript = _listen_once()
            except Exception as error:
                print(f"Voice input failed ({type(error).__name__}).")
                transcript = ""
            if not transcript:
                _wake_cooldown()
                detector.reset()
                stream.start()
                continue
            control = _voice_control_command(transcript)
            print(f"[STT DEBUG] Recognized: {transcript!r}")
            print(f"[STT DEBUG] Control command: {control!r}")
            if control == "text_mode":
                print("Text mode active.")
                return private_mode, False
            if control == "exit":
                print("JARVIS: Goodbye!")
                return private_mode, True
            private_command = _handle_private_command(transcript, private_mode)
            if private_command is not None:
                private_mode = private_command
                _wake_cooldown()
                detector.reset()
                stream.start()
                continue
            if _handle_voice_command(transcript) or _handle_stt_command(transcript):
                _wake_cooldown()
                detector.reset()
                stream.start()
                continue
            try:
                reply = answer(transcript, history, private_mode)
                print("JARVIS:", reply)
                _speak_reply(reply)
            except Exception as error:
                print("JARVIS: I can't reach the configured AI providers right now.")
                status = getattr(error, "status_code", None) or getattr(error, "code", None) or "unknown"
                print(f"Details: error_type={type(error).__name__}, status={status}")
            _wake_cooldown()
            detector.reset()
            stream.start()
    except KeyboardInterrupt:
        print("\nWake mode cancelled. Returning to text mode.")
        return private_mode, False
    except Exception as error:
        print(f"Wake mode unavailable ({type(error).__name__}). Returning to text mode.")
        return private_mode, False
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception as error:
                print(f"Wake-word stream cleanup failed ({type(error).__name__}).")
        if detector is not None:
            try:
                detector.close()
            except Exception as error:
                print(f"Wake-word detector cleanup failed ({type(error).__name__}).")


def _wake_cooldown() -> None:
    """Wait between TTS completion and reopening wake-word listening."""
    try:
        cooldown = max(0.0, float(config.WAKE_POST_TTS_COOLDOWN))
    except (TypeError, ValueError, OverflowError):
        cooldown = 1.0
    if cooldown:
        time.sleep(cooldown)


def _handle_provider_command(user_text: str) -> bool:
    """Handle provider commands without calling a language model."""
    command = _clean_user_text(user_text).lower()
    if command == "provider":
        print(PROVIDER_MANAGER.status())
        return True
    if command.startswith("provider "):
        name = command.removeprefix("provider ").strip()
        if PROVIDER_MANAGER.set_provider(name):
            print(f"Provider switched to {name}.")
        else:
            return False
        return True
    return False


def _env_is_gitignored() -> bool:
    """Check whether the project environment file is ignored."""
    try:
        lines = (config.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    return any(line.strip() in {".env", "**/.env"} for line in lines)


def _handle_doctor_command(user_text: str) -> bool:
    """Show safe provider and project diagnostics without calling a model."""
    if _clean_user_text(user_text).lower() != "doctor":
        return False
    for status_line in PROVIDER_MANAGER.status_lines():
        print(status_line)
    print(f"Routing mode: {config.ROUTING_MODE}")
    print(f".env git-ignored: {_env_is_gitignored()}")
    voice_state = "on" if config.VOICE_ENABLED else "off"
    print(f"Voice: {voice_state}; rate={config.VOICE_RATE}; volume={config.VOICE_VOLUME}; voice_id={'set' if config.VOICE_ID else 'system default'}")
    settings = audio.last_settings()
    print(f"STT: {stt.model_status()}; language={config.STT_LANGUAGE}; microphone={_microphone_name()}; sample_rate={settings['sample_rate']} Hz; channels={settings['channels']}; enabled={config.STT_ENABLED}")
    return True


def _handle_voice_command(user_text: str) -> bool:
    """Handle voice commands without calling a language model."""
    command = _clean_user_text(user_text).lower()
    if command == "voice on":
        config.VOICE_ENABLED = True
        print("Voice on.")
        return True
    if command == "voice off":
        config.VOICE_ENABLED = False
        print("Voice off.")
        return True
    if command == "voices":
        voices = list_voices()
        if not voices:
            print("No speech voices found.")
        else:
            for number, (_, name, language) in enumerate(voices, 1):
                print(f"{number}. {name} ({language})")
        return True
    if command.startswith("voice "):
        try:
            number = int(command.removeprefix("voice ").strip())
            voice = list_voices()[number - 1]
            config.VOICE_ID = voice[0]
            print(f"Voice {number} selected.")
        except (ValueError, IndexError):
            return False
        return True
    if command == "faster":
        config.VOICE_RATE += 25
        print(f"Voice rate: {config.VOICE_RATE}.")
        return True
    if command == "slower":
        config.VOICE_RATE = max(50, config.VOICE_RATE - 25)
        print(f"Voice rate: {config.VOICE_RATE}.")
        return True
    return False


def _handle_mode_command(user_text: str) -> bool:
    """Handle routing-mode commands without calling a language model."""
    command = _clean_user_text(user_text).lower()
    if command == "mode":
        print(f"Mode: {config.ROUTING_MODE}; {PROVIDER_MANAGER.status()}")
        return True
    if command.startswith("mode "):
        mode = command.removeprefix("mode ").strip()
        if mode in {"smart", "gemini_first", "local_only"}:
            config.ROUTING_MODE = mode
            print(f"Routing mode switched to {mode}.")
        else:
            return False
        return True
    return False


def _handle_private_command(user_text: str, current: bool) -> bool | None:
    """Handle private-mode commands without calling a language model."""
    command = _clean_user_text(user_text).lower()
    if command == "private on":
        print("Private mode on.")
        return True
    if command == "private off":
        print("Private mode off.")
        return False
    return None


def _suggest_command(user_text: str) -> str | None:
    """Return one close Jarvis command for confirmation, if any."""
    choices = (
        "voice on", "voice off", "voices", "faster", "slower", "doctor", "exit",
        "provider", "provider ollama", "provider gemini", "mode", "mode smart",
        "mode gemini_first", "mode local_only", "private on", "private off", "listen",
        "mics", "mics all", "mic test", "mic scan", "mic save", "mic delete", "mic debug", "mic use best", "mic off", "mic on",
    )
    matches = get_close_matches(_clean_user_text(user_text).lower(), choices, n=1, cutoff=config.COMMAND_MIN_SIMILARITY)
    return matches[0] if matches else None
