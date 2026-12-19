"""Central Jarvis settings."""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

APP_VERSION = "1.0.0"
MODEL = "llama3.2:3b"
LLM_PROVIDER = "ollama"
LLM_FALLBACK_PROVIDER = "ollama"
GEMINI_MODEL = "gemini-3.5-flash-lite"
ROUTING_MODE = "gemini_first"
# Words that usually mean the answer needs live data, tools, or careful reasoning.
ROUTING_GEMINI_KEYWORDS = ("weather", "air quality", "aqi", "news", "latest", "current", "search", "look up", "summarize", "explain", "compare", "why", "how")
# Words that usually describe a short, casual conversation for the local model.
ROUTING_LOCAL_KEYWORDS = ("hello", "hi", "hey", "thanks", "thank you", "okay", "ok", "good morning", "good night")
# Short messages without a tool keyword are treated as casual in smart mode.
ROUTING_LOCAL_MAX_CHARS = 120
# Minimum similarity for asking before running a misspelled Jarvis command.
COMMAND_MIN_SIMILARITY = 0.70
# Common city names used only for local typo recovery after geocoding fails.
COMMON_CITIES = (
    "Ahmedabad", "Bengaluru", "Bhopal", "Chandigarh", "Chennai", "Delhi",
    "Hyderabad", "Jaipur", "Kanpur", "Kochi", "Kolkata", "Lucknow", "Mumbai",
    "Nagpur", "Patna", "Pune", "Surat", "Thiruvananthapuram", "Varanasi",
    "Agra", "Amritsar", "New York", "London", "Paris", "Tokyo", "Sydney",
    "Singapore", "Dubai", "Toronto", "Berlin", "Rome", "Chicago", "Los Angeles",
)
MAX_MESSAGES = 10
MEMORY_MAX_MESSAGES = 20
MAX_TOOL_ROUNDS = 4
MAX_PLANNED_TASKS = 4
MAX_SEARCH_CALLS = 6
MAX_RESULTS_PER_TASK = 5
MAX_PLAN_REPAIR_ATTEMPTS = 1
TIMEOUT = 10
MAX_TOOL_CHARS = 3000
DEBUG = True
VOICE_ENABLED = True
VOICE_RATE = 180
VOICE_VOLUME = 1.0
VOICE_ID = ""
VOICE_MAX_CHARS = 400
STT_ENABLED = True
STT_MODEL_SIZE = "base"
STT_LANGUAGE = "en"
STT_DEVICE_INDEX = ""
STT_SILENCE_SECONDS = 1.0
STT_SILENCE_THRESHOLD = 0.01
STT_MAX_SECONDS = 15
# Scale the measured room noise floor for adaptive speech-start and silence-stop thresholds.
STT_NOISE_START_MULTIPLIER = 3.0
STT_NOISE_STOP_MULTIPLIER = 1.5
# Peak loudness below this value produces a microphone-volume hint.
STT_MIN_LOUDNESS = 0.02
# Lower-than-default VAD threshold helps keep quiet speech segments.
STT_VAD_THRESHOLD = 0.35
# Choose how multichannel input becomes mono: average or loudest RMS channel.
STT_CHANNEL_STRATEGY = "loudest"
# Amplitude at or above this value is reported as clipping.
STT_CLIP_THRESHOLD = 0.99
STT_NORMALIZE_ENABLED = False
STT_NORMALIZE_TARGET_RMS = 0.05
STT_NORMALIZE_MAX_GAIN = 4.0
STT_NORMALIZE_PEAK_CEILING = 0.95
STT_NORMALIZE_MIN_RMS = 0.01
STT_SAVE_AUDIO = False
STT_CONFIRM_ALL = False
WAKE_MODE_ENABLED = False
WAKE_WORD_THRESHOLD = 0.5
WAKE_POST_TTS_COOLDOWN = 1.0
WAKE_AUDIO_BUFFER_FRAMES = 24
WAKE_DIAGNOSTICS = False
USER_AGENT = "Jarvis/1.0 (personal assistant)"
ALLOWED_APPS = {"notepad": "notepad.exe", "calculator": "calc.exe", "browser": "https://www.google.com"}
ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = ROOT / "logs" / "jarvis.log"
CONFIG_FILE = ROOT / "config.json"
ENV_FILE = ROOT / ".env"
TASK_DB_PATH = ROOT / "workspace" / "tasks.sqlite3"
LOGGER = logging.getLogger("jarvis")


def _valid_app_target(value: Any) -> bool:
    """Return whether an allowlisted target is a safe name or web URL."""
    if not isinstance(value, str) or not value:
        return False
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"}:
        return bool(parsed.netloc)
    return "/" not in value and "\\" not in value


def _valid_allowed_apps(value: Any) -> dict[str, str]:
    """Keep only safe application targets from configuration."""
    if not isinstance(value, dict):
        LOGGER.warning("Ignoring ALLOWED_APPS override because it is not an object")
        return ALLOWED_APPS
    valid: dict[str, str] = {}
    for name, target in value.items():
        if isinstance(name, str) and name and "/" not in name and "\\" not in name and _valid_app_target(target):
            valid[name] = target
        else:
            LOGGER.warning("Ignoring invalid ALLOWED_APPS entry: %r", name)
    return valid


def _load_dotenv() -> None:
    """Load simple KEY=VALUE entries from the project .env file."""
    if not ENV_FILE.exists():
        return
    try:
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    except OSError:
        return


def gemini_api_key() -> str | None:
    """Return the Gemini key from the environment without logging it."""
    return os.environ.get("GEMINI_API_KEY")

def load_config() -> None:
    """Load known settings from config.json if it exists."""
    global MODEL, MAX_MESSAGES, MAX_TOOL_ROUNDS, MAX_PLANNED_TASKS, MAX_SEARCH_CALLS, MAX_RESULTS_PER_TASK, MAX_PLAN_REPAIR_ATTEMPTS, TIMEOUT, MAX_TOOL_CHARS, DEBUG, USER_AGENT, ALLOWED_APPS
    try:
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8")) if CONFIG_FILE.exists() else {}
        for name in ("MODEL", "LLM_PROVIDER", "LLM_FALLBACK_PROVIDER", "GEMINI_MODEL", "ROUTING_MODE", "ROUTING_GEMINI_KEYWORDS", "ROUTING_LOCAL_KEYWORDS", "ROUTING_LOCAL_MAX_CHARS", "COMMAND_MIN_SIMILARITY", "COMMON_CITIES", "MAX_MESSAGES", "MEMORY_MAX_MESSAGES", "MAX_TOOL_ROUNDS", "MAX_PLANNED_TASKS", "MAX_SEARCH_CALLS", "MAX_RESULTS_PER_TASK", "MAX_PLAN_REPAIR_ATTEMPTS", "TIMEOUT", "MAX_TOOL_CHARS", "DEBUG", "VOICE_ENABLED", "VOICE_RATE", "VOICE_VOLUME", "VOICE_ID", "VOICE_MAX_CHARS", "STT_ENABLED", "STT_MODEL_SIZE", "STT_LANGUAGE", "STT_DEVICE_INDEX", "STT_SILENCE_SECONDS", "STT_SILENCE_THRESHOLD", "STT_MAX_SECONDS", "STT_NOISE_START_MULTIPLIER", "STT_NOISE_STOP_MULTIPLIER", "STT_MIN_LOUDNESS", "STT_VAD_THRESHOLD", "STT_CHANNEL_STRATEGY", "STT_CLIP_THRESHOLD", "STT_NORMALIZE_ENABLED", "STT_NORMALIZE_TARGET_RMS", "STT_NORMALIZE_MAX_GAIN", "STT_NORMALIZE_PEAK_CEILING", "STT_NORMALIZE_MIN_RMS", "STT_SAVE_AUDIO", "STT_CONFIRM_ALL", "WAKE_MODE_ENABLED", "WAKE_WORD_THRESHOLD", "WAKE_POST_TTS_COOLDOWN", "WAKE_AUDIO_BUFFER_FRAMES", "WAKE_DIAGNOSTICS", "USER_AGENT", "ALLOWED_APPS"):
            if name in data:
                globals()[name] = _valid_allowed_apps(data[name]) if name == "ALLOWED_APPS" else data[name]
    except (OSError, ValueError):
        return

def short(value: Any) -> str:
    """Convert a value to bounded text."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text[:MAX_TOOL_CHARS] + ("..." if len(text) > MAX_TOOL_CHARS else "")

_load_dotenv()
load_config()
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
