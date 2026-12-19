# JARVIS

JARVIS is a Windows 11 terminal assistant with a hybrid AI brain. Gemini is the
preferred online provider when available and Ollama is the local fallback. Live
information comes from free services through controlled tools.

## Implemented features

- Local Ollama conversation and Gemini online conversation with Ollama fallback.
- Experimental voice input, disabled by default; type `voice mode` to start it.
  Spoken replies remain controlled by `VOICE_ENABLED`.
- Optional wake-word mode. It is disabled by default and can be enabled in
  `config.json`.
- Bounded, process-local conversation memory. Private messages are excluded from
  later Gemini requests.
- Local SQLite task management, including create, list, get, update, complete,
  and delete operations with confirmation for changes.
- SQLite daily-planner modules for schedule proposals, breaks, saving plans,
  moving planned tasks, and viewing schedule progress.
- Current date/time, web search, webpage reading, weather, air quality, news, and
  Wikipedia summaries.
- Confirmed opening of allowlisted applications and websites.
- Confirmed screenshots, privacy-safe logs, and automated offline tests.

The terminal starts in typed chat by default. Voice input is experimental and
controlled by `VOICE_INPUT_ENABLED` (default `false`); type `voice mode` to opt
in for a session. Current voice/STT experiments are parked on the
`wip-voice-stt-gate` branch. Spoken replies continue to follow `VOICE_ENABLED`.
Empty input, Ctrl+C, and EOF are handled safely. Wake-word detection is opt-in
and disabled by default. Task operations are handled by local request parsing;
task and planner functions are not part of the model's active tool registry.
Daily-planner functions exist and are tested, but are not yet routed as normal
user requests through the assistant.

Dashboard, Android, and specialized-agent features are deferred and are not
implemented.

## Run Jarvis

1. Start Ollama and make sure `llama3.2:3b` is installed.
2. Activate the virtual environment: `D:\\JARVIS\\venv\\Scripts\\Activate.ps1`.
3. Install dependencies: `python -m pip install -r requirements.txt`.
4. Start the assistant: `python jarvis.py`.

If the local model is not installed yet, run this after installing Ollama:

```powershell
ollama pull llama3.2:3b
```

Jarvis uses Ollama or Google Gemini plus free services: DuckDuckGo search,
Open-Meteo, public RSS, and Wikipedia. Type exit to quit. Opening a website
or application and taking a screenshot always asks for terminal confirmation.
Settings are in `jarvis/config.py` and can be overridden by an optional `config.json`.
Debug output is controlled by `DEBUG` there. The package is split into `jarvis/brain.py`,
`jarvis/tools/`, and `jarvis/main.py`; `jarvis.py` is the compatibility launcher.

## Architecture

`jarvis.py` launches `jarvis.main`, which passes terminal input to `jarvis.brain`.
The brain selects a provider, sends the request through the Gemini or Ollama
adapter, validates model tool calls, executes only Stage 1 tools, caches results,
and formats the final answer.

Gemini is preferred in `gemini_first` mode when configured and available. Provider
failures fall back to Ollama. `local_only` routing and private mode use Ollama only;
private history is marked so it is excluded from later Gemini requests.

The active registry in `jarvis/tools/__init__.py` contains only the ten Stage 1
tools. Task and planner modules remain available for direct testing and future
restoration but are not active model tools.

## Test

```powershell
python -m pytest -q
```

Logs are written to `logs/jarvis.log`. System actions use an allowlist and always ask for confirmation.

## Providers

Ollama is the default local provider. To use Gemini, create a free Google AI Studio
API key and put it in `.env` yourself as `GEMINI_API_KEY=...`. Never paste the key
into chat or write it into source, tests, logs, README files, or terminal commands.
JARVIS never prints the key. Set `LLM_PROVIDER`, `LLM_FALLBACK_PROVIDER`, and
`ROUTING_MODE` only through the existing configuration mechanisms.

The Gemini model is configurable as `GEMINI_MODEL`; the default is
`gemini-3.5-flash-lite`, selected because Google's current pricing lists it with
free-tier input and output pricing and the current models page recommends the
3.5 Flash-Lite family for new projects.
Free-tier requests may be used by Google to improve its products. Jarvis sends only
conversation text and tool results to the selected provider; it never sends `.env`,
local file contents, or screenshots.

## Routing and private mode

`ROUTING_MODE` can be `gemini_first`, `smart`, or `local_only` in `config.json`.
Smart mode sends casual short conversation to Ollama and live-data or reasoning
requests to Gemini. Local-only mode never selects Gemini.

The active terminal commands are `private on`, `private off`, `exit`, and `quit`.
Private mode forces Ollama, offers no web tools, and marks private history so it is
excluded from any later Gemini request.

## Cost and privacy

All APIs and external services used by this project must have a free option.
Do not enable billing, use a paid plan, or add a service requiring payment or a
credit card. Gemini is optional and limited to its free tier; Ollama and speech
recognition are local. Never put secrets in source or commit `.env`.

Conversation memory is in-process only and is not written to the SQLite task
database. Private messages are excluded from Gemini context.

## Known limitations

- Gemini requires a user-provided free-tier key and may be rate-limited.
- Ollama requires the local application and model to be installed and running.
- Live answers depend on external free services and can fail or be incomplete.
- Small local models may skip tool calls; Python fallback logic handles common
  real-time requests.
- Speech recognition may require an approved one-time download of its local
  model and Windows microphone permissions. Voice input is experimental and off
  by default; its current work is parked on `wip-voice-stt-gate`.
- Wake-word mode requires its local ONNX model assets and the `openwakeword`
  dependency; the feature remains disabled by default.
- Daily-planner operations are implemented in modules but are not yet wired into
  normal conversational request routing.

## Wake-word models

The wake-word detector expects `hey_jarvis_v0.1.onnx`, `embedding_model.onnx`,
and `melspectrogram.onnx` in `models/wakeword/`. Model files are excluded from
Git. On a fresh machine, install the project requirements and, from the project
root, run the `openwakeword` package's downloader:

```powershell
.\venv\Scripts\python.exe -c "from openwakeword.utils import download_models; download_models(model_names=['hey_jarvis'], target_directory='models/wakeword')"
```

This downloads the selected Hey JARVIS model and its supporting assets from
openWakeWord's release files; the package helper may also place TFLite and VAD
model variants in that directory. JARVIS uses the three ONNX files listed above.
