"""Offline registry and safety tests."""
from unittest.mock import patch
from pathlib import Path
from jarvis.tools import run_tool
import jarvis.tools as tools_registry
from jarvis.tools import ToolDefinition
from jarvis.brain import fallback
from jarvis.tools import system_tools
from jarvis.tools import weather_tools
from jarvis.tools import web_tools
from jarvis.tools import news_tools
from jarvis.tools import wiki_tools

def test_unknown_tool_is_rejected():
    """Unknown names return an error string."""
    assert "Unknown tool" in run_tool("missing", {})


def test_stage1_registry_excludes_deferred_task_and_planner_tools():
    """Task and planner tools remain importable but are not active tools."""
    stage1_tools = set(tools_registry.TOOL_REGISTRY)
    assert stage1_tools == {
        "get_current_datetime",
        "web_search",
        "read_webpage",
        "get_weather",
        "get_air_quality",
        "get_news",
        "wikipedia_summary",
        "open_website",
        "open_application",
        "take_screenshot",
    }
    for deferred_name in ("create_task", "list_tasks", "get_task", "update_task", "complete_task", "delete_task", "plan_my_day", "show_daily_schedule", "move_planned_task", "show_daily_progress"):
        assert deferred_name not in stage1_tools
        assert "Unknown tool" in run_tool(deferred_name, {})


def test_tool_success_logs_do_not_contain_arguments(caplog, capsys, monkeypatch):
    """Successful tool logs and DEBUG output contain only safe metadata."""
    secret = "private-query-https://example.test/path"
    def fake_tool(query):
        """Return a deterministic mocked result."""
        return "unchanged-result"
    monkeypatch.setitem(tools_registry.TOOL_REGISTRY, "fake_tool", ToolDefinition(fake_tool))
    with caplog.at_level("INFO", logger="jarvis"):
        result = run_tool("fake_tool", {"query": secret})
    assert result == "unchanged-result"
    assert secret not in caplog.text
    assert secret not in capsys.readouterr().out


def test_tool_failure_logs_do_not_contain_arguments_or_exception(caplog, monkeypatch):
    """Failure logs keep the exception type but not sensitive text."""
    secret = "private-query-https://example.test/path"
    error_text = "raw exception contains " + secret
    def fake_tool(query):
        """Raise a mocked sensitive exception."""
        raise RuntimeError(error_text)
    monkeypatch.setitem(tools_registry.TOOL_REGISTRY, "fake_tool", ToolDefinition(fake_tool))
    with caplog.at_level("ERROR", logger="jarvis"):
        result = run_tool("fake_tool", {"query": secret})
    assert result == "Tool execution failed. Please try again."
    assert secret not in caplog.text
    assert error_text not in caplog.text
    assert "error_type=RuntimeError" in caplog.text


def test_web_search_error_is_sanitized():
    """Web-search failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(web_tools, "DDGS", side_effect=RuntimeError(secret)):
        result = web_tools.web_search("query")
    assert result == "Web search failed. Please try again."
    assert secret not in result


def test_webpage_error_is_sanitized():
    """Webpage failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(web_tools.requests, "get", side_effect=RuntimeError(secret)):
        result = web_tools.read_webpage("https://example.com")
    assert result == "Could not read the webpage. Please try again."
    assert secret not in result


def test_news_error_is_sanitized():
    """News failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(news_tools.requests, "get", side_effect=RuntimeError(secret)):
        result = news_tools.get_news("topic")
    assert result == "News retrieval failed. Please try again."
    assert secret not in result


def test_weather_and_air_quality_errors_are_sanitized():
    """Weather failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(weather_tools, "_json", side_effect=RuntimeError(secret)):
        weather = weather_tools.get_weather("Jaipur")
    with patch.object(weather_tools, "_json", side_effect=RuntimeError(secret)):
        air_quality = weather_tools.get_air_quality("Jaipur")
    assert weather == "Weather lookup failed. Please try again."
    assert air_quality == "Air quality lookup failed. Please try again."
    assert secret not in weather + air_quality


def test_wikipedia_error_is_sanitized():
    """Wikipedia failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(wiki_tools.requests, "get", side_effect=RuntimeError(secret)):
        result = wiki_tools.wikipedia_summary("topic")
    assert result == "Wikipedia lookup failed. Please try again."
    assert secret not in result


def test_system_action_errors_are_sanitized():
    """System-action failures do not expose exception details."""
    secret = "secret https://internal.example/private C:\\Users\\person"
    with patch.object(system_tools, "confirm_action", return_value=True), patch.object(system_tools.webbrowser, "open", side_effect=RuntimeError(secret)):
        website = system_tools.open_website("https://example.com")
    with patch.object(system_tools, "confirm_action", return_value=True), patch.object(system_tools.os, "startfile", side_effect=RuntimeError(secret)):
        application = system_tools.open_application("notepad")
    with patch.object(system_tools, "confirm_action", return_value=True), patch("PIL.ImageGrab.grab", side_effect=RuntimeError(secret)):
        screenshot = system_tools.take_screenshot()
    assert website == "Could not open the website."
    assert application == "Could not open the application."
    assert screenshot == "Screenshot capture failed. Please try again."
    assert secret not in website + application + screenshot


def test_tool_return_value_is_unchanged_with_safe_logging(monkeypatch):
    """Removing sensitive logs does not alter successful tool results."""
    def fake_tool(value):
        """Return the supplied test value."""
        return value
    monkeypatch.setitem(tools_registry.TOOL_REGISTRY, "fake_tool", ToolDefinition(fake_tool))
    assert run_tool("fake_tool", {"value": "expected-result"}) == "expected-result"

def test_fallback_punctuation_and_integer():
    """Fallback strips punctuation and uses integer max_items."""
    name, args = fallback("latest news about India?")
    assert name == "get_news" and args["topic"] == "india" and isinstance(args["max_items"], int)

def test_system_actions_use_shared_confirmation():
    """Every system action refuses a denied confirmation."""
    with patch.object(system_tools, "confirm_action", return_value=False) as confirm:
        assert "declined" in system_tools.open_website("https://example.com")
        assert "declined" in system_tools.open_application("notepad")
        assert "declined" in system_tools.take_screenshot()
        assert confirm.call_count == 3

def test_bad_input_returns_string():
    """Bad tool input does not escape as an exception."""
    assert isinstance(run_tool("web_search", {"query":"x", "max_results":"bad"}), str)
    assert isinstance(run_tool("read_webpage", {"url":"file:///bad"}), str)

def test_screenshot_path_is_inside_workspace(tmp_path):
    """Screenshots use the project workspace screenshots folder."""
    with patch.object(system_tools, "ROOT", tmp_path), patch.object(system_tools, "confirm_action", return_value=True), patch("PIL.ImageGrab.grab") as grab:
        grab.return_value.save = lambda path: None
        result = system_tools.take_screenshot()
    saved_path = Path(result.removeprefix("Screenshot saved to ").removesuffix("."))
    assert saved_path.parent == tmp_path / "workspace" / "screenshots"
    assert saved_path.name.startswith("screenshot_") and saved_path.suffix == ".png"

def test_website_prompt_cleans_newline_and_shows_domain():
    """Website confirmation text is clean and domain-focused."""
    with patch.object(system_tools, "confirm_action", return_value=False) as confirm:
        system_tools.open_website("https://example.com/hello\nmalicious")
    prompt = confirm.call_args.args[0]
    assert "example.com" in prompt and "\n" not in prompt

def test_unsafe_website_urls_are_rejected():
    """Javascript and file URLs are rejected before confirmation."""
    with patch.object(system_tools, "confirm_action") as confirm:
        assert "allowed" in system_tools.open_website("javascript:alert(1)")
        assert "allowed" in system_tools.open_website("file:///tmp/test")
        confirm.assert_not_called()

def test_unallowlisted_app_is_rejected():
    """Applications outside the allowlist cannot open."""
    with patch.object(system_tools, "confirm_action") as confirm:
        assert "not allowlisted" in system_tools.open_application("powershell")
        confirm.assert_not_called()

def test_declined_actions_do_not_open_or_save():
    """Denied confirmations prevent all system side effects."""
    with patch.object(system_tools, "confirm_action", return_value=False), patch.object(system_tools.webbrowser, "open") as browser_open, patch.object(system_tools.os, "startfile") as startfile, patch("PIL.ImageGrab.grab") as grab:
        system_tools.open_website("https://example.com")
        system_tools.open_application("notepad")
        system_tools.take_screenshot()
    browser_open.assert_not_called()
    startfile.assert_not_called()
    grab.assert_not_called()


def test_weather_typo_uses_one_clear_city_match():
    """A close typo returns a confirmation suggestion."""
    responses = [
        {},
        {"results": [{"name": "Jaipur", "country": "India", "latitude": 26.9, "longitude": 75.8}]},
        {"current": {"temperature_2m": 21.8, "apparent_temperature": 22.0, "relative_humidity_2m": 54, "wind_speed_10m": 2.6, "rain": 0, "weather_code": 0}},
    ]
    with patch.object(weather_tools, "_json", side_effect=responses):
        result = weather_tools.get_weather("jaiput")
    assert '"needs_confirmation": true' in result
    assert '"suggested_city": "Jaipur"' in result


def test_unknown_weather_city_asks_for_clarification():
    """An unclear city produces a Python clarification question."""
    with patch.object(weather_tools, "_json", side_effect=[{}, {}, {}]):
        assert weather_tools.get_weather("notarealcity") == "I couldn't find that place. Which city did you mean?"
