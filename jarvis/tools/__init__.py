"""Tool registry and safe dispatch."""
from __future__ import annotations
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable
from ..config import DEBUG, short
from .time_tools import get_current_datetime
from .web_tools import web_search, read_webpage
from .weather_tools import get_weather, get_air_quality
from .news_tools import get_news
from .wiki_tools import wikipedia_summary
from .system_tools import open_website, open_application, take_screenshot

LOGGER = logging.getLogger("jarvis")

@dataclass(frozen=True)
class ToolDefinition:
    """Describe a registered tool."""
    function: Callable[..., str]
    direct_answer: bool = False

TOOL_DEFINITIONS = [
    ToolDefinition(get_current_datetime, True),
    ToolDefinition(web_search),
    ToolDefinition(get_weather, True),
    ToolDefinition(get_air_quality, True),
    ToolDefinition(get_news),
    ToolDefinition(wikipedia_summary),
    ToolDefinition(read_webpage),
    ToolDefinition(open_website, True),
    ToolDefinition(open_application, True),
    ToolDefinition(take_screenshot, True),
]
TOOL_REGISTRY = {item.function.__name__: item for item in TOOL_DEFINITIONS}
TOOLS = [item.function for item in TOOL_DEFINITIONS]

DEFERRED_TOOL_NAMES = {
    "create_task",
    "list_tasks",
    "get_task",
    "update_task",
    "complete_task",
    "delete_task",
    "plan_my_day",
    "show_daily_schedule",
    "move_planned_task",
    "show_daily_progress",
}

def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """Run a known tool and return a string, never raising to the caller."""
    started = time.perf_counter()
    definition = TOOL_REGISTRY.get(name)
    if not definition:
        return f"Unknown tool requested: {name}"
    try:
        result = definition.function(**arguments)
        # Keep source links complete for the final screen-only links list.
        if name not in {"web_search", "get_news"}:
            result = short(result)
        duration = time.perf_counter() - started
        LOGGER.info("tool=%s success=true duration=%.3f", name, duration)
        if DEBUG:
            print(f"[DEBUG] tool={name} success=true duration={duration:.3f}")
        return result
    except Exception as error:
        duration = time.perf_counter() - started
        LOGGER.error("tool=%s success=false duration=%.3f error_type=%s", name, duration, type(error).__name__)
        return "Tool execution failed. Please try again."


def run_deferred_tool(name: str, arguments: dict[str, Any]) -> str:
    """Run a deferred local tool for its preserved direct feature path only."""
    if name not in DEFERRED_TOOL_NAMES:
        return f"Unknown deferred tool requested: {name}"
    try:
        if name in {"create_task", "list_tasks", "get_task", "update_task", "complete_task", "delete_task"}:
            from . import task_tools

            function = getattr(task_tools, name)
        else:
            from . import planner_tools

            function = getattr(planner_tools, name)
        return function(**arguments)
    except Exception:
        return "Deferred tool execution failed. Please try again."

def tool_key(name: str, arguments: dict[str, Any]) -> tuple[str, str]:
    """Make a stable key for per-turn deduplication."""
    return name, json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
