"""Ollama loop, fallback logic, deduplication, and answer selection."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from urllib.parse import urlparse

from . import config
from .config import DEBUG, MAX_MESSAGES, MAX_TOOL_ROUNDS
from .llm import NormalizedResponse, ProviderManager
from .llm.router import choose_provider
from .memory import ConversationMemory
from .tools import TOOLS, TOOL_REGISTRY, run_deferred_tool, run_tool, tool_key

LOGGER = logging.getLogger("jarvis")
PROVIDER_MANAGER = ProviderManager()
INSTRUCTION = "Use the tool result above to answer. Do not say you lack access to real-time information."
SYSTEM_TOOLS = {"open_website", "open_application", "take_screenshot"}
WEB_TOOLS = {"web_search", "read_webpage", "get_weather", "get_air_quality", "get_news", "wikipedia_summary"}
TASK_TOOLS = {"create_task", "list_tasks", "get_task", "update_task", "complete_task", "delete_task"}
DIRECT_ANSWER_TOOLS = {"get_current_datetime", "get_weather", "get_air_quality"} | TASK_TOOLS
DECLINED = "The user declined"
PENDING_QUESTION: dict[str, Any] | None = None
PENDING_PLACE_CONFIRMATION: dict[str, Any] | None = None
PRIVATE_INTERNET_REPLY = "Private mode is on, so I can't use the internet. Type 'private off' to turn it back on."
SYSTEM_MESSAGE = "You are Jarvis. Use tools for current facts, never guess, and mention source names or URLs for web answers. Confirmation for system actions is handled entirely by the program. Never ask the user for consent, permission, or confirmation in text."


@dataclass(frozen=True)
class PlannedTask:
    """One bounded, provider-neutral research requirement."""
    task_id: str
    subject: str
    intent: str
    tool_name: str
    query: str
    required: bool = True


@dataclass(frozen=True)
class QueryPlan:
    """Validated research tasks plus the untouched original request."""
    original_request: str
    tasks: tuple[PlannedTask, ...]
    synthesis_required: bool = False


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read a field from dict or object responses."""
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _normalized(response: Any) -> NormalizedResponse:
    """Accept a provider response or the old Ollama-shaped test response."""
    if isinstance(response, NormalizedResponse):
        return response
    message = _field(response, "message", {})
    calls = []
    for call in _field(message, "tool_calls", []) or []:
        function = _field(call, "function", {})
        arguments = _field(function, "arguments", {}) or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        from .llm import ToolCall
        calls.append(ToolCall(_field(function, "name", ""), arguments))
    return NormalizedResponse(text=_field(message, "content", "") or "", tool_calls=calls)


def fallback(text: str) -> tuple[str, dict[str, Any]] | None:
    """Choose a live tool when the model skips tool calling."""
    lower = text.lower().strip().rstrip("?.")
    task_request = _task_request(text)
    if task_request:
        return task_request
    if _datetime_request(lower):
        return "get_current_datetime", {}
    match = re.search(r"(?:weather|air quality|aqi)\s+(?:in|for)\s+([a-z .'-]+)", lower)
    if match:
        city = match.group(1).strip(" ?.!\"'\t\r\n")
        return ("get_air_quality", {"city": city}) if "air quality" in lower or "aqi" in lower else ("get_weather", {"city": city})
    if "news" in lower or "latest" in lower or "current events" in lower:
        topic = re.sub(r"\b(latest|news|about|the)\b", " ", lower, flags=re.I).strip(" ?.!\"'") or "world"
        return "get_news", {"topic": topic, "max_items": 5}
    if any(x in lower for x in ("who is the current", "current prime minister", "current president", "today", "score", "price")):
        return "web_search", {"query": text, "max_results": 5}
    return None


def _datetime_request(text: str) -> bool:
    """Return whether text explicitly asks for a date, time, or day."""
    normalized = re.sub(r"\s+", " ", str(text).casefold()).strip()
    return bool(re.search(
        r"\b(?:what(?:\s+is|'s)?\s+)?(?:(?:the|today's)\s+)?"
        r"(?:current\s+)?(?:time|date|day)\b|\bdate\s+today\b",
        normalized,
    ))


def _earliest_marker(text: str, patterns: tuple[str, ...]) -> int | None:
    """Return the earliest metadata marker position in text."""
    positions = []
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            positions.append(match.start())
    return min(positions) if positions else None


def _resolve_relative_due_date(
    text: str,
    reference_date: date | None = None,
) -> tuple[str | None, re.Match[str] | None]:
    """Resolve only clear supported relative date phrases to ISO dates."""
    lower = text.casefold()
    patterns = (
        (r"\bday\s+after\s+tomorrow\b", 2),
        (r"\btomorrow\b(?!['\\w])", 1),
        (r"\btoday\b(?!['\\w])", 0),
    )
    for pattern, offset in patterns:
        match = re.search(pattern, lower)
        if match:
            base = reference_date or datetime.now().astimezone().date()
            return (base + timedelta(days=offset)).isoformat(), match
    return None, None


def _extract_task_create_fields(
    cleaned: str,
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Extract title and supported metadata from a natural task request."""
    lower = cleaned.casefold()
    arguments: dict[str, Any] = {}

    priority_match = re.search(
        r"\b(low|medium|high|urgent)\s+priority\b|\bpriority\s+(low|medium|high|urgent)\b",
        lower,
        re.I,
    )
    if priority_match:
        arguments["priority"] = priority_match.group(1) or priority_match.group(2)

    status_match = re.search(r"\bstatus\s+(pending|in_progress|completed)\b", lower, re.I)
    if status_match:
        arguments["status"] = status_match.group(1).casefold()

    due_match = re.search(r"\bdue(?:\s+date)?\s+(\d{4}-\d{2}-\d{2})\b", lower, re.I)
    if due_match:
        arguments["due_date"] = due_match.group(1)
    else:
        relative_date, relative_match = _resolve_relative_due_date(cleaned, reference_date)
        if relative_date is not None:
            arguments["due_date"] = relative_date

    description_match = re.search(
        r"\b(?:with\s+)?(?:description|details)\s*[:\-]?\s*(.+?)(?=\s+(?:category|project|due(?:\s+date)?|status|priority)\b|$)",
        cleaned,
        re.I,
    )
    if description_match:
        arguments["description"] = description_match.group(1).strip(" .")

    category_match = re.search(
        r"\b(?:category(?:\s*[:\-]\s*|\s+)|project\s*[:]\s*)(.+?)(?=\s+(?:description|details|due(?:\s+date)?|status|priority)\b|$)",
        cleaned,
        re.I,
    )
    if category_match:
        arguments["category"] = category_match.group(1).strip(" .")

    title = cleaned
    title = re.sub(
        r"^(?:remind\s+me\s+to|add|create|new)\b",
        "",
        title,
        count=1,
        flags=re.I,
    )
    title = re.sub(
        r"^\s*(?:an?\s+|the\s+)?"
        r"(?:(?:low|medium|high|urgent)\s+priority\s+)?"
        r"(?:task\b\s*)?",
        "",
        title,
        count=1,
        flags=re.I,
    )
    title = re.sub(r"^\s*(?:to|about|called|named)\s+", "", title, count=1, flags=re.I)

    if "due_date" in arguments:
        relative_date, relative_match = _resolve_relative_due_date(title, reference_date)
        if relative_match is not None:
            before = title[:relative_match.start()]
            after = title[relative_match.end():]
            before = re.sub(r"\b(?:due(?:\s+date)?|by|on|at)\s*$", "", before, flags=re.I).rstrip(" ,")
            after = re.sub(r"^\s*(?:due(?:\s+date)?|by|on|at)\b", "", after, flags=re.I).lstrip(" ,")
            title = f"{before} {after}".strip()
        elif re.search(r"\bdue(?:\s+date)?\s+\d{4}-\d{2}-\d{2}\b", title, re.I):
            title = re.sub(
                r"\s*\bdue(?:\s+date)?\s+\d{4}-\d{2}-\d{2}\b",
                "",
                title,
                flags=re.I,
            )

    marker = _earliest_marker(
        title,
        (
            r"\b(?:with\s+)?(?:description|details)\b",
            r"\b(?:category(?:\s*[:\-]|\s+\b)|project\s*[:])",
            r"\bdue(?:\s+date)?\b",
            r"\bstatus\b",
            r"\b(?:low|medium|high|urgent)\s+priority\b",
            r"\bpriority\s+(?:low|medium|high|urgent)\b",
        ),
    )
    if marker is not None:
        title = title[:marker]

    title = re.sub(r"\b(?:with|at|on)\s*$", "", title, flags=re.I)
    title = re.sub(r"\s+", " ", title).strip(" .:-")
    if title and title != "Untitled task":
        title = title[0].upper() + title[1:]
    arguments["title"] = title or "Untitled task"
    return arguments


def _task_request(
    text: str,
    reference_date: date | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Parse clear local task requests without sending task content to a provider."""
    cleaned = _clean_user_text(text)
    lower = cleaned.casefold()
    id_match = re.search(r"\b([0-9a-f]{8,12})\b", lower)

    if re.search(r"\b(list|show|view)\b.*\btasks?\b", lower) or re.search(r"\b(all|my)\s+tasks?\b", lower):
        arguments: dict[str, Any] = {}
        for name, choices in (
            ("priority", ("low", "medium", "high", "urgent")),
            ("status", ("pending", "in_progress", "completed")),
        ):
            match = re.search(rf"\b{name}\s+(low|medium|high|urgent|pending|in_progress|completed)\b", lower)
            if match and match.group(1) in choices:
                arguments[name] = match.group(1)
        category_match = re.search(r"\b(?:category|project)\s+([a-z0-9][a-z0-9 _-]*)$", lower)
        if category_match:
            arguments["category"] = category_match.group(1).strip()
        return "list_tasks", arguments
    if re.search(r"\b(delete|remove)\b.*\btask\b", lower):
        if not id_match:
            return "delete_task", {}
        return "delete_task", {"task_id": id_match.group(1)}
    if re.search(r"\b(complete|finish|mark)\b.*\btask\b", lower):
        if not id_match:
            return "complete_task", {}
        return "complete_task", {"task_id": id_match.group(1)}
    if re.search(r"\b(update|edit|change|set)\b.*\btask\b", lower):
        arguments: dict[str, Any] = {"task_id": id_match.group(1)} if id_match else {}
        if not id_match:
            return "update_task", arguments

        priority_match = re.search(
            r"\bpriority\s*(?:to|=|:)?\s*([a-z]+)\b",
            lower,
            re.I,
        )
        if priority_match:
            arguments["priority"] = priority_match.group(1).casefold()

        status_match = re.search(
            r"\bstatus\s*(?:to|=|:)?\s*([a-z][a-z _-]*?)(?=\s+(?:priority|title|name|description|details|category|project|due(?:\s+date)?|$)|$)",
            lower,
            re.I,
        )
        if status_match:
            arguments["status"] = status_match.group(1).strip().casefold().replace(" ", "_")
        as_status_match = re.search(r"\bas\s+(pending|in[_ ]progress|completed)\b", lower, re.I)
        if as_status_match:
            arguments["status"] = as_status_match.group(1).casefold().replace(" ", "_")

        title_match = re.search(
            r"\b(?:title|name)\s+to\s+(.+)$",
            cleaned,
            re.I,
        )
        if title_match:
            arguments["title"] = title_match.group(1).strip(" .")
        else:
            title_match = re.search(
                r"\b(?:title|name)\s*(?:=|:)\s*(.+)$",
                cleaned,
                re.I,
            )
            if title_match:
                arguments["title"] = title_match.group(1).strip(" .")

        description_match = re.search(
            r"\b(?:description|details)\s*(?:to|=|:)?\s*(.+?)(?=\s+(?:priority|status|title|name|category|project|due(?:\s+date)?|as)\b|$)",
            cleaned,
            re.I,
        )
        if description_match:
            arguments["description"] = description_match.group(1).strip(" .")

        category_match = re.search(
            r"\b(?:category\s+to\s+|category\s*:\s*|project\s+category\s+to\s+|project\s+category\s*:\s*)(.+)$",
            cleaned,
            re.I,
        )
        if category_match:
            arguments["category"] = category_match.group(1).strip(" .")

        due_match = re.search(
            r"\bdue(?:\s+date)?\s*(?:to|=|:)?\s*(.+?)(?=\s+(?:priority|status|title|name|description|details|category|project|as)\b|$)",
            cleaned,
            re.I,
        )
        if due_match:
            due_value = due_match.group(1).strip(" .")
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", due_value):
                arguments["due_date"] = due_value
            else:
                relative_date, relative_match = _resolve_relative_due_date(
                    due_value,
                    reference_date,
                )
                if relative_date is not None:
                    arguments["due_date"] = relative_date
                elif due_value:
                    arguments["due_date"] = due_value
        return "update_task", arguments
    if re.search(r"\b(get|open|view|show)\b.*\btask\b", lower):
        if not id_match:
            return "get_task", {}
        return "get_task", {"task_id": id_match.group(1)}
    if re.search(r"\b(create|add|new)\b.*\btask\b", lower) or re.search(r"\b(remind\s+me\s+to)\b", lower):
        return "create_task", _extract_task_create_fields(cleaned, reference_date)
    return None


def _query_key(query: str) -> str:
    """Normalize a search query for per-turn duplicate detection."""
    tokens = re.sub(r"[^a-z0-9]+", " ", str(query).casefold()).split()
    filler = {"a", "an", "are", "currently", "for", "is", "latest", "of", "please", "search", "the", "what", "who"}
    return " ".join(token for token in tokens if token not in filler)


def _safe_limit(value: Any, fallback_value: int, maximum: int) -> int:
    """Return a positive bounded integer configuration value."""
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        return fallback_value
    return max(1, min(value, maximum))


def _make_query_plan(original_request: str, candidates: list[tuple[str, str, str]], synthesis_required: bool = False) -> QueryPlan | None:
    """Validate, bound, and deduplicate deterministic planner candidates."""
    tasks: list[PlannedTask] = []
    seen: set[str] = set()
    maximum = _safe_limit(getattr(config, "MAX_PLANNED_TASKS", 4), 4, 4)
    for subject, intent, query in candidates:
        subject = " ".join(str(subject).split()).strip(" ,?.!")
        query = " ".join(str(query).split()).strip(" ,?.!")
        if not subject or not query or "web_search" not in TOOL_REGISTRY:
            continue
        key = _query_key(query)
        if not key or key in seen:
            continue
        if len(tasks) >= maximum:
            break
        seen.add(key)
        tasks.append(PlannedTask(f"task-{len(tasks) + 1}", subject, intent, "web_search", query, True))
    return QueryPlan(original_request, tuple(tasks), synthesis_required) if tasks else None


def _plan_query(text: str) -> QueryPlan | None:
    """Recognize only clear multi-part or current-fact requests."""
    cleaned = _clean_user_text(text)
    lower = cleaned.casefold()
    if not cleaned or _action_request(cleaned) or re.fullmatch(r"[\d\s+\-*/().]+", cleaned):
        return None

    research = re.search(r"\b(?:research|latest)\b.+\bimpact\b.+\b(?:on|in)\b\s+(.+)$", cleaned, re.I)
    if research and ("education" in lower or "effect" in lower or "implication" in lower):
        subject = cleaned.rstrip("?.!")
        return _make_query_plan(cleaned, [(subject, "research_synthesis", subject)], True)

    office = re.search(r"\bwho is (?:the |our )?current\s+(.+?)\s+and\s+(.+?)\s+of\s+([A-Za-z][A-Za-z -]*)$", cleaned.rstrip("?.!"), re.I)
    if office:
        first, second, country = (part.strip() for part in office.groups())
        return _make_query_plan(cleaned, [
            (first, "current_officeholder", f"Current {first} of {country}"),
            (second, "current_officeholder", f"Current {second} of {country}"),
        ])

    office_without_country = re.search(
        r"\bwho is (?:the |our )?current\s+(president|prime minister)\s+and\s+"
        r"(president|prime minister)$",
        cleaned.rstrip("?.!"),
        re.I,
    )
    if office_without_country:
        first, second = (part.strip() for part in office_without_country.groups())
        return _make_query_plan(cleaned, [
            (first, "current_officeholder", f"Current {first}"),
            (second, "current_officeholder", f"Current {second}"),
        ])

    office_after = re.search(r"\bwho is (?:the )?(.+?)\s+of\s+([A-Za-z][A-Za-z -]*)\s+currently\s+and\s+who is (?:the )?(.+?)\s+of\s+([A-Za-z][A-Za-z -]*)\s+currently$", cleaned.rstrip("?.!"), re.I)
    if office_after:
        first, first_country, second, second_country = (part.strip() for part in office_after.groups())
        if first_country.casefold() == second_country.casefold():
            return _make_query_plan(cleaned, [
                (first, "current_officeholder", f"Current {first} of {first_country}"),
                (second, "current_officeholder", f"Current {second} of {second_country}"),
            ])

    single_office = re.search(r"\bwho is (?:the )?current\s+(.+?)\s+of\s+([A-Za-z][A-Za-z -]*)$", cleaned.rstrip("?.!"), re.I)
    if single_office:
        role, country = (part.strip() for part in single_office.groups())
        return _make_query_plan(cleaned, [(role, "current_officeholder", f"Current {role} of {country}")])

    capitals = re.search(r"\bwhat (?:is|are) the capitals? of\s+(.+?)\s+and\s+(?:(?:the )?capitals?\s+of\s+)?(.+?)$", cleaned.rstrip("?.!"), re.I)
    if capitals:
        first, second = (part.strip() for part in capitals.groups())
        return _make_query_plan(cleaned, [
            (first, "capital_lookup", f"Capital of {first}"),
            (second, "capital_lookup", f"Capital of {second}"),
        ])

    comparison = re.search(r"\b(?:compare|comparison of|differences? between|explain the differences? between)\s+(.+?)\s+and\s+(.+?)$", cleaned.rstrip("?.!"), re.I)
    if not comparison:
        comparison = re.search(r"\bexplain\s+(.+?)\s+and\s+(.+?)\s+differences?$", cleaned.rstrip("?.!"), re.I)
    if comparison:
        first, second = (part.strip() for part in comparison.groups())
        return _make_query_plan(cleaned, [
            (first, "comparison", first),
            (second, "comparison", second),
        ], True)
    return None


def _failed(result: str) -> bool:
    """Identify tool errors or empty results."""
    lower = result.lower()
    return lower.startswith(("web search failed:", "web search query rejected:", "web search call limit reached:", "weather lookup failed:", "air-quality lookup failed:", "news lookup failed:", "wikipedia lookup failed:", "webpage read failed:", "tool request rejected:", "tool ")) or "no search results were found" in lower or "no news items were found" in lower or "no location was found" in lower or "i couldn't find that place" in lower or lower.startswith("nothing was found")


def _refusal(text: str) -> bool:
    """Detect a refusal after a successful tool result."""
    lower = text.lower()
    return any(x in lower for x in ("i don't have access", "i'm not aware", "i am not aware", "i cannot", "static ai", "don't have real-time", "can't access real-time", "cannot access real-time"))


def _consent_request(text: str) -> bool:
    """Detect model-written consent requests that the program must replace."""
    lower = text.lower()
    return "consent" in lower or "permission" in lower or "ask you to confirm" in lower


def _clean_user_text(text: str) -> str:
    """Trim repeated spaces and harmless trailing punctuation."""
    return re.sub(r"\s+", " ", str(text)).strip().rstrip("?.").strip()


def clear_pending() -> None:
    """Clear the pending clarification state."""
    global PENDING_QUESTION
    PENDING_QUESTION = None


def clear_place_confirmation() -> None:
    """Clear a pending place confirmation."""
    global PENDING_PLACE_CONFIRMATION
    PENDING_PLACE_CONFIRMATION = None


def _set_place_confirmation(name: str, city: str, result: str) -> None:
    """Remember a place choice and its original geocoding result."""
    global PENDING_PLACE_CONFIRMATION
    data = json.loads(result)
    PENDING_PLACE_CONFIRMATION = {"tool_name": name, "city": city, "result": result, "suggested_city": data.get("suggested_city"), "remaining": 2}


def _set_pending(name: str, argument: str) -> None:
    """Remember one missing tool argument for up to two turns."""
    global PENDING_QUESTION
    PENDING_QUESTION = {"tool_name": name, "missing_argument": argument, "remaining": 2}


def _pending_followup(text: str) -> tuple[str, dict[str, Any]] | None:
    """Consume a short pending clarification answer, if one exists."""
    global PENDING_QUESTION
    if PENDING_QUESTION is None:
        return None
    words = text.split()
    casual_words = {str(word).lower() for word in config.ROUTING_LOCAL_KEYWORDS}
    if 0 < len(words) <= 3 and text.lower() not in casual_words | {"yes", "no", "y", "n"}:
        name = str(PENDING_QUESTION["tool_name"])
        argument = str(PENDING_QUESTION["missing_argument"])
        clear_pending()
        return name, {argument: text}
    PENDING_QUESTION["remaining"] -= 1
    if PENDING_QUESTION["remaining"] <= 0:
        clear_pending()
    return None


def _action_request(text: str) -> bool:
    """Return whether the user clearly asked for a system action."""
    return bool(re.search(r"\b(open|launch|start|go to|visit|play|screenshot|take a picture of the screen)\b", text.lower()))


def _internet_request(text: str) -> bool:
    """Detect a request that needs live internet data."""
    return fallback(text) is not None and fallback(text)[0] in WEB_TOOLS


def _target_allowed(name: str, arguments: dict[str, Any], user_text: str) -> bool:
    """Require a system target to appear in the user's request."""
    lower_text = user_text.lower()
    if name == "take_screenshot":
        return True
    if name == "open_application":
        target = str(arguments.get("name", "")).strip().lower()
        return bool(target) and target in lower_text
    if name == "open_website":
        parsed = urlparse(str(arguments.get("url", "")))
        domain = parsed.netloc.lower().removeprefix("www.")
        return bool(domain) and (domain in lower_text or domain.split(".")[0] in lower_text)
    return False


def _tools_for_turn(user_text: str, private_mode: bool = False) -> list[Any]:
    """Offer only tools that match a clear request."""
    if _task_request(user_text):
        tools = [tool for tool in TOOLS if tool.__name__ in TASK_TOOLS]
    elif _action_request(user_text):
        tools = TOOLS
    elif not any(keyword in user_text.lower() for keyword in config.ROUTING_GEMINI_KEYWORDS):
        tools = []
    else:
        tools = [tool for tool in TOOLS if tool.__name__ not in SYSTEM_TOOLS]
    if private_mode:
        tools = [tool for tool in tools if tool.__name__ not in WEB_TOOLS]
    if not _datetime_request(user_text):
        tools = [tool for tool in tools if tool.__name__ != "get_current_datetime"]
    return tools


def _record(history: list[dict[str, Any]] | ConversationMemory, role: str, content: str, private_mode: bool) -> None:
    """Add a history message and mark private turns for Gemini filtering."""
    if isinstance(history, ConversationMemory):
        if role == "user":
            history.add_user(content, private_mode)
        elif role == "assistant":
            history.add_assistant(content, private_mode)
        return
    message: dict[str, Any] = {"role": role, "content": content}
    if private_mode:
        message["private"] = True
    history.append(message)


def _normalize_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """Convert known numeric tool arguments to their practical type."""
    if not isinstance(arguments, dict):
        return {}
    normalized = dict(arguments)
    for name in ("max_items", "max_results"):
        if name in normalized:
            try:
                normalized[name] = int(normalized[name])
            except (TypeError, ValueError):
                pass
    return normalized


def _simplify_query(query: str) -> str:
    """Remove punctuation and common filler from a factual query."""
    cleaned = re.sub(r"[^\w\s]", " ", query)
    cleaned = re.sub(r"\b(who is the|what is the|tell me about|current|latest|please|search for)\b", " ", cleaned, flags=re.I)
    return " ".join(cleaned.split())


def _search_with_fallback(query: str, arguments: dict[str, Any], cache: dict[tuple[str, str], str]) -> str:
    """Retry web search once, then try Wikipedia, without using model memory."""
    attempts = [query]
    simplified = _simplify_query(query)
    if simplified and simplified.lower() != query.strip().lower():
        attempts.append(simplified)
    for attempt_number, attempt in enumerate(attempts, 1):
        LOGGER.info("search_attempt=%s", attempt_number)
        search_args = dict(arguments)
        search_args["query"] = attempt
        key = tool_key("web_search", search_args)
        if key not in cache:
            cache[key] = run_tool("web_search", search_args)
        result = cache[key]
        if not _failed(result):
            return result
    LOGGER.info("search_attempt=wikipedia")
    wiki_args = {"topic": _simplify_query(query) or query}
    wiki_key = tool_key("wikipedia_summary", wiki_args)
    if wiki_key not in cache:
        cache[wiki_key] = run_tool("wikipedia_summary", wiki_args)
    wiki_result = cache[wiki_key]
    if not _failed(wiki_result):
        return wiki_result
    return "Nothing was found for that question."


def _tool_result(name: str, arguments: dict[str, Any], user_text: str, cache: dict[tuple[str, str], str]) -> str:
    """Run a requested tool with factual-search recovery when needed."""
    key = tool_key(name, arguments)
    if name == "web_search":
        return _search_with_fallback(str(arguments.get("query", user_text)), arguments, cache)
    result = cache.get(key)
    if key not in cache:
        result = run_deferred_tool(name, arguments) if name in TASK_TOOLS else run_tool(name, arguments)
        cache[key] = result
    return cache[key]


def _template(name: str, result: str, question: str = "") -> str:
    """Build a concise Python-owned answer from a tool result."""
    if name in TASK_TOOLS:
        return result
    if name in {"get_news", "web_search"}:
        return _format_linked_results(name, result)
    if name == "get_current_datetime":
        parts = result.split(", ", 2)
        if "time" in question.lower() and len(parts) == 3:
            return f"It is {parts[2]} on {parts[0]}, {parts[1]}."
        if "date" in question.lower() and len(parts) >= 2:
            return f"Today is {parts[0]}, {parts[1]}."
    if name in {"get_weather", "get_air_quality"}:
        try:
            data = json.loads(result)
            location = data.get("location", "Unknown location")
            if data.get("needs_confirmation"):
                return f"Did you mean {data.get('suggested_location', data.get('suggested_city'))}? (y/n)"
            if name == "get_weather":
                reply = (
                    f"{location}: {data.get('conditions', 'unknown')}, "
                    f"{data.get('temperature_c', 'unknown')} C "
                    f"(feels like {data.get('feels_like_c', 'unknown')} C), "
                    f"humidity {data.get('humidity_percent', 'unknown')}%, "
                    f"wind {data.get('wind_kmh', 'unknown')} km/h. Source: Open-Meteo."
                )
                return _assumption_prefix(data, reply)
            reply = (
                f"{location}: PM2.5 {data.get('pm2_5_ug_m3', 'unknown')} ug/m3, "
                f"PM10 {data.get('pm10_ug_m3', 'unknown')} ug/m3, "
                f"US AQI {data.get('us_aqi', 'unknown')}, European AQI "
                f"{data.get('european_aqi', 'unknown')}. "
                "AQI scales are Open-Meteo's US and European scales, not India's national AQI. "
                "Source: Open-Meteo."
            )
            return _assumption_prefix(data, reply)
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    if name == "open_website":
        domain = urlparse(result.removeprefix("Opened ").split(" in the default browser", 1)[0]).netloc
        return f"Done. I opened {domain or 'the website'}."
    if name == "open_application":
        return f"Done. {result}"
    if name == "take_screenshot":
        return result
    labels = {"get_news": "Here are the latest news results", "web_search": "Here are the current web-search results", "wikipedia_summary": "Here is the Wikipedia summary", "read_webpage": "Here is the webpage text"}
    return f"{labels.get(name, 'Tool result')}: {result}"


def _normalized_result_title(row: dict[str, Any]) -> str:
    """Return a stable title key for search rows without URLs."""
    title = str(row.get("headline", row.get("title", "")))
    return re.sub(r"\s+", " ", title).strip().casefold()


def _merge_web_search_results(results: list[str]) -> str:
    """Merge web-search JSON rows while preserving order and safe fallbacks."""
    merged: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for result in results:
        try:
            rows = json.loads(result)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or row.get("link") or "").strip()
            title_key = _normalized_result_title(row)
            if url:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
            elif title_key:
                if title_key in seen_titles:
                    continue
                seen_titles.add(title_key)
            else:
                row_key = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
                if row_key in seen_titles:
                    continue
                seen_titles.add(row_key)
            merged.append(row)
    if merged:
        return json.dumps(merged, ensure_ascii=False)
    return results[-1] if results else "[]"


def _successful_fallback(successful: list[tuple[str, str]], question: str) -> str:
    """Format the latest successful tool, aggregating only web searches."""
    name, result = successful[-1]
    if name == "web_search":
        result = _merge_web_search_results([item for tool, item in successful if tool == "web_search"])
        return _format_linked_results(name, result, limit=None)
    return _template(name, result, question)


def _has_search_evidence(result: str) -> bool:
    """Return whether a search result contains at least one usable row."""
    if _failed(result):
        return False
    try:
        rows = json.loads(result)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    return isinstance(rows, list) and any(isinstance(row, dict) for row in rows)


def _execute_query_plan(plan: QueryPlan, user_text: str, cache: dict[tuple[str, str], str]) -> tuple[list[tuple[str, str]], list[tuple[PlannedTask, str]], dict[str, bool], dict[str, str], int]:
    """Execute bounded planned searches and make one repair attempt if needed."""
    successful: list[tuple[str, str]] = []
    evidence: list[tuple[PlannedTask, str]] = []
    coverage = {task.task_id: False for task in plan.tasks}
    search_results: dict[str, str] = {}
    max_calls = _safe_limit(getattr(config, "MAX_SEARCH_CALLS", 6), 6, 6)
    calls_used = 0
    for task in plan.tasks:
        if calls_used >= max_calls:
            break
        arguments = {"query": task.query, "max_results": _safe_limit(getattr(config, "MAX_RESULTS_PER_TASK", 5), 5, 10)}
        result = _tool_result(task.tool_name, arguments, user_text, cache)
        calls_used += 1
        search_results[_query_key(task.query)] = result
        evidence.append((task, result))
        if _has_search_evidence(result):
            coverage[task.task_id] = True
            successful.append((task.tool_name, result))

    repairs = _safe_limit(getattr(config, "MAX_PLAN_REPAIR_ATTEMPTS", 1), 1, 1)
    for task in plan.tasks:
        if repairs <= 0 or coverage[task.task_id] or calls_used >= max_calls:
            continue
        repair_query = f"{task.query} reliable sources"
        result = _tool_result(task.tool_name, {"query": repair_query, "max_results": _safe_limit(getattr(config, "MAX_RESULTS_PER_TASK", 5), 5, 10)}, user_text, {})
        repairs -= 1
        calls_used += 1
        search_results[_query_key(repair_query)] = result
        evidence.append((task, result))
        if _has_search_evidence(result):
            coverage[task.task_id] = True
            successful.append((task.tool_name, result))
    return successful, evidence, coverage, search_results, calls_used


def _coverage_instruction(plan: QueryPlan, coverage: dict[str, bool]) -> str:
    """Tell the final model which planned requirements still lack evidence."""
    missing = [task.subject for task in plan.tasks if task.required and not coverage.get(task.task_id, False)]
    original = f"Original request: {plan.original_request}. "
    if missing:
        return original + "Required research evidence is missing for: " + ", ".join(missing) + ". Do not claim those items were verified; explicitly acknowledge the gap."
    return original + "Answer every required part of the original request using the provided evidence. Preserve distinctions between planned subjects."


def _needs_place_confirmation(result: str) -> bool:
    """Return whether a weather result asks for a place choice."""
    try:
        return bool(json.loads(result).get("needs_confirmation"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def _format_linked_results(name: str, result: str, limit: int | None = 5) -> str:
    """Format headlines or search results without inline URLs."""
    try:
        rows = json.loads(result)
    except (TypeError, ValueError, json.JSONDecodeError):
        return result
    if not isinstance(rows, list):
        return result
    lines: list[str] = []
    links: list[str] = []
    selected_rows = rows if limit is None else rows[:limit]
    for index, row in enumerate(selected_rows, 1):
        if not isinstance(row, dict):
            continue
        title = str(row.get("headline", row.get("title", "")))
        title = re.sub(r"https?://\S+", "", title).replace("\ufffd", "").strip(" .-\t\r\n")
        source = str(row.get("source", ""))
        if not source or source.lower() in {"google news", "rss"}:
            parts = [part.strip() for part in title.rsplit(" - ", 1)]
            source = parts[-1] if len(parts) == 2 else (source or "Web search")
        source = re.sub(r"https?://\S+", "", source).replace("\ufffd", "").strip(" .-\t\r\n") or "Unknown source"
        title = re.sub(rf"\s*[-–—�]\s*{re.escape(source)}\s*[�]?\s*$", "", title).strip(" .-\t\r\n")
        if source == "Web search":
            source = urlparse(str(row.get("url", ""))).netloc or source
        if title:
            lines.append(f"{index}. {title} — Source: {source}.")
        if title:
            lines[-1] = f"{index}. {title} - Source: {source}."
        link = str(row.get("link", row.get("url", ""))).strip()
        if link:
            links.append(link)
    if not lines:
        return result
    heading = "Here are the latest news headlines:" if name == "get_news" else "Here are the current web-search results:"
    if not links:
        return heading + "\n" + "\n".join(lines)
    return heading + "\n" + "\n".join(lines) + "\n\nLinks:\n" + "\n".join(f"{index}. {link}" for index, link in enumerate(links, 1))


def _assumption_prefix(data: dict[str, Any], reply: str) -> str:
    """Add a clear note when a city typo was corrected."""
    assumption = data.get("assumed_city")
    return f"I assumed you meant {assumption}. {reply}" if assumption else reply


def _report(source: str, provider: str | None = None) -> None:
    """Log and show the answer source when debugging."""
    provider_name = provider or PROVIDER_MANAGER.active_name
    model = "none" if provider_name == "none" else (config.GEMINI_MODEL if provider_name == "gemini" else config.MODEL)
    LOGGER.info("answer_source=%s provider=%s model=%s", source, provider_name, model)
    if DEBUG:
        print(f"[DEBUG] answer_source={source} provider={provider_name} model={model}")


def _finish_answer(
    history: list[dict[str, Any]] | ConversationMemory,
    reply: str,
    private_mode: bool,
    source: str,
    provider: str | None = None,
) -> str:
    """Record and report one final answer in the same way for every path."""
    _record(history, "assistant", reply, private_mode)
    _report(source, provider)
    return reply


def _select_provider(user_text: str, private_mode: bool) -> str:
    """Select the provider for one turn and apply the private-mode guard."""
    availability = PROVIDER_MANAGER.availability()
    chosen_provider = "ollama" if private_mode else choose_provider(user_text, config.ROUTING_MODE, availability)
    reason = "private mode" if private_mode else f"routing mode {config.ROUTING_MODE}"
    LOGGER.info("provider=%s mode=%s reason=%s", chosen_provider, config.ROUTING_MODE, reason)
    PROVIDER_MANAGER.set_provider(chosen_provider)
    PROVIDER_MANAGER.local_only = private_mode
    return chosen_provider


def _call(messages: list[dict[str, Any]], tools: list[Any] | None = None) -> NormalizedResponse:
    """Call the active provider with the tools allowed for this turn."""
    return PROVIDER_MANAGER.chat(messages, TOOLS if tools is None else tools)


def _place_confirmation_answer(text: str, history: list[dict[str, Any]] | ConversationMemory, private_mode: bool) -> str | None:
    """Handle y/n or a corrected city without a model call."""
    global PENDING_PLACE_CONFIRMATION
    if PENDING_PLACE_CONFIRMATION is None:
        return None
    state = PENDING_PLACE_CONFIRMATION
    lower = text.casefold()
    if lower in {"y", "yes"}:
        clear_place_confirmation()
        result = _tool_result(state["tool_name"], {"city": state["suggested_city"]}, text, {})
    elif lower in {"n", "no"}:
        clear_place_confirmation()
        result = state["result"]
    elif lower.startswith("no,"):
        clear_place_confirmation()
        result = _tool_result(state["tool_name"], {"city": text.split(",", 1)[1].strip()}, text, {})
    elif len(text.split()) <= 3:
        clear_place_confirmation()
        result = _tool_result(state["tool_name"], {"city": text}, text, {})
    else:
        state["remaining"] -= 1
        if state["remaining"] <= 0:
            clear_place_confirmation()
        return None
    if lower in {"n", "no"}:
        try:
            data = json.loads(result)
            data.pop("needs_confirmation", None)
            data.pop("suggested_city", None)
            data.pop("suggested_location", None)
            result = json.dumps(data)
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    reply = _template(state["tool_name"], result, text)
    return _finish_answer(history, reply, private_mode, "direct answer", "none")


def answer(user_text: str, history: list[dict[str, Any]] | ConversationMemory, private_mode: bool = False) -> str:
    """Answer one turn while enforcing tool and confirmation safety."""
    user_text = _clean_user_text(user_text)
    if _task_request(user_text):
        private_mode = True
    _record(history, "user", user_text, private_mode)
    if isinstance(history, ConversationMemory):
        messages = [{"role": "system", "content": SYSTEM_MESSAGE}] + history.recent_history(limit=MAX_MESSAGES)
    else:
        messages = [history[0]] + history[1:][-MAX_MESSAGES:]
    cache: dict[tuple[str, str], str] = {}
    place_reply = _place_confirmation_answer(user_text, history, private_mode)
    if place_reply is not None:
        return place_reply
    pending_call = _pending_followup(user_text)
    if user_text.lower() in {"yes", "no", "y", "n"}:
        reply = "I'm not sure what you're confirming. What would you like me to do?"
        return _finish_answer(history, reply, private_mode, "direct answer", "none")
    if pending_call:
        name, arguments = pending_call
        result = _tool_result(name, arguments, user_text, cache)
        if _failed(result):
            _set_pending(name, "city")
            reply = "I couldn't find that place. Which city did you mean?"
        elif name in {"get_weather", "get_air_quality"} and _needs_place_confirmation(result):
            _set_place_confirmation(name, str(arguments.get("city", "")), result)
            reply = _template(name, result, user_text)
        else:
            reply = _template(name, result, user_text)
        return _finish_answer(history, reply, private_mode, "direct answer", "none")
    requested = fallback(user_text)
    chosen_provider = _select_provider(user_text, private_mode)
    allowed_tools = _tools_for_turn(user_text, private_mode)
    plan = None if private_mode else _plan_query(user_text)
    execution_plan = plan if plan and (len(plan.tasks) > 1 or plan.synthesis_required) else None
    if execution_plan and "web_search" in TOOL_REGISTRY and all(tool.__name__ != "web_search" for tool in allowed_tools):
        allowed_tools.append(TOOL_REGISTRY["web_search"].function)
    system_action_used = False
    successful: list[tuple[str, str]] = []
    web_failure: str | None = None
    datetime_rejected = False
    used_tool = False
    notice_shown = False
    search_results_by_query: dict[str, str] = {}
    search_calls_used = 0
    try:
        if private_mode and requested and requested[0] in WEB_TOOLS:
            reply = PRIVATE_INTERNET_REPLY
            return _finish_answer(history, reply, private_mode, "direct answer")
        if private_mode and _internet_request(user_text):
            reply = PRIVATE_INTERNET_REPLY
            return _finish_answer(history, reply, private_mode, "direct answer", "none")
        if requested and requested[0] in DIRECT_ANSWER_TOOLS:
            name, arguments = requested
            result = _tool_result(name, arguments, user_text, cache)
            if _failed(result) and "which city" in result.lower():
                _set_pending(name, "city")
                reply = "I couldn't find that place. Which city did you mean?"
            elif name in {"get_weather", "get_air_quality"} and _needs_place_confirmation(result):
                _set_place_confirmation(name, str(arguments.get("city", "")), result)
                reply = _template(name, result, user_text)
            else:
                reply = _template(name, result, user_text) if not _failed(result) else result
            return _finish_answer(history, reply, private_mode, "direct answer", "none")
        if execution_plan:
            planned_successful, planned_evidence, coverage, search_results_by_query, search_calls_used = _execute_query_plan(execution_plan, user_text, cache)
            successful.extend(planned_successful)
            used_tool = True
            messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": task.tool_name, "arguments": {"query": task.query, "max_results": _safe_limit(getattr(config, "MAX_RESULTS_PER_TASK", 5), 5, 10)}} for task, _ in planned_evidence],
                "private": private_mode,
            })
            for task, result in planned_evidence:
                messages.append({"role": "tool", "content": result, "name": task.tool_name, "task_id": task.task_id, "private": private_mode})
            messages.append({"role": "user", "content": _coverage_instruction(execution_plan, coverage) + " " + INSTRUCTION, "private": private_mode})
            messages = [messages[0]] + messages[1:][-MAX_MESSAGES:]
        for _ in range(MAX_TOOL_ROUNDS):
            response = _normalized(_call(messages, allowed_tools))
            if response.notice and not notice_shown:
                print(response.notice)
                notice_shown = True
            if response.notice and chosen_provider == "gemini" and _action_request(user_text):
                reply = "I can't do that right now without the cloud model."
                return _finish_answer(history, reply, private_mode, "fallback", response.provider or chosen_provider)
            calls = response.tool_calls
            if not calls:
                reply = web_failure if web_failure and not successful else (response.text or "I could not produce an answer.")
                if _consent_request(reply):
                    reply = "I handle confirmations in the program. What would you like me to do?"
                if successful and _refusal(reply):
                    reply = _successful_fallback(successful, user_text)
                elif successful and successful[-1][0] == "get_news":
                    reply = _template(*successful[-1], user_text)
                if requested and (not used_tool or datetime_rejected):
                    name, arguments = requested
                    result = _tool_result(name, arguments, user_text, cache)
                    if _failed(result):
                        reply = result
                    elif TOOL_REGISTRY[name].direct_answer:
                        reply = _template(name, result, user_text)
                    else:
                        try:
                            follow = _normalized(_call(
                                [messages[0], {"role": "user", "content": user_text},
                                 {"role": "tool", "content": result},
                                 {"role": "user", "content": INSTRUCTION}],
                                allowed_tools,
                            ))
                            if follow.notice and not notice_shown:
                                print(follow.notice)
                                notice_shown = True
                            if _consent_request(follow.text):
                                reply = "I handle confirmations in the program. What would you like me to do?"
                            else:
                                reply = _template(name, result, user_text) if name in {"get_news", "web_search"} else follow.text or _template(name, result, user_text)
                        except Exception:
                            reply = _template(name, result, user_text)
                        if _refusal(reply) and not _failed(result):
                            reply = _template(name, result, user_text)
                    source = "fallback" if name not in {"get_current_datetime", "get_weather", "get_air_quality"} else "direct answer"
                    return _finish_answer(history, reply, private_mode, source)
                source = "model with tool result" if used_tool else "model only"
                return _finish_answer(history, reply, private_mode, source, response.provider or chosen_provider)

            action_names = [call.name for call in calls]
            if sum(name in SYSTEM_TOOLS for name in action_names) > 1:
                return _cancel_turn(history, "OK, cancelled.", private_mode)

            used_tool = True
            messages.append({"role": "assistant", "content": response.text, "tool_calls": [{"name": call.name, "arguments": call.arguments} for call in calls], "private": private_mode})
            for call in calls:
                name = call.name
                arguments = _normalize_arguments(call.arguments)
                if name not in TOOL_REGISTRY:
                    messages.append({"role": "tool", "content": "Tool request rejected: unknown tool.", "name": name, "private": private_mode})
                    continue
                if name == "get_current_datetime" and not _datetime_request(user_text):
                    datetime_rejected = True
                    messages.append({
                        "role": "tool",
                        "content": "Tool request rejected: explicit date or time intent is required.",
                        "name": name,
                        "private": private_mode,
                    })
                    continue
                if name == "web_search" and not str(arguments.get("query", "")).strip():
                    web_failure = "Web search query rejected: empty query."
                    messages.append({"role": "tool", "content": web_failure, "name": name, "private": private_mode})
                    continue
                if private_mode and name in WEB_TOOLS:
                    reply = PRIVATE_INTERNET_REPLY
                    return _finish_answer(history, reply, private_mode, "direct answer", "none")
                if name in {"get_weather", "get_air_quality"} and not arguments.get("city"):
                    _set_pending(name, "city")
                    reply = "Which city did you mean?"
                    return _finish_answer(history, reply, private_mode, "direct answer", "none")
                if name in SYSTEM_TOOLS:
                    if not _action_request(user_text) or not _target_allowed(name, arguments, user_text):
                        return _cancel_turn(history, "OK, cancelled.", private_mode)
                    if system_action_used:
                        return _cancel_turn(history, "OK, cancelled.", private_mode)
                    system_action_used = True
                duplicate_search = False
                if name == "web_search":
                    query = str(arguments.get("query", ""))
                    query_key = _query_key(query)
                    duplicate_search = query_key in search_results_by_query
                    if duplicate_search:
                        result = search_results_by_query[query_key]
                    elif search_calls_used >= _safe_limit(getattr(config, "MAX_SEARCH_CALLS", 6), 6, 6):
                        result = "Web search call limit reached."
                    else:
                        result = _tool_result(name, arguments, user_text, cache)
                        search_results_by_query[query_key] = result
                        search_calls_used += 1
                else:
                    result = _tool_result(name, arguments, user_text, cache)
                if result.startswith(DECLINED):
                    return _cancel_turn(history, "OK, cancelled.", private_mode)
                if name in {"get_weather", "get_air_quality"} and _failed(result) and "which city" in result.lower():
                    _set_pending(name, "city")
                    reply = "I couldn't find that place. Which city did you mean?"
                    return _finish_answer(history, reply, private_mode, "direct answer", "none")
                if name in {"get_weather", "get_air_quality"} and not _failed(result):
                    try:
                        if json.loads(result).get("needs_confirmation"):
                            _set_place_confirmation(name, str(arguments.get("city", "")), result)
                            reply = _template(name, result, user_text)
                            return _finish_answer(history, reply, private_mode, "direct answer", "none")
                    except (TypeError, ValueError, json.JSONDecodeError):
                        pass
                if name == "web_search" and _failed(result):
                    web_failure = result
                    continue
                if not _failed(result) and (not duplicate_search) and (name == "web_search" or (name, result) not in successful):
                    successful.append((name, result))
                messages.append({"role": "tool", "content": result, "name": name, "private": private_mode})
                definition = TOOL_REGISTRY.get(name)
                if definition and definition.direct_answer and not _failed(result):
                    reply = _template(name, result, user_text)
                    return _finish_answer(history, reply, private_mode, "direct answer")
            messages.append({"role": "user", "content": INSTRUCTION})
            messages = [messages[0]] + messages[1:][-MAX_MESSAGES:]

        if requested and not any(name == requested[0] for name, _ in successful):
            name, arguments = requested
            result = _tool_result(name, arguments, user_text, cache)
            if not _failed(result):
                reply = _template(name, result, user_text)
                return _finish_answer(history, reply, private_mode, "fallback")
        if successful:
            reply = _successful_fallback(successful, user_text)
            return _finish_answer(history, reply, private_mode, "model with tool result")
        if web_failure:
            return _finish_answer(history, web_failure, private_mode, "fallback")
        reply = "Nothing was found for that question." if requested and requested[0] == "web_search" else "I stopped after the maximum number of tool rounds. Please try a simpler question."
        return _finish_answer(history, reply, private_mode, "fallback")
    except Exception as error:
        if requested:
            name, arguments = requested
            result = _tool_result(name, arguments, user_text, cache)
            reply = _template(name, result, user_text) if not _failed(result) else result
            return _finish_answer(history, reply, private_mode, "fallback")
        history.pop()
        raise error


def _cancel_turn(history: list[dict[str, Any]], reply: str, private_mode: bool = False) -> str:
    """End a cancelled turn with a Python-owned response."""
    return _finish_answer(history, reply, private_mode, "direct answer")
