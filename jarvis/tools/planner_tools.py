"""Local confirmed daily-planner tools."""
from __future__ import annotations

from datetime import datetime, date
from typing import Any

from ..daily_planner import (
    DailyPlanner,
    generate_daily_schedule,
)
from ..task_manager import TaskManager
from .system_tools import confirm_action

_task_manager = TaskManager()
_planner_manager = DailyPlanner()


def _safe_error(error: Exception) -> str:
    if isinstance(error, ValueError):
        return f"Invalid planner input: {str(error)}"
    return "Planner operation failed. Please try again."


def _parse_date(date_value: Any = None) -> str:
    if date_value is None:
        return datetime.now().astimezone().date().isoformat()
    if not isinstance(date_value, str):
        raise ValueError("date must be a YYYY-MM-DD string")
    text = date_value.strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("date must be a valid YYYY-MM-DD date")
    if parsed.strftime("%Y-%m-%d") != text:
        raise ValueError("date must be a valid YYYY-MM-DD date")
    return text


def _parse_time(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("time must use HH:MM")
    if isinstance(value, int):
        if 0 <= value <= 1439:
            return value
        raise ValueError("time minute must be from 0 to 1439")
    if not isinstance(value, str):
        raise ValueError("time must use HH:MM")
    text = value.strip()
    try:
        parsed = datetime.strptime(text, "%H:%M")
    except (TypeError, ValueError):
        raise ValueError("time must use 24-hour HH:MM")
    return parsed.hour * 60 + parsed.minute


def _format_time(minute: int) -> str:
    hour, remainder = divmod(int(minute), 60)
    return f"{hour:02d}:{remainder:02d}"


def _resolve_window(
    start_time: Any,
    end_time: Any,
    start_minute: Any,
    end_minute: Any,
) -> tuple[int, int]:
    start = _parse_time(start_minute) if start_minute is not None else (
        _parse_time(start_time) if start_time is not None else None
    )
    end = _parse_time(end_minute) if end_minute is not None else (
        _parse_time(end_time) if end_time is not None else None
    )
    if start is None:
        raise ValueError("start time is required")
    if end is None:
        raise ValueError("end time is required")
    if end <= start:
        raise ValueError("end time must be after start time")
    return start, end


def _normalize_breaks(breaks: Any) -> list[dict[str, Any]]:
    if breaks is None:
        return []
    if not isinstance(breaks, (list, tuple)):
        raise ValueError("breaks must be a list")
    normalized: list[dict[str, Any]] = []
    for index, break_item in enumerate(breaks, 1):
        if isinstance(break_item, dict):
            raw_start = break_item.get("start_minute", break_item.get("start"))
            raw_end = break_item.get("end_minute", break_item.get("end"))
            label = break_item.get("label", f"Break {index}")
        elif isinstance(break_item, (list, tuple)) and len(break_item) >= 2:
            raw_start = break_item[0]
            raw_end = break_item[1]
            label = break_item[2] if len(break_item) >= 3 else f"Break {index}"
        else:
            raise ValueError("break must contain a start and end time")
        normalized.append({
            "start_minute": _parse_time(raw_start),
            "end_minute": _parse_time(raw_end),
            "label": str(label),
        })
    return normalized


def _normalize_duration_overrides(overrides: Any) -> dict[str, int]:
    if overrides is None:
        return {}
    if not isinstance(overrides, dict):
        raise ValueError("duration_overrides must be a mapping")
    normalized: dict[str, int] = {}
    for task_id, duration in overrides.items():
        if isinstance(duration, bool):
            raise ValueError("duration override must be a positive integer")
        try:
            clean_duration = int(duration)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("duration override must be a positive integer")
        if isinstance(duration, float) or clean_duration <= 0:
            raise ValueError("duration override must be a positive integer")
        clean_id = str(task_id).strip().casefold()
        if not clean_id:
            raise ValueError("duration override task ID is required")
        normalized[clean_id] = clean_duration
    return normalized


def _task_title(task_id: str) -> str:
    task = _task_manager.get_task(task_id)
    if task is None:
        return "Unknown task"
    return str(task.get("title") or "Untitled")


def _eligible_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for status in ("pending", "in_progress"):
        for task in _task_manager.list_tasks(status=status):
            task_id = str(task.get("id") or "").strip().casefold()
            if task_id and task_id not in seen:
                seen.add(task_id)
                tasks.append(task)
    return tasks


def _preview(proposal: Any) -> str:
    data = proposal.to_dict()
    lines = [
        f"Daily plan preview for {data['plan_date']}:",
        f"Window: {_format_time(data['start_minute'])}-{_format_time(data['end_minute'])}",
        f"Available: {data['total_available_minutes']} minutes",
    ]
    if data["scheduled"]:
        lines.append("Scheduled:")
        for block in data["scheduled"]:
            estimate = " (estimated)" if block["duration_is_estimate"] else ""
            title = _task_title(block["task_id"])
            lines.append(
                f"- {_format_time(block['start_minute'])}-{_format_time(block['end_minute'])} "
                f"{title}{estimate}"
            )
    else:
        lines.append("Scheduled: none")
    if data["preserved_completed_blocks"]:
        lines.append("Preserved completed blocks:")
        for block in data["preserved_completed_blocks"]:
            title = _task_title(block["task_id"])
            lines.append(
                f"- {_format_time(block['start_minute'])}-{_format_time(block['end_minute'])} "
                f"{title}"
            )
    if data["unscheduled"]:
        lines.append("Unscheduled:")
        for task in data["unscheduled"]:
            estimate = " (estimated)" if task["duration_is_estimate"] else ""
            title = _task_title(task["task_id"])
            lines.append(
                f"- {title}: {task['reason']} "
                f"{task['duration_min']} minutes{estimate}"
            )
    lines.append(
        f"Scheduled minutes: {data['total_scheduled_minutes']}; "
        f"Free minutes: {data['remaining_free_minutes']}."
    )
    return "\n".join(lines)


def plan_my_day(
    date: str | None = None,
    plan_date: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    start_minute: int | None = None,
    end_minute: int | None = None,
    breaks: list[Any] | None = None,
    duration_overrides: dict[str, int] | None = None,
) -> str:
    """Preview and, with confirmation, save a proposed daily plan."""
    try:
        clean_date = _parse_date(plan_date if plan_date is not None else date)
        start, end = _resolve_window(start_time, end_time, start_minute, end_minute)
        clean_breaks = _normalize_breaks(breaks)
        clean_overrides = _normalize_duration_overrides(duration_overrides)

        existing = _planner_manager.get_plan(clean_date)
        existing_items = _planner_manager.list_plan_items(clean_date) if existing else []
        existing_breaks = _planner_manager.list_breaks(clean_date) if existing else []
        completed = _planner_manager.get_completed_blocks(clean_date) if existing else []

        all_breaks = list(existing_breaks)
        all_breaks.extend(clean_breaks)
        proposal = generate_daily_schedule(
            clean_date,
            start,
            end,
            _eligible_tasks(),
            duration_overrides=clean_overrides,
            breaks=all_breaks,
            completed_blocks=completed,
            existing_items=existing_items,
        )
        preview = _preview(proposal)
        action = (
            "replace the existing daily plan"
            if existing is not None
            else "save the daily plan"
        )
        if not confirm_action(action):
            return "The user declined to save the plan.\n\n" + preview
        _planner_manager.replace_plan_transaction(
            proposal,
            breaks=all_breaks,
        )
        return "Daily plan saved.\n\n" + preview
    except Exception as error:
        return _safe_error(error)


def _merge_minutes(periods: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(periods):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
    return merged


def show_daily_schedule(
    date: str | None = None,
    plan_date: str | None = None,
) -> str:
    """Display a stored plan and free time without provider calls."""
    try:
        clean_date = _parse_date(plan_date if plan_date is not None else date)
        plan = _planner_manager.get_plan(clean_date)
        if plan is None:
            return f"No daily plan found for {clean_date}."
        items = _planner_manager.list_plan_items(clean_date)
        breaks = _planner_manager.list_breaks(clean_date)

        lines = [
            f"Daily schedule for {clean_date}:",
            f"Window: {_format_time(plan['start_minute'])}-{_format_time(plan['end_minute'])}",
        ]
        occupied: list[tuple[int, int]] = []
        status_counts = {
            "scheduled": 0,
            "completed": 0,
            "unfinished": 0,
            "unscheduled": 0,
        }
        for item in items:
            status = str(item["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
            title = _task_title(item["task_id"])
            if status == "unscheduled":
                lines.append(f"- Unscheduled: {title}")
            else:
                start = item.get("start_minute")
                end = item.get("end_minute")
                if start is not None and end is not None:
                    estimate = (
                        " (estimated)"
                        if item["duration_is_estimate"] == 1
                        else ""
                    )
                    lines.append(
                        f"- {_format_time(start)}-{_format_time(end)} "
                        f"{title} [{status}{estimate}]"
                    )
                    occupied.append((int(start), int(end)))
        for break_item in breaks:
            lines.append(
                f"- {_format_time(break_item['start_minute'])}-"
                f"{_format_time(break_item['end_minute'])} "
                f"{break_item['label'] or 'Break'} [break]"
            )
            occupied.append((
                int(break_item["start_minute"]),
                int(break_item["end_minute"]),
            ))

        occupied_minutes = sum(
            end - start
            for start, end in _merge_minutes(occupied)
        )
        free_minutes = max(
            0,
            int(plan["end_minute"]) - int(plan["start_minute"]) - occupied_minutes,
        )
        lines.append(f"Free time: {free_minutes} minutes")
        return "\n".join(lines)
    except Exception as error:
        return _safe_error(error)


def _resolve_task_for_move(task_id: str | None, title: str | None):
    if task_id:
        clean_id = str(task_id).strip().casefold()
        task = _task_manager.get_task(clean_id)
        if task is None:
            return None, "Task not found."
        return task, None
    if title:
        needle = str(title).strip().casefold()
        matches = [
            task
            for task in _task_manager.list_tasks()
            if needle in str(task.get("title") or "").strip().casefold()
        ]
        if not matches:
            return None, "Task not found."
        if len(matches) > 1:
            names = ", ".join(
                f"{task['id']} - {task['title']}"
                for task in matches[:10]
            )
            return None, f"Ambiguous task name. Matches: {names}"
        return matches[0], None
    return None, "Task ID or title is required."


def move_planned_task(
    date: str | None = None,
    plan_date: str | None = None,
    task_id: str | None = None,
    title: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    start_minute: int | None = None,
    end_minute: int | None = None,
) -> str:
    """Move one existing plan item after confirmation."""
    try:
        clean_date = _parse_date(plan_date if plan_date is not None else date)
        start, end = _resolve_window(start_time, end_time, start_minute, end_minute)
        plan = _planner_manager.get_plan(clean_date)
        if plan is None:
            return f"No daily plan found for {clean_date}."
        if start < plan["start_minute"] or end > plan["end_minute"]:
            return "Requested time is outside the planning window."

        task, resolution_error = _resolve_task_for_move(task_id, title)
        if resolution_error:
            return resolution_error
        clean_task_id = str(task["id"]).casefold()
        items = _planner_manager.list_plan_items(clean_date)
        item = next(
            (
                candidate
                for candidate in items
                if str(candidate["task_id"]).casefold() == clean_task_id
                and candidate["status"] in {"scheduled", "unfinished"}
            ),
            None,
        )
        if item is None:
            item = next(
                (
                    candidate
                    for candidate in items
                    if str(candidate["task_id"]).casefold() == clean_task_id
                ),
                None,
            )
        if item is None:
            return "Task is not in the daily plan."
        if item["duration_min"] != end - start:
            return (
                f"Requested range must be {item['duration_min']} minutes "
                f"to preserve the planned duration."
            )

        breaks = _planner_manager.list_breaks(clean_date)
        blockers: list[tuple[int, int]] = []
        for break_item in breaks:
            blockers.append((
                int(break_item["start_minute"]),
                int(break_item["end_minute"]),
            ))
        for candidate in items:
            if candidate["id"] == item["id"]:
                continue
            if candidate["status"] not in {"scheduled", "completed", "unfinished"}:
                continue
            if candidate.get("start_minute") is not None and candidate.get("end_minute") is not None:
                blockers.append((
                    int(candidate["start_minute"]),
                    int(candidate["end_minute"]),
                ))
        for blocked_start, blocked_end in blockers:
            if start < blocked_end and end > blocked_start:
                return "Requested time overlaps another block or break."

        if not confirm_action(
            f"move local task {clean_task_id} to "
            f"{_format_time(start)}-{_format_time(end)}"
        ):
            return "The user declined to move the task."

        before = _task_manager.get_task(clean_task_id)
        due_date_before = before["due_date"] if before else None
        updated = _planner_manager.update_plan_item(
            item["id"],
            start_minute=start,
            end_minute=end,
            status="scheduled",
            sort_order=item["sort_order"],
        )
        after = _task_manager.get_task(clean_task_id)
        due_date_after = after["due_date"] if after else None
        if due_date_before != due_date_after:
            return "Task move failed because task data changed."
        if updated is None:
            return "Task is not in the daily plan."
        return (
            f"Task moved to {_format_time(start)}-{_format_time(end)}.\n"
            f"{_task_title(clean_task_id)}"
        )
    except Exception as error:
        return _safe_error(error)


def show_daily_progress(
    date: str | None = None,
    plan_date: str | None = None,
) -> str:
    """Return read-only counts and progress for a stored plan."""
    try:
        clean_date = _parse_date(plan_date if plan_date is not None else date)
        plan = _planner_manager.get_plan(clean_date)
        if plan is None:
            return f"No daily plan found for {clean_date}."
        items = _planner_manager.list_plan_items(clean_date)
        counts = {
            "completed": 0,
            "scheduled": 0,
            "unfinished": 0,
            "unscheduled": 0,
        }
        for item in items:
            status = str(item["status"])
            counts[status] = counts.get(status, 0) + 1
        total = len(items)
        completed = counts["completed"]
        percentage = int((completed * 100 / total) + 0.5) if total else 0
        return "\n".join([
            f"Daily progress for {clean_date}:",
            f"Completed: {completed}",
            f"Remaining scheduled: {counts['scheduled']}",
            f"Unfinished: {counts['unfinished']}",
            f"Unscheduled: {counts['unscheduled']}",
            f"Progress: {percentage}% ({completed}/{total} plan items)",
        ])
    except Exception as error:
        return _safe_error(error)
