"""Confirmed local task tools."""
from __future__ import annotations

import json
from typing import Any

from ..task_manager import TaskManager, PRIORITIES, STATUSES
from .system_tools import confirm_action

_manager = TaskManager()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _task_summary(task: dict[str, Any], heading: str = "Task") -> str:
    lines = [
        f"{heading}:",
        f"ID: {task.get('id', 'unknown')}",
        f"Title: {task.get('title', '')}",
    ]
    description = str(task.get("description") or "").strip()
    if description:
        lines.append(f"Description: {description}")
    lines.extend([
        f"Priority: {task.get('priority', 'medium')}",
        f"Status: {task.get('status', 'pending')}",
    ])
    category = str(task.get("category") or "").strip()
    if category:
        lines.append(f"Category: {category}")
    due_date = str(task.get("due_date") or "").strip()
    lines.append(f"Due date: {due_date or 'None'}")
    return "\n".join(lines)


def _task_list_summary(tasks: list[dict[str, Any]]) -> str:
    if not tasks:
        return "No tasks found."
    lines = [f"Tasks ({len(tasks)}):"]
    for task in tasks:
        category = str(task.get("category") or "").strip()
        due_date = str(task.get("due_date") or "").strip()
        details = [
            f"ID: {task.get('id', 'unknown')}",
            f"Title: {task.get('title', '')}",
            f"Priority: {task.get('priority', 'medium')}",
            f"Status: {task.get('status', 'pending')}",
        ]
        if category:
            details.append(f"Category: {category}")
        details.append(f"Due date: {due_date or 'None'}")
        description = str(task.get("description") or "").strip()
        if description:
            details.append(f"Description: {description}")
        lines.append("  " + " | ".join(details))
    return "\n".join(lines)


def _safe_error(error: Exception) -> str:
    if isinstance(error, ValueError):
        return f"Invalid task input: {str(error)}"
    return "Task operation failed. Please try again."


def create_task(
    title: str,
    description: str = "",
    priority: str = "medium",
    status: str = "pending",
    category: str = "",
    due_date: str | None = None,
) -> str:
    try:
        if not str(title).strip():
            return "Invalid task input: title is required"
        if not confirm_action("create a new local task"):
            return "The user declined to create the task."
        task = _manager.create_task(title, description, priority, status, category, due_date)
        return _task_summary(task, "Task created")
    except Exception as error:
        return _safe_error(error)


def list_tasks(priority: str | None = None, status: str | None = None, category: str | None = None) -> str:
    try:
        tasks = _manager.list_tasks(priority=priority, status=status, category=category)
        return _task_list_summary(tasks)
    except Exception as error:
        return _safe_error(error)


def get_task(task_id: str) -> str:
    try:
        task = _manager.get_task(task_id)
        return _task_summary(task, "Task") if task is not None else "Task not found."
    except Exception as error:
        return _safe_error(error)


def update_task(
    task_id: str,
    title: str | None = None,
    description: str | None = None,
    priority: str | None = None,
    status: str | None = None,
    category: str | None = None,
    due_date: str | None = None,
) -> str:
    try:
        changes = {
            name: value
            for name, value in {
                "title": title,
                "description": description,
                "priority": priority,
                "status": status,
                "category": category,
                "due_date": due_date,
            }.items()
            if value is not None
        }
        if not str(task_id).strip():
            return "Invalid task input: task_id is required"
        if not changes:
            return "Invalid task input: at least one task field is required"
        try:
            _manager.get_task(task_id)
        except Exception:
            return "Invalid task input: invalid task_id"
        if _manager.get_task(task_id) is None:
            return "Task not found."
        if priority is not None and priority.strip().casefold() not in PRIORITIES:
            return "Invalid task input: priority must be low, medium, high, or urgent"
        if status is not None and status.strip().casefold().replace(" ", "_") not in STATUSES:
            return "Invalid task input: status must be pending, in_progress, or completed"
        if due_date is not None:
            try:
                due_date = _manager.validate_due_date(due_date)
            except ValueError as error:
                return f"Invalid task input: {str(error)}"
        if title is not None and not str(title).strip():
            return "Invalid task input: title is required"
        normalized_changes = dict(changes)
        if "priority" in normalized_changes:
            normalized_changes["priority"] = normalized_changes["priority"].strip().casefold()
        if "status" in normalized_changes:
            normalized_changes["status"] = normalized_changes["status"].strip().casefold().replace(" ", "_")
        if "due_date" in normalized_changes:
            normalized_changes["due_date"] = due_date
        if not confirm_action(f"update local task {str(task_id).strip()}"):
            return "The user declined to update the task."
        task = _manager.update_task(task_id, **normalized_changes)
        return _task_summary(task, "Task updated") if task is not None else "Task not found."
    except Exception as error:
        return _safe_error(error)


def complete_task(task_id: str) -> str:
    try:
        if not str(task_id).strip():
            return "Invalid task input: task_id is required"
        if _manager.get_task(task_id) is None:
            return "Task not found."
        if not confirm_action(f"complete local task {str(task_id).strip()}"):
            return "The user declined to complete the task."
        task = _manager.complete_task(task_id)
        return _task_summary(task, "Task completed") if task is not None else "Task not found."
    except Exception as error:
        return _safe_error(error)


def delete_task(task_id: str) -> str:
    try:
        if not str(task_id).strip():
            return "Invalid task input: task_id is required"
        if not confirm_action(f"permanently delete local task {str(task_id).strip()}"):
            return "The user declined to delete the task."
        deleted = _manager.delete_task(task_id)
        return "Task deleted." if deleted else "Task not found."
    except Exception as error:
        return _safe_error(error)
