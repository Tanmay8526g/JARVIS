"""Local SQLite-backed task storage."""
from __future__ import annotations

import calendar
import sqlite3
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import TASK_DB_PATH

PRIORITIES = {"low", "medium", "high", "urgent"}
STATUSES = {"pending", "in_progress", "completed"}


class TaskManager:
    """Create and manage persistent tasks in an SQLite database."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else TASK_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    priority TEXT NOT NULL,
                    status TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT '',
                    due_date TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def validate_due_date(value: Any) -> str | None:
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise ValueError("due_date must be a YYYY-MM-DD string")
        text = value.strip()
        if len(text) != 10 or text[4] != "-" or text[7] != "-":
            raise ValueError("due_date must use YYYY-MM-DD")
        try:
            year = int(text[0:4])
            month = int(text[5:7])
            day = int(text[8:10])
            datetime(year, month, day)
            if month not in range(1, 13) or day not in range(1, calendar.monthrange(year, month)[1] + 1):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError("due_date is not a valid calendar date")
        return text

    @staticmethod
    def _clean_text(value: Any, name: str, required: bool = False) -> str:
        text = "" if value is None else str(value).strip()
        text = " ".join(text.split())
        if required and not text:
            raise ValueError(f"{name} is required")
        if "\x00" in text:
            raise ValueError(f"{name} contains an invalid character")
        return text

    @staticmethod
    def _validate_choice(value: Any, allowed: set[str], name: str, default: str) -> str:
        text = default if value is None or str(value).strip() == "" else str(value).strip().casefold()
        if text not in allowed:
            raise ValueError(f"{name} must be one of: {', '.join(sorted(allowed))}")
        return text

    @staticmethod
    def _validate_id(task_id: Any) -> str:
        text = "" if task_id is None else str(task_id).strip().casefold()
        if not 8 <= len(text) <= 12 or any(character not in "0123456789abcdef" for character in text):
            raise ValueError("task_id must be 8 to 12 hexadecimal characters")
        return text

    def _generate_id(self) -> str:
        with self._connect() as connection:
            while True:
                task_id = secrets.token_hex(6)[:8]
                existing = connection.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if existing is None:
                    return task_id

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def create_task(
        self,
        title: Any,
        description: Any = "",
        priority: Any = "medium",
        status: Any = "pending",
        category: Any = "",
        due_date: Any = None,
    ) -> dict[str, Any]:
        clean_title = self._clean_text(title, "title", required=True)
        clean_description = self._clean_text(description, "description")
        clean_category = self._clean_text(category, "category")
        clean_priority = self._validate_choice(priority, PRIORITIES, "priority", "medium")
        clean_status = self._validate_choice(status, STATUSES, "status", "pending")
        clean_due_date = self.validate_due_date(due_date)
        task_id = self._generate_id()
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO tasks
                (id, title, description, priority, status, category, due_date, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    clean_title,
                    clean_description,
                    clean_priority,
                    clean_status,
                    clean_category,
                    clean_due_date,
                    timestamp,
                    timestamp,
                ),
            )
        return self.get_task(task_id) or {}

    def list_tasks(
        self,
        priority: Any = None,
        status: Any = None,
        category: Any = None,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        values: list[Any] = []
        if priority not in (None, ""):
            clean_priority = self._validate_choice(priority, PRIORITIES, "priority", "medium")
            where.append("priority = ?")
            values.append(clean_priority)
        if status not in (None, ""):
            clean_status = self._validate_choice(status, STATUSES, "status", "pending")
            where.append("status = ?")
            values.append(clean_status)
        if category not in (None, ""):
            clean_category = self._clean_text(category, "category")
            if clean_category:
                where.append("category = ?")
                values.append(clean_category)

        query = "SELECT * FROM tasks"
        if where:
            query += " WHERE " + " AND ".join(where)
        query += " ORDER BY created_at DESC"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, values).fetchall()]

    def get_task(self, task_id: Any) -> dict[str, Any] | None:
        clean_id = self._validate_id(task_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?",
                (clean_id,),
            ).fetchone()
            if row is not None:
                return dict(row)
            row = connection.execute(
                "SELECT * FROM tasks WHERE id LIKE ?",
                (clean_id + "%",),
            ).fetchmany(2)
            if len(row) == 1:
                return dict(row[0])
        return None

    def update_task(self, task_id: Any, **changes: Any) -> dict[str, Any] | None:
        clean_id = self._validate_id(task_id)
        allowed = {"title", "description", "priority", "status", "category", "due_date"}
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError("unsupported task update field")
        if not changes:
            raise ValueError("at least one task field is required")

        current = self.get_task(clean_id)
        if current is None:
            return None

        values: dict[str, Any] = {}
        if "title" in changes:
            values["title"] = self._clean_text(changes["title"], "title", required=True)
        if "description" in changes:
            values["description"] = self._clean_text(changes["description"], "description")
        if "priority" in changes:
            values["priority"] = self._validate_choice(changes["priority"], PRIORITIES, "priority", "medium")
        if "status" in changes:
            values["status"] = self._validate_choice(changes["status"], STATUSES, "status", "pending")
        if "category" in changes:
            values["category"] = self._clean_text(changes["category"], "category")
        if "due_date" in changes:
            values["due_date"] = self.validate_due_date(changes["due_date"])

        if all(current.get(field) == value for field, value in values.items()):
            return current

        assignments = ", ".join(f"{field} = ?" for field in values)
        parameters = list(values.values())
        parameters.append(datetime.now().astimezone().isoformat(timespec="seconds"))
        parameters.append(current["id"])
        with self._connect() as connection:
            connection.execute(
                f"UPDATE tasks SET {assignments}, updated_at = ? WHERE id = ?",
                parameters,
            )
        return self.get_task(current["id"])

    def complete_task(self, task_id: Any) -> dict[str, Any] | None:
        return self.update_task(task_id, status="completed")

    def delete_task(self, task_id: Any) -> bool:
        clean_id = self._validate_id(task_id)
        current = self.get_task(clean_id)
        if current is None:
            return False
        with self._connect() as connection:
            connection.execute("DELETE FROM tasks WHERE id = ?", (current["id"],))
        return True
