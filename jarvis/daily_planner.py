"""Local SQLite storage for daily planner data."""
from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .config import TASK_DB_PATH

PLAN_ITEM_STATUSES = {"scheduled", "unscheduled", "completed", "unfinished"}
PRIORITY_RANK = {"urgent": 4, "high": 3, "medium": 2, "low": 1}
DEFAULT_TASK_DURATION_MINUTES = 30


@dataclass(frozen=True)
class ScheduledBlock:
    task_id: str
    start_minute: int
    end_minute: int
    duration_min: int
    duration_is_estimate: bool


@dataclass(frozen=True)
class UnscheduledTask:
    task_id: str
    duration_min: int
    duration_is_estimate: bool
    reason: str


@dataclass(frozen=True)
class ScheduleProposal:
    plan_date: str
    start_minute: int
    end_minute: int
    scheduled: tuple[ScheduledBlock, ...]
    unscheduled: tuple[UnscheduledTask, ...]
    preserved_completed_blocks: tuple[dict[str, Any], ...]
    total_available_minutes: int
    total_scheduled_minutes: int
    remaining_free_minutes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_date": self.plan_date,
            "start_minute": self.start_minute,
            "end_minute": self.end_minute,
            "scheduled": [asdict(block) for block in self.scheduled],
            "unscheduled": [asdict(task) for task in self.unscheduled],
            "scheduled_task_ids": [block.task_id for block in self.scheduled],
            "unscheduled_task_ids": [task.task_id for task in self.unscheduled],
            "preserved_completed_blocks": [
                dict(block) for block in self.preserved_completed_blocks
            ],
            "completed_blocks": [
                dict(block) for block in self.preserved_completed_blocks
            ],
            "total_available_minutes": self.total_available_minutes,
            "total_scheduled_minutes": self.total_scheduled_minutes,
            "remaining_free_minutes": self.remaining_free_minutes,
        }


class DailyPlanner:
    """Manage daily-plan storage without changing task records."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else TASK_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_date TEXT NOT NULL UNIQUE,
                    start_minute INTEGER NOT NULL,
                    end_minute INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    CHECK (
                        plan_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
                        AND length(plan_date) = 10
                    ),
                    CHECK (start_minute >= 0 AND start_minute < 1440),
                    CHECK (end_minute > 0 AND end_minute <= 1440),
                    CHECK (end_minute > start_minute)
                );

                CREATE TABLE IF NOT EXISTS plan_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL,
                    task_id TEXT NOT NULL,
                    start_minute INTEGER,
                    end_minute INTEGER,
                    duration_min INTEGER NOT NULL CHECK (duration_min > 0),
                    duration_is_estimate INTEGER NOT NULL DEFAULT 0
                        CHECK (duration_is_estimate IN (0, 1)),
                    status TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0 CHECK (sort_order >= 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (plan_id) REFERENCES daily_plans(id) ON DELETE CASCADE,
                    FOREIGN KEY (task_id) REFERENCES tasks(id) ON UPDATE CASCADE ON DELETE RESTRICT,
                    CHECK (status IN ('scheduled', 'unscheduled', 'completed', 'unfinished')),
                    CHECK (
                        (
                            status IN ('scheduled', 'completed', 'unfinished')
                            AND start_minute IS NOT NULL
                            AND end_minute IS NOT NULL
                            AND start_minute >= 0
                            AND start_minute < 1440
                            AND end_minute > 0
                            AND end_minute <= 1440
                            AND end_minute > start_minute
                            AND end_minute - start_minute = duration_min
                        )
                        OR
                        (
                            status = 'unscheduled'
                            AND start_minute IS NULL
                            AND end_minute IS NULL
                        )
                    )
                );

                CREATE TABLE IF NOT EXISTS plan_breaks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id INTEGER NOT NULL,
                    start_minute INTEGER NOT NULL,
                    end_minute INTEGER NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (plan_id) REFERENCES daily_plans(id) ON DELETE CASCADE,
                    CHECK (start_minute >= 0 AND start_minute < 1440),
                    CHECK (end_minute > 0 AND end_minute <= 1440),
                    CHECK (end_minute > start_minute)
                );

                CREATE INDEX IF NOT EXISTS idx_plan_items_plan_id
                    ON plan_items(plan_id);
                CREATE INDEX IF NOT EXISTS idx_plan_items_task_id
                    ON plan_items(task_id);
                CREATE INDEX IF NOT EXISTS idx_plan_items_status
                    ON plan_items(status);
                CREATE INDEX IF NOT EXISTS idx_plan_breaks_plan_id
                    ON plan_breaks(plan_id);
                """
            )

    @staticmethod
    def validate_plan_date(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("plan_date must be a YYYY-MM-DD string")
        text = value.strip()
        try:
            parsed = datetime.strptime(text, "%Y-%m-%d")
        except (TypeError, ValueError):
            raise ValueError("plan_date must be a valid YYYY-MM-DD date")
        if parsed.strftime("%Y-%m-%d") != text:
            raise ValueError("plan_date must be a valid YYYY-MM-DD date")
        return text

    @staticmethod
    def validate_time_range(start_minute: Any, end_minute: Any) -> tuple[int, int]:
        if isinstance(start_minute, bool) or isinstance(end_minute, bool):
            raise ValueError("time values must be integers")
        try:
            start = int(start_minute)
            end = int(end_minute)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("time values must be integers")
        if isinstance(start_minute, float) or isinstance(end_minute, float):
            raise ValueError("time values must be integers")
        if start < 0 or start >= 1440:
            raise ValueError("start_minute must be from 0 to 1439")
        if end <= 0 or end > 1440:
            raise ValueError("end_minute must be from 1 to 1440")
        if end <= start:
            raise ValueError("end_minute must be after start_minute")
        return start, end

    @staticmethod
    def validate_duration(duration_min: Any) -> int:
        if isinstance(duration_min, bool):
            raise ValueError("duration_min must be a positive integer")
        try:
            duration = int(duration_min)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("duration_min must be a positive integer")
        if isinstance(duration_min, float):
            raise ValueError("duration_min must be a positive integer")
        if duration <= 0:
            raise ValueError("duration_min must be a positive integer")
        return duration

    @staticmethod
    def validate_status(status: Any) -> str:
        if not isinstance(status, str):
            raise ValueError("invalid plan-item status")
        clean_status = status.strip().casefold()
        if clean_status not in PLAN_ITEM_STATUSES:
            raise ValueError(
                "status must be scheduled, unscheduled, completed, or unfinished"
            )
        return clean_status

    def create_or_get_plan(
        self,
        plan_date: str,
        start_minute: int,
        end_minute: int,
    ) -> dict[str, Any]:
        clean_date = self.validate_plan_date(plan_date)
        clean_start, clean_end = self.validate_time_range(start_minute, end_minute)
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM daily_plans WHERE plan_date = ?",
                (clean_date,),
            ).fetchone()
            if existing is not None:
                return dict(existing)
            cursor = connection.execute(
                """
                INSERT INTO daily_plans
                (plan_date, start_minute, end_minute, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_date, clean_start, clean_end, timestamp, timestamp),
            )
            plan = connection.execute(
                "SELECT * FROM daily_plans WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return dict(plan)

    def get_plan(self, plan_date: str) -> dict[str, Any] | None:
        clean_date = self.validate_plan_date(plan_date)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM daily_plans WHERE plan_date = ?",
                (clean_date,),
            ).fetchone()
            return dict(row) if row is not None else None

    def list_plan_items(self, plan_date: str) -> list[dict[str, Any]]:
        clean_date = self.validate_plan_date(plan_date)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT pi.*
                FROM plan_items AS pi
                JOIN daily_plans AS dp ON dp.id = pi.plan_id
                WHERE dp.plan_date = ?
                ORDER BY pi.sort_order ASC, pi.start_minute ASC, pi.id ASC
                """,
                (clean_date,),
            ).fetchall()
            return [dict(row) for row in rows]

    def add_plan_item(
        self,
        plan_date: str,
        task_id: str,
        duration_min: int,
        status: str = "scheduled",
        start_minute: int | None = None,
        end_minute: int | None = None,
        duration_is_estimate: bool = False,
        sort_order: int = 0,
    ) -> dict[str, Any]:
        clean_date = self.validate_plan_date(plan_date)
        clean_duration = self.validate_duration(duration_min)
        clean_status = self.validate_status(status)
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id is required")
        clean_task_id = task_id.strip().casefold()
        if isinstance(sort_order, bool):
            raise ValueError("sort_order must be a non-negative integer")
        try:
            clean_sort_order = int(sort_order)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("sort_order must be a non-negative integer")
        if isinstance(sort_order, float) or clean_sort_order < 0:
            raise ValueError("sort_order must be a non-negative integer")
        if not isinstance(duration_is_estimate, bool):
            raise ValueError("duration_is_estimate must be a boolean")

        if clean_status == "scheduled":
            if start_minute is None or end_minute is None:
                raise ValueError("scheduled items require start_minute and end_minute")
            clean_start, clean_end = self.validate_time_range(start_minute, end_minute)
            if clean_end - clean_start != clean_duration:
                raise ValueError("scheduled duration does not match its time range")
        elif clean_status in {"completed", "unfinished"}:
            if start_minute is None or end_minute is None:
                raise ValueError(f"{clean_status} items require start_minute and end_minute")
            clean_start, clean_end = self.validate_time_range(start_minute, end_minute)
            if clean_end - clean_start != clean_duration:
                raise ValueError("scheduled duration does not match its time range")
        else:
            clean_start = None
            clean_end = None
            if clean_status == "unscheduled" and (start_minute is not None or end_minute is not None):
                raise ValueError("unscheduled items must not have scheduled times")

        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with self._connect() as connection:
            plan = connection.execute(
                "SELECT id FROM daily_plans WHERE plan_date = ?",
                (clean_date,),
            ).fetchone()
            if plan is None:
                raise ValueError("daily plan does not exist")
            task = connection.execute(
                "SELECT id FROM tasks WHERE id = ?",
                (clean_task_id,),
            ).fetchone()
            if task is None:
                task = connection.execute(
                    "SELECT id FROM tasks WHERE id LIKE ?",
                    (clean_task_id + "%",),
                ).fetchmany(2)
                if len(task) != 1:
                    raise ValueError("task_id does not identify one existing task")
                clean_task_id = task[0]["id"]

            cursor = connection.execute(
                """
                INSERT INTO plan_items
                (
                    plan_id, task_id, start_minute, end_minute, duration_min,
                    duration_is_estimate, status, sort_order, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan["id"],
                    clean_task_id,
                    clean_start,
                    clean_end,
                    clean_duration,
                    1 if duration_is_estimate else 0,
                    clean_status,
                    clean_sort_order,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                "SELECT * FROM plan_items WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return dict(row)

    def add_break(
        self,
        plan_date: str,
        start_minute: int,
        end_minute: int,
        label: str = "",
    ) -> dict[str, Any]:
        clean_date = self.validate_plan_date(plan_date)
        clean_start, clean_end = self.validate_time_range(start_minute, end_minute)
        if not isinstance(label, str):
            raise ValueError("label must be text")
        clean_label = " ".join(label.split()).strip()
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        with self._connect() as connection:
            plan = connection.execute(
                "SELECT id FROM daily_plans WHERE plan_date = ?",
                (clean_date,),
            ).fetchone()
            if plan is None:
                raise ValueError("daily plan does not exist")
            cursor = connection.execute(
                """
                INSERT INTO plan_breaks
                (plan_id, start_minute, end_minute, label, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (plan["id"], clean_start, clean_end, clean_label, timestamp),
            )
            row = connection.execute(
                "SELECT * FROM plan_breaks WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
            return dict(row)

    def list_breaks(self, plan_date: str) -> list[dict[str, Any]]:
        clean_date = self.validate_plan_date(plan_date)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT pb.*
                FROM plan_breaks AS pb
                JOIN daily_plans AS dp ON dp.id = pb.plan_id
                WHERE dp.plan_date = ?
                ORDER BY pb.start_minute ASC, pb.id ASC
                """,
                (clean_date,),
            ).fetchall()
            return [dict(row) for row in rows]

    def update_plan_item(
        self,
        plan_item_id: int,
        *,
        start_minute: int | None = None,
        end_minute: int | None = None,
        status: str | None = None,
        sort_order: int | None = None,
    ) -> dict[str, Any] | None:
        if isinstance(plan_item_id, bool):
            raise ValueError("plan_item_id must be an integer")
        try:
            clean_item_id = int(plan_item_id)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("plan_item_id must be an integer")

        with self._connect() as connection:
            current = connection.execute(
                "SELECT * FROM plan_items WHERE id = ?",
                (clean_item_id,),
            ).fetchone()
            if current is None:
                return None

            clean_status = (
                self.validate_status(status)
                if status is not None
                else current["status"]
            )
            clean_sort_order = current["sort_order"]
            if sort_order is not None:
                if isinstance(sort_order, bool):
                    raise ValueError("sort_order must be a non-negative integer")
                try:
                    clean_sort_order = int(sort_order)
                except (TypeError, ValueError, OverflowError):
                    raise ValueError("sort_order must be a non-negative integer")
                if isinstance(sort_order, float) or clean_sort_order < 0:
                    raise ValueError("sort_order must be a non-negative integer")

            if clean_status == "scheduled":
                clean_start = (
                    current["start_minute"]
                    if start_minute is None
                    else start_minute
                )
                clean_end = (
                    current["end_minute"]
                    if end_minute is None
                    else end_minute
                )
                if clean_start is None or clean_end is None:
                    raise ValueError("scheduled items require start_minute and end_minute")
                clean_start, clean_end = self.validate_time_range(clean_start, clean_end)
                if clean_end - clean_start != current["duration_min"]:
                    raise ValueError("scheduled duration does not match its time range")
            elif clean_status == "unscheduled":
                clean_start = None
                clean_end = None
            else:
                clean_start = (
                    current["start_minute"]
                    if start_minute is None
                    else start_minute
                )
                clean_end = (
                    current["end_minute"]
                    if end_minute is None
                    else end_minute
                )
                if clean_start is not None or clean_end is not None:
                    if clean_start is None or clean_end is None:
                        raise ValueError("completed or unfinished items require both time values")
                    clean_start, clean_end = self.validate_time_range(clean_start, clean_end)
                    if clean_end - clean_start != current["duration_min"]:
                        raise ValueError("scheduled duration does not match its time range")

            timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
            connection.execute(
                """
                UPDATE plan_items
                SET start_minute = ?, end_minute = ?, status = ?,
                    sort_order = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    clean_start,
                    clean_end,
                    clean_status,
                    clean_sort_order,
                    timestamp,
                    clean_item_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM plan_items WHERE id = ?",
                (clean_item_id,),
            ).fetchone()
            return dict(row)

    def get_completed_blocks(self, plan_date: str) -> list[dict[str, Any]]:
        clean_date = self.validate_plan_date(plan_date)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT pi.*
                FROM plan_items AS pi
                JOIN daily_plans AS dp ON dp.id = pi.plan_id
                WHERE dp.plan_date = ? AND pi.status = 'completed'
                ORDER BY pi.start_minute ASC, pi.sort_order ASC, pi.id ASC
                """,
                (clean_date,),
            ).fetchall()
            return [dict(row) for row in rows]

    def replace_plan_transaction(
        self,
        proposal: Any,
        breaks: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically save a proposal while preserving existing completed blocks."""
        if hasattr(proposal, "to_dict"):
            proposal_data = proposal.to_dict()
        elif isinstance(proposal, dict):
            proposal_data = dict(proposal)
        else:
            raise ValueError("proposal must be a schedule proposal")

        plan_date = self.validate_plan_date(proposal_data["plan_date"])
        if "start_minute" not in proposal_data:
            raise ValueError("proposal is missing start_minute")
        if "end_minute" not in proposal_data:
            raise ValueError("proposal is missing end_minute")
        start_minute, end_minute = self.validate_time_range(
            proposal_data["start_minute"],
            proposal_data["end_minute"],
        )
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        scheduled = proposal_data.get("scheduled", [])
        unscheduled = proposal_data.get("unscheduled", [])
        if not isinstance(scheduled, list) or not isinstance(unscheduled, list):
            raise ValueError("proposal schedule lists are invalid")

        clean_breaks: list[tuple[int, int, str]] = []
        for break_item in breaks or []:
            if isinstance(break_item, dict):
                raw_start = break_item.get("start_minute")
                raw_end = break_item.get("end_minute")
                label = break_item.get("label", "")
            elif isinstance(break_item, (list, tuple)) and len(break_item) >= 2:
                raw_start = break_item[0]
                raw_end = break_item[1]
                label = break_item[2] if len(break_item) >= 3 else ""
            else:
                raise ValueError("break must contain start_minute and end_minute")
            clean_start, clean_end = self.validate_time_range(raw_start, raw_end)
            if not isinstance(label, str):
                raise ValueError("break label must be text")
            clean_breaks.append((clean_start, clean_end, " ".join(label.split()).strip()))

        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM daily_plans WHERE plan_date = ?",
                (plan_date,),
            ).fetchone()
            if existing is None:
                cursor = connection.execute(
                    """
                    INSERT INTO daily_plans
                    (plan_date, start_minute, end_minute, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (plan_date, start_minute, end_minute, timestamp, timestamp),
                )
                plan_id = cursor.lastrowid
            else:
                plan_id = existing["id"]
                connection.execute(
                    """
                    UPDATE daily_plans
                    SET start_minute = ?, end_minute = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (start_minute, end_minute, timestamp, plan_id),
                )

            connection.execute(
                "DELETE FROM plan_items WHERE plan_id = ? AND status != 'completed'",
                (plan_id,),
            )
            connection.execute(
                "DELETE FROM plan_breaks WHERE plan_id = ?",
                (plan_id,),
            )

            sort_order = 0
            for block in scheduled:
                if not isinstance(block, dict):
                    raise ValueError("scheduled proposal items must be mappings")
                task_id = str(block.get("task_id") or "").strip().casefold()
                raw_start = block.get("start_minute")
                raw_end = block.get("end_minute")
                duration = block.get("duration_min")
                estimated = block.get("duration_is_estimate", False)
                if not isinstance(task_id, str) or not task_id:
                    raise ValueError("scheduled proposal item requires task_id")
                clean_duration = self.validate_duration(duration)
                clean_start, clean_end = self.validate_time_range(raw_start, raw_end)
                if clean_end - clean_start != clean_duration:
                    raise ValueError("scheduled duration does not match its time range")
                if not isinstance(estimated, bool):
                    raise ValueError("duration_is_estimate must be a boolean")
                task = connection.execute(
                    "SELECT id FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()
                if task is None:
                    raise ValueError("scheduled proposal contains a nonexistent task")
                connection.execute(
                    """
                    INSERT INTO plan_items
                    (
                        plan_id, task_id, start_minute, end_minute, duration_min,
                        duration_is_estimate, status, sort_order, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'scheduled', ?, ?, ?)
                    """,
                    (
                        plan_id,
                        task_id,
                        clean_start,
                        clean_end,
                        clean_duration,
                        1 if estimated else 0,
                        sort_order,
                        timestamp,
                        timestamp,
                    ),
                )
                sort_order += 1

            for block in unscheduled:
                if not isinstance(block, dict):
                    raise ValueError("unscheduled proposal items must be mappings")
                task_id = str(block.get("task_id") or "").strip().casefold()
                clean_duration = self.validate_duration(block.get("duration_min"))
                estimated = block.get("duration_is_estimate", False)
                if not isinstance(task_id, str) or not task_id:
                    raise ValueError("unscheduled proposal item requires task_id")
                if not isinstance(estimated, bool):
                    raise ValueError("duration_is_estimate must be a boolean")
                task = connection.execute(
                    "SELECT id FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()
                if task is None:
                    raise ValueError("unscheduled proposal contains a nonexistent task")
                connection.execute(
                    """
                    INSERT INTO plan_items
                    (
                        plan_id, task_id, start_minute, end_minute, duration_min,
                        duration_is_estimate, status, sort_order, created_at, updated_at
                    )
                    VALUES (?, ?, NULL, NULL, ?, ?, 'unscheduled', ?, ?, ?)
                    """,
                    (
                        plan_id,
                        task_id,
                        clean_duration,
                        1 if estimated else 0,
                        sort_order,
                        timestamp,
                        timestamp,
                    ),
                )
                sort_order += 1

            for clean_start, clean_end, label in clean_breaks:
                connection.execute(
                    """
                    INSERT INTO plan_breaks
                    (plan_id, start_minute, end_minute, label, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (plan_id, clean_start, clean_end, label, timestamp),
                )

            plan = connection.execute(
                "SELECT * FROM daily_plans WHERE id = ?",
                (plan_id,),
            ).fetchone()
            return dict(plan)


def _validate_schedule_date(plan_date: str) -> str:
    if not isinstance(plan_date, str):
        raise ValueError("plan_date must be a YYYY-MM-DD string")
    text = plan_date.strip()
    try:
        parsed = datetime.strptime(text, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("plan_date must be a valid YYYY-MM-DD date")
    if parsed.strftime("%Y-%m-%d") != text:
        raise ValueError("plan_date must be a valid YYYY-MM-DD date")
    return text


def _validate_window(start_minute: Any, end_minute: Any) -> tuple[int, int]:
    if isinstance(start_minute, bool) or isinstance(end_minute, bool):
        raise ValueError("time values must be integers")
    if isinstance(start_minute, float) or isinstance(end_minute, float):
        raise ValueError("time values must be integers")
    try:
        start = int(start_minute)
        end = int(end_minute)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("time values must be integers")
    if start < 0 or start >= 1440:
        raise ValueError("start_minute must be from 0 to 1439")
    if end <= 0 or end > 1440:
        raise ValueError("end_minute must be from 1 to 1440")
    if end <= start:
        raise ValueError("end_minute must be after start_minute")
    return start, end


def _normalize_period(
    period: Any,
    start_minute: int,
    end_minute: int,
    name: str,
) -> tuple[int, int]:
    if isinstance(period, dict):
        raw_start = period.get("start_minute")
        raw_end = period.get("end_minute")
    elif isinstance(period, (list, tuple)) and len(period) == 2:
        raw_start, raw_end = period
    else:
        raise ValueError(f"{name} must contain start_minute and end_minute")
    normalized_start, normalized_end = _validate_window(raw_start, raw_end)
    if normalized_start < start_minute or normalized_end > end_minute:
        raise ValueError(f"{name} must be inside the planning window")
    return normalized_start, normalized_end


def _merge_periods(periods: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(periods):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
    return merged


def _free_segments(
    start_minute: int,
    end_minute: int,
    blocked_periods: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    cursor = start_minute
    for blocked_start, blocked_end in _merge_periods(blocked_periods):
        if blocked_end <= cursor:
            continue
        if blocked_start >= end_minute:
            break
        if blocked_start > cursor:
            segments.append((cursor, blocked_start))
        cursor = max(cursor, blocked_end)
        if cursor >= end_minute:
            break
    if cursor < end_minute:
        segments.append((cursor, end_minute))
    return segments


def _find_segment(
    duration: int,
    segments: list[tuple[int, int]],
) -> tuple[int, int] | None:
    for start, end in segments:
        if end - start >= duration:
            return start, start + duration
    return None


def _normalize_task(task: Any) -> dict[str, Any]:
    if isinstance(task, dict):
        return dict(task)
    if hasattr(task, "keys"):
        return {key: task[key] for key in task.keys()}
    raise ValueError("tasks must be mappings")


def _task_due_rank(
    due_date: Any,
    plan_date: str,
) -> tuple[int, str]:
    if due_date in (None, ""):
        return 3, ""
    if not isinstance(due_date, str):
        raise ValueError("task due_date must be a YYYY-MM-DD string")
    text = due_date.strip()
    try:
        due = datetime.strptime(text, "%Y-%m-%d").date()
        selected = datetime.strptime(plan_date, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        raise ValueError("task due_date must be a valid YYYY-MM-DD date")
    if due.strftime("%Y-%m-%d") != text:
        raise ValueError("task due_date must be a valid YYYY-MM-DD date")
    if due < selected:
        return 0, text
    if due == selected:
        return 1, text
    return 2, text


def _rank_task(task: dict[str, Any], plan_date: str) -> tuple[Any, ...]:
    task_id = str(task.get("id") or task.get("task_id") or "").strip().casefold()
    if not task_id:
        raise ValueError("each task requires an id")
    status = str(task.get("status") or "pending").strip().casefold()
    if status == "completed":
        raise ValueError("completed tasks must not be passed as work to schedule")
    due_bucket, due_text = _task_due_rank(task.get("due_date"), plan_date)
    priority = str(task.get("priority") or "medium").strip().casefold()
    if priority not in PRIORITY_RANK:
        raise ValueError("task priority must be low, medium, high, or urgent")
    title = str(task.get("title") or "").strip().casefold()
    due_sort = due_text or "9999-12-31"
    return due_bucket, -PRIORITY_RANK[priority], due_sort, task_id, title


def generate_daily_schedule(
    plan_date: str,
    start_minute: int,
    end_minute: int,
    tasks: list[Any],
    duration_overrides: dict[str, int] | None = None,
    breaks: list[Any] | None = None,
    unavailable_periods: list[Any] | None = None,
    completed_blocks: list[Any] | None = None,
    existing_items: list[Any] | None = None,
) -> ScheduleProposal:
    """Generate a deterministic proposed schedule without database writes."""
    clean_date = _validate_schedule_date(plan_date)
    clean_start, clean_end = _validate_window(start_minute, end_minute)
    if not isinstance(tasks, list):
        raise ValueError("tasks must be a list")
    if duration_overrides is None:
        duration_overrides = {}
    if not isinstance(duration_overrides, dict):
        raise ValueError("duration_overrides must be a mapping")
    duration_overrides = {
        str(task_id).strip().casefold(): duration
        for task_id, duration in duration_overrides.items()
    }

    normalized_tasks = [_normalize_task(task) for task in tasks]
    completed: list[dict[str, Any]] = []
    completed_input = list(completed_blocks or [])
    if existing_items:
        for item in existing_items:
            normalized_item = _normalize_task(item)
            if str(normalized_item.get("status") or "").casefold() == "completed":
                completed_input.append(normalized_item)

    seen_completed_blocks: set[tuple[str, int, int]] = set()
    for block in completed_input:
        if isinstance(block, dict):
            task_id = str(block.get("task_id") or block.get("id") or "").strip()
            raw_start = block.get("start_minute")
            raw_end = block.get("end_minute")
        else:
            if isinstance(block, (list, tuple)) and len(block) == 3:
                task_id = str(block[0]).strip()
                raw_start = block[1]
                raw_end = block[2]
            else:
                raise ValueError("completed block must contain task_id, start_minute, and end_minute")
        if not task_id:
            raise ValueError("completed block requires task_id")
        block_start, block_end = _normalize_period(
            (raw_start, raw_end),
            clean_start,
            clean_end,
            "completed block",
        )
        block_key = (task_id.casefold(), block_start, block_end)
        if block_key in seen_completed_blocks:
            continue
        seen_completed_blocks.add(block_key)
        duration = block_end - block_start
        completed.append({
            "task_id": task_id,
            "start_minute": block_start,
            "end_minute": block_end,
            "duration_min": duration,
            "duration_is_estimate": False,
        })

    completed.sort(key=lambda block: (
        block["start_minute"],
        block["end_minute"],
        block["task_id"],
    ))
    completed_periods = [
        (block["start_minute"], block["end_minute"])
        for block in completed
    ]
    for index in range(1, len(completed)):
        if completed[index]["start_minute"] < completed[index - 1]["end_minute"]:
            raise ValueError("completed blocks must not overlap")

    break_periods = [
        _normalize_period(period, clean_start, clean_end, "break")
        for period in (breaks or [])
    ]
    unavailable = [
        _normalize_period(period, clean_start, clean_end, "unavailable period")
        for period in (unavailable_periods or [])
    ]

    blocked_periods = (
        break_periods
        + unavailable
        + completed_periods
    )
    free_segments = _free_segments(clean_start, clean_end, blocked_periods)

    scheduled: list[ScheduledBlock] = []
    unscheduled: list[UnscheduledTask] = []
    completed_task_ids = {block["task_id"].casefold() for block in completed}

    eligible: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()
    for task in normalized_tasks:
        task_id = str(task.get("id") or task.get("task_id") or "").strip().casefold()
        if not task_id:
            raise ValueError("each task requires an id")
        status = str(task.get("status") or "pending").strip().casefold()
        if status == "completed" or task_id in completed_task_ids:
            continue
        if status not in {"pending", "in_progress"}:
            continue
        if task_id in seen_task_ids:
            continue
        seen_task_ids.add(task_id)
        eligible.append(task)

    eligible.sort(key=lambda task: _rank_task(task, clean_date))

    for task in eligible:
        task_id = str(task.get("id") or task.get("task_id") or "").strip().casefold()
        if task_id in duration_overrides:
            duration = duration_overrides[task_id]
            estimated = False
        else:
            duration = task.get("duration_min")
            if duration in (None, ""):
                duration = DEFAULT_TASK_DURATION_MINUTES
                estimated = True
            else:
                estimated = bool(task.get("duration_is_estimate", False))
        if isinstance(duration, bool):
            raise ValueError("task duration must be a positive integer")
        if isinstance(duration, float):
            raise ValueError("task duration must be a positive integer")
        try:
            duration = int(duration)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("task duration must be a positive integer")
        if duration <= 0:
            raise ValueError("task duration must be a positive integer")

        selected = _find_segment(duration, free_segments)
        if selected is None:
            longest_free = max(
                (end - start for start, end in free_segments),
                default=0,
            )
            reason = (
                "Insufficient available time."
                if longest_free < duration
                else "No non-overlapping time available."
            )
            unscheduled.append(UnscheduledTask(
                task_id=task_id,
                duration_min=duration,
                duration_is_estimate=estimated,
                reason=reason,
            ))
            continue

        block_start, block_end = selected
        scheduled.append(ScheduledBlock(
            task_id=task_id,
            start_minute=block_start,
            end_minute=block_end,
            duration_min=duration,
            duration_is_estimate=estimated,
        ))
        free_segments = _free_segments(
            clean_start,
            clean_end,
            blocked_periods + [
                (block.start_minute, block.end_minute)
                for block in scheduled
            ],
        )

    total_available = clean_end - clean_start
    occupied = _merge_periods(
        blocked_periods
        + [
            (block.start_minute, block.end_minute)
            for block in scheduled
        ],
    )
    occupied_minutes = sum(end - start for start, end in occupied)
    remaining_free = max(0, total_available - occupied_minutes)
    total_scheduled = sum(block.duration_min for block in scheduled)

    return ScheduleProposal(
        plan_date=clean_date,
        start_minute=clean_start,
        end_minute=clean_end,
        scheduled=tuple(scheduled),
        unscheduled=tuple(unscheduled),
        preserved_completed_blocks=tuple(completed),
        total_available_minutes=total_available,
        total_scheduled_minutes=total_scheduled,
        remaining_free_minutes=remaining_free,
    )


generate_proposed_schedule = generate_daily_schedule
generate_schedule = generate_daily_schedule


class SchedulingEngine:
    """Deterministic pure scheduling API."""

    @staticmethod
    def generate(
        plan_date: str,
        start_minute: int,
        end_minute: int,
        tasks: list[Any],
        **kwargs: Any,
    ) -> ScheduleProposal:
        return generate_daily_schedule(
            plan_date,
            start_minute,
            end_minute,
            tasks,
            **kwargs,
        )
