"""Offline SQLite storage tests for the daily planner."""
from datetime import date
import sqlite3
from unittest.mock import patch

import pytest

from jarvis.task_manager import TaskManager
from jarvis.daily_planner import (
    DailyPlanner,
    PLAN_ITEM_STATUSES,
    generate_daily_schedule,
)
from jarvis.tools import planner_tools


def test_planner_tables_initialize_and_repeated_initialization_is_safe(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    TaskManager(database)
    planner = DailyPlanner(database)
    DailyPlanner(database)

    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert {"tasks", "daily_plans", "plan_items", "plan_breaks"} <= tables
    assert planner.db_path == database


def test_plan_creation_retrieval_and_persistence(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    TaskManager(database)
    planner = DailyPlanner(database)

    plan = planner.create_or_get_plan("2026-11-22", 540, 1020)
    assert plan["plan_date"] == "2026-11-22"
    assert plan["start_minute"] == 540
    assert plan["end_minute"] == 1020

    reopened = DailyPlanner(database)
    assert reopened.get_plan("2026-11-22")["id"] == plan["id"]

    same = reopened.create_or_get_plan("2026-11-22", 600, 1100)
    assert same["id"] == plan["id"]
    assert same["start_minute"] == 540


def test_scheduled_and_unscheduled_items(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    task = tasks.create_task("Review DSA")
    planner.create_or_get_plan("2026-11-22", 540, 1020)

    scheduled = planner.add_plan_item(
        "2026-11-22",
        task["id"],
        60,
        status="scheduled",
        start_minute=540,
        end_minute=600,
        duration_is_estimate=True,
        sort_order=1,
    )
    unscheduled = planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="unscheduled",
        duration_is_estimate=True,
        sort_order=2,
    )

    assert scheduled["duration_min"] == 60
    assert scheduled["duration_is_estimate"] == 1
    assert unscheduled["start_minute"] is None
    assert unscheduled["end_minute"] is None
    assert len(planner.list_plan_items("2026-11-22")) == 2


def test_break_creation_and_retrieval(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    TaskManager(database)
    planner = DailyPlanner(database)
    planner.create_or_get_plan("2026-11-22", 540, 1020)

    break_item = planner.add_break(
        "2026-11-22",
        720,
        750,
        "Lunch",
    )
    assert break_item["label"] == "Lunch"
    assert planner.list_breaks("2026-11-22") == [break_item]


def test_foreign_key_validation(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    TaskManager(database)
    planner = DailyPlanner(database)
    plan = planner.create_or_get_plan("2026-11-22", 540, 1020)

    with pytest.raises(ValueError, match="task_id"):
        planner.add_plan_item(
            "2026-11-22",
            "deadbeef",
            30,
            status="unscheduled",
        )

    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO plan_items
                (plan_id, task_id, start_minute, end_minute, duration_min,
                 duration_is_estimate, status, sort_order, created_at, updated_at)
                VALUES (?, ?, NULL, NULL, 30, 1, 'unscheduled', 0, 'now', 'now')
                """,
                (plan["id"], "deadbeef"),
            )


@pytest.mark.parametrize(
    ("plan_date", "message"),
    [
        ("2026-02-29", "valid YYYY-MM-DD"),
        ("2026-13-01", "valid YYYY-MM-DD"),
        ("22-11-2026", "valid YYYY-MM-DD"),
        ("", "valid YYYY-MM-DD"),
    ],
)
def test_invalid_plan_dates(tmp_path, plan_date, message):
    planner = DailyPlanner(tmp_path / "tasks.sqlite3")
    with pytest.raises(ValueError, match=message):
        planner.create_or_get_plan(plan_date, 540, 1020)


@pytest.mark.parametrize(
    ("start_minute", "end_minute"),
    [
        (-1, 600),
        (600, 600),
        (600, 1441),
        (700, 600),
        (True, 600),
    ],
)
def test_invalid_time_ranges(tmp_path, start_minute, end_minute):
    planner = DailyPlanner(tmp_path / "tasks.sqlite3")
    with pytest.raises(ValueError):
        planner.create_or_get_plan("2026-11-22", start_minute, end_minute)


@pytest.mark.parametrize("duration", [0, -30, True, 30.5])
def test_invalid_duration(tmp_path, duration):
    planner = DailyPlanner(tmp_path / "tasks.sqlite3")
    with pytest.raises(ValueError, match="duration_min"):
        planner.validate_duration(duration)


@pytest.mark.parametrize("status", ["", "done", "active", None])
def test_invalid_status(status):
    with pytest.raises(ValueError, match="status"):
        DailyPlanner.validate_status(status)


def test_invalid_scheduled_item_ranges(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    task = tasks.create_task("Task")
    planner.create_or_get_plan("2026-11-22", 540, 1020)

    with pytest.raises(ValueError, match="duration"):
        planner.add_plan_item(
            "2026-11-22",
            task["id"],
            30,
            status="scheduled",
            start_minute=540,
            end_minute=600,
        )
    with pytest.raises(ValueError, match="require"):
        planner.add_plan_item(
            "2026-11-22",
            task["id"],
            30,
            status="scheduled",
        )
    with pytest.raises(ValueError, match="scheduled times"):
        planner.add_plan_item(
            "2026-11-22",
            task["id"],
            30,
            status="unscheduled",
            start_minute=540,
            end_minute=570,
        )


def test_update_plan_item_status_and_schedule(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    task = tasks.create_task("Task")
    planner.create_or_get_plan("2026-11-22", 540, 1020)
    item = planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="scheduled",
        start_minute=540,
        end_minute=570,
    )

    moved = planner.update_plan_item(
        item["id"],
        start_minute=600,
        end_minute=630,
        status="scheduled",
        sort_order=4,
    )
    assert moved["start_minute"] == 600
    assert moved["end_minute"] == 630
    assert moved["sort_order"] == 4

    unscheduled = planner.update_plan_item(item["id"], status="unscheduled")
    assert unscheduled["start_minute"] is None
    assert unscheduled["end_minute"] is None

    completed = planner.update_plan_item(
        item["id"],
        start_minute=600,
        end_minute=630,
        status="completed",
    )
    assert completed["status"] == "completed"
    assert planner.get_completed_blocks("2026-11-22") == [completed]


def test_completed_blocks_retrieval(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    task = tasks.create_task("Completed task")
    planner.create_or_get_plan("2026-11-22", 540, 1020)
    item = planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="completed",
        start_minute=540,
        end_minute=570,
        duration_is_estimate=False,
    )

    assert planner.get_completed_blocks("2026-11-22") == [item]


def test_existing_task_records_remain_unchanged(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    task = tasks.create_task(
        "Keep me",
        "Private description",
        "urgent",
        "in_progress",
        "Study",
        "2026-12-31",
    )
    before = tasks.get_task(task["id"])
    planner = DailyPlanner(database)
    planner.create_or_get_plan("2026-11-22", 540, 1020)
    planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="scheduled",
        start_minute=540,
        end_minute=570,
        duration_is_estimate=True,
    )
    planner.update_plan_item(
        planner.list_plan_items("2026-11-22")[0]["id"],
        status="unfinished",
    )

    assert tasks.get_task(task["id"]) == before


def test_persistence_after_reopening_database(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    first = DailyPlanner(database)
    task = tasks.create_task("Persistent")
    first.create_or_get_plan("2026-11-22", 540, 1020)
    first.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="unscheduled",
        duration_is_estimate=True,
    )
    first.add_break("2026-11-22", 720, 750, "Break")

    reopened = DailyPlanner(database)
    assert reopened.get_plan("2026-11-22") is not None
    assert len(reopened.list_plan_items("2026-11-22")) == 1
    assert reopened.list_breaks("2026-11-22")[0]["label"] == "Break"


def test_priority_ordering():
    tasks = [
        {"id": "low00001", "title": "Low", "priority": "low", "status": "pending", "due_date": None},
        {"id": "high0001", "title": "High", "priority": "high", "status": "pending", "due_date": None},
        {"id": "urgent01", "title": "Urgent", "priority": "urgent", "status": "pending", "due_date": None},
        {"id": "medium01", "title": "Medium", "priority": "medium", "status": "pending", "due_date": None},
    ]
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        tasks,
    )
    assert [block.task_id for block in proposal.scheduled] == [
        "urgent01",
        "high0001",
    ]
    assert len(proposal.unscheduled) == 2


def test_due_date_ordering_and_overdue_is_not_discarded():
    tasks = [
        {"id": "future01", "title": "Future", "priority": "medium", "status": "pending", "due_date": "2026-11-24"},
        {"id": "today001", "title": "Today", "priority": "medium", "status": "pending", "due_date": "2026-11-22"},
        {"id": "overdue1", "title": "Overdue", "priority": "low", "status": "in_progress", "due_date": "2026-11-20"},
        {"id": "none0001", "title": "None", "priority": "urgent", "status": "pending", "due_date": None},
    ]
    proposal = generate_daily_schedule("2026-11-22", 540, 660, tasks)
    assert [block.task_id for block in proposal.scheduled] == [
        "overdue1",
        "today001",
        "future01",
        "none0001",
    ]


def test_equal_priority_uses_task_id_tie_break():
    tasks = [
        {"id": "b0000001", "title": "Beta", "priority": "medium", "status": "pending", "due_date": None},
        {"id": "a0000001", "title": "Alpha", "priority": "medium", "status": "pending", "due_date": None},
    ]
    proposal = generate_daily_schedule("2026-11-22", 540, 600, tasks)
    assert [block.task_id for block in proposal.scheduled] == [
        "a0000001",
        "b0000001",
    ]


def test_default_and_explicit_durations():
    tasks = [
        {"id": "default1", "title": "Default", "priority": "medium", "status": "pending", "due_date": None},
    ]
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        tasks,
        duration_overrides={"default1": 45},
    )
    assert proposal.scheduled[0].duration_min == 45
    assert proposal.scheduled[0].duration_is_estimate is False

    defaulted = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        [
            {"id": "default1", "title": "Default", "priority": "medium", "status": "pending", "due_date": None},
        ],
    )
    assert defaulted.scheduled[0].duration_min == 30
    assert defaulted.scheduled[0].duration_is_estimate is True


def test_breaks_and_unavailable_periods_split_free_segments():
    tasks = [
        {"id": "task0001", "title": "Task", "priority": "high", "status": "pending", "due_date": None},
    ]
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        660,
        tasks,
        duration_overrides={"task0001": 30},
        breaks=[{"start_minute": 570, "end_minute": 600, "label": "Break"}],
        unavailable_periods=[(600, 630)],
    )
    assert proposal.scheduled[0].start_minute == 540
    assert proposal.scheduled[0].end_minute == 570


def test_insufficient_time_keeps_task_unscheduled():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        [
            {"id": "big00001", "title": "Big", "priority": "urgent", "status": "pending", "due_date": None},
        ],
        duration_overrides={"big00001": 90},
    )
    assert proposal.scheduled == ()
    assert proposal.unscheduled[0].task_id == "big00001"
    assert "Insufficient available time" in proposal.unscheduled[0].reason


def test_completed_blocks_are_preserved_and_not_overwritten():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        660,
        [
            {"id": "new00001", "title": "New", "priority": "high", "status": "pending", "due_date": None},
        ],
        duration_overrides={"new00001": 30},
        completed_blocks=[
            {"task_id": "done0001", "start_minute": 540, "end_minute": 570, "status": "completed"},
        ],
    )
    assert proposal.preserved_completed_blocks[0]["task_id"] == "done0001"
    assert proposal.scheduled[0].start_minute == 570
    assert not (
        proposal.scheduled[0].start_minute < 570
        and proposal.scheduled[0].end_minute > 540
    )


def test_existing_completed_task_is_excluded_and_preserved():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        [
            {"id": "done0001", "title": "Already done", "priority": "high", "status": "pending", "due_date": None},
        ],
        completed_blocks=[
            {"task_id": "done0001", "start_minute": 540, "end_minute": 570},
        ],
    )
    assert proposal.scheduled == ()
    assert len(proposal.preserved_completed_blocks) == 1


def test_completed_status_task_is_never_rescheduled():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        [
            {"id": "done0001", "title": "Done", "priority": "urgent", "status": "completed", "due_date": None},
        ],
    )
    assert proposal.scheduled == ()
    assert proposal.unscheduled == ()


def test_no_overlap_and_planning_window_boundaries():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        660,
        [
            {"id": "task0001", "title": "One", "priority": "high", "status": "pending", "due_date": None},
            {"id": "task0002", "title": "Two", "priority": "high", "status": "pending", "due_date": None},
        ],
        duration_overrides={"task0001": 45, "task0002": 45},
    )
    for block in proposal.scheduled:
        assert 540 <= block.start_minute < block.end_minute <= 660
    for left_index, left in enumerate(proposal.scheduled):
        for right in proposal.scheduled[left_index + 1:]:
            assert left.end_minute <= right.start_minute or right.end_minute <= left.start_minute


def test_insufficient_window_output_totals():
    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        600,
        [
            {"id": "task0001", "title": "One", "priority": "high", "status": "pending", "due_date": None},
        ],
        duration_overrides={"task0001": 30},
    )
    assert proposal.total_available_minutes == 60
    assert proposal.total_scheduled_minutes == 30
    assert proposal.remaining_free_minutes == 30


@pytest.mark.parametrize(
    ("plan_date", "start_minute", "end_minute"),
    [
        ("2026-02-29", 540, 600),
        ("2026-11-22", -1, 600),
        ("2026-11-22", 600, 600),
        ("2026-11-22", 600, 1441),
    ],
)
def test_invalid_schedule_inputs(plan_date, start_minute, end_minute):
    with pytest.raises(ValueError):
        generate_daily_schedule(
            plan_date,
            start_minute,
            end_minute,
            [],
        )


def test_invalid_duration_and_priority():
    with pytest.raises(ValueError, match="duration"):
        generate_daily_schedule(
            "2026-11-22",
            540,
            600,
            [{"id": "task0001", "title": "Task", "priority": "high", "status": "pending", "due_date": None}],
            duration_overrides={"task0001": 0},
        )
    with pytest.raises(ValueError, match="priority"):
        generate_daily_schedule(
            "2026-11-22",
            540,
            600,
            [{"id": "task0001", "title": "Task", "priority": "extreme", "status": "pending", "due_date": None}],
        )


def test_replanning_does_not_mutate_database(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    task = tasks.create_task("DSA", priority="high", status="pending")
    before = tasks.get_task(task["id"])
    planner = DailyPlanner(database)
    plan = planner.create_or_get_plan("2026-11-22", 540, 1020)

    proposal = generate_daily_schedule(
        "2026-11-22",
        540,
        1020,
        [before],
    )

    assert proposal.to_dict()["scheduled_task_ids"] == [task["id"]]
    assert proposal.scheduled[0].task_id == task["id"]
    assert tasks.get_task(task["id"]) == before
    assert len(planner.list_plan_items("2026-11-22")) == 0
    assert planner.get_plan("2026-11-22")["id"] == plan["id"]


def test_plan_preview_and_accepted_save(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    tasks.create_task(
        "DSA review",
        priority="high",
        status="pending",
        due_date="2026-11-22",
    )

    with patch.object(
        planner_tools,
        "confirm_action",
        return_value=True,
    ) as confirm:
        result = planner_tools.plan_my_day(
            date="2026-11-22",
            start_time="09:00",
            end_time="10:00",
        )

    confirm.assert_called_once()
    assert "Daily plan saved." in result
    assert "DSA review" in result
    assert "(estimated)" in result
    assert len(planner.list_plan_items("2026-11-22")) == 1


def test_plan_cancellation_leaves_database_unchanged(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    tasks.create_task("Python")

    with patch.object(
        planner_tools,
        "confirm_action",
        return_value=False,
    ):
        result = planner_tools.plan_my_day(
            date="2026-11-22",
            start_time="09:00",
            end_time="10:00",
        )

    assert "declined" in result
    assert planner.get_plan("2026-11-22") is None
    assert planner.list_plan_items("2026-11-22") == []


def test_replacement_preserves_completed_blocks(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    completed_task = tasks.create_task("Completed work")
    unfinished_task = tasks.create_task("New work")
    planner.create_or_get_plan("2026-11-22", 540, 1020)
    planner.add_plan_item(
        "2026-11-22",
        completed_task["id"],
        30,
        status="completed",
        start_minute=540,
        end_minute=570,
    )

    before = tasks.get_task(completed_task["id"])
    with patch.object(
        planner_tools,
        "confirm_action",
        return_value=True,
    ):
        result = planner_tools.plan_my_day(
            date="2026-11-22",
            start_time="09:00",
            end_time="10:00",
        )

    assert "replace" not in result.lower()
    blocks = planner.list_plan_items("2026-11-22")
    completed = [item for item in blocks if item["status"] == "completed"]
    assert len(completed) == 1
    assert tasks.get_task(completed_task["id"]) == before
    assert unfinished_task["id"] in [
        item["task_id"] for item in blocks
    ]


def test_show_daily_schedule_and_progress(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    task = tasks.create_task("Read chapter")
    planner.create_or_get_plan("2026-11-22", 540, 600)
    planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="completed",
        start_minute=540,
        end_minute=570,
    )
    planner.add_break("2026-11-22", 570, 580, "Short break")

    schedule = planner_tools.show_daily_schedule(date="2026-11-22")
    progress = planner_tools.show_daily_progress(date="2026-11-22")
    assert "Read chapter" in schedule
    assert "Short break" in schedule
    assert "Free time:" in schedule
    assert "Completed: 1" in progress
    assert "Progress: 100%" in progress


def test_move_confirmation_and_cancellation(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    task = tasks.create_task("Move me", due_date="2026-12-31")
    planner.create_or_get_plan("2026-11-22", 540, 660)
    item = planner.add_plan_item(
        "2026-11-22",
        task["id"],
        30,
        status="scheduled",
        start_minute=540,
        end_minute=570,
    )
    before_due = tasks.get_task(task["id"])["due_date"]

    with patch.object(
        planner_tools,
        "confirm_action",
        return_value=False,
    ):
        declined = planner_tools.move_planned_task(
            date="2026-11-22",
            task_id=task["id"],
            start_time="10:00",
            end_time="10:30",
        )
    assert "declined" in declined
    assert planner.list_plan_items("2026-11-22")[0]["start_minute"] == 540

    with patch.object(
        planner_tools,
        "confirm_action",
        return_value=True,
    ):
        moved = planner_tools.move_planned_task(
            date="2026-11-22",
            task_id=task["id"],
            start_time="10:00",
            end_time="10:30",
        )
    assert "moved" in moved.lower()
    moved_item = planner.list_plan_items("2026-11-22")[0]
    assert moved_item["start_minute"] == 600
    assert moved_item["end_minute"] == 630
    assert tasks.get_task(task["id"])["due_date"] == before_due


def test_move_overlap_rejected_before_confirmation(tmp_path, monkeypatch):
    database = tmp_path / "tasks.sqlite3"
    tasks = TaskManager(database)
    planner = DailyPlanner(database)
    monkeypatch.setattr(planner_tools, "_task_manager", tasks)
    monkeypatch.setattr(planner_tools, "_planner_manager", planner)
    first = tasks.create_task("First")
    second = tasks.create_task("Second")
    planner.create_or_get_plan("2026-11-22", 540, 660)
    planner.add_plan_item(
        "2026-11-22",
        first["id"],
        30,
        status="scheduled",
        start_minute=540,
        end_minute=570,
    )
    planner.add_plan_item(
        "2026-11-22",
        second["id"],
        30,
        status="scheduled",
        start_minute=570,
        end_minute=600,
    )

    with patch.object(
        planner_tools,
        "confirm_action",
    ) as confirm:
        result = planner_tools.move_planned_task(
            date="2026-11-22",
            task_id=second["id"],
            start_time="09:00",
            end_time="09:30",
        )
    confirm.assert_not_called()
    assert "overlaps" in result
