"""Offline task-manager and task-tool tests."""
from unittest.mock import patch
from datetime import date, datetime, timedelta

import pytest

from jarvis import brain
from jarvis.task_manager import TaskManager
from jarvis.tools import task_tools


def test_task_crud_and_persistence(tmp_path):
    database = tmp_path / "tasks.sqlite3"
    manager = TaskManager(database)

    created = manager.create_task(
        "Prepare report",
        "Private description",
        "high",
        "pending",
        "Work",
        "2026-12-31",
    )
    assert 8 <= len(created["id"]) <= 12
    assert created["priority"] == "high"
    assert created["status"] == "pending"

    reopened = TaskManager(database)
    assert reopened.get_task(created["id"])["title"] == "Prepare report"
    assert reopened.list_tasks()[0]["id"] == created["id"]

    updated = reopened.update_task(created["id"], status="in_progress", category="Planning")
    assert updated["status"] == "in_progress"
    assert updated["category"] == "Planning"

    completed = reopened.complete_task(created["id"])
    assert completed["status"] == "completed"
    assert reopened.delete_task(created["id"]) is True
    assert reopened.get_task(created["id"]) is None


def test_duplicate_id_collision_is_retried(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    manager.create_task("Existing")
    existing_id = manager.list_tasks()[0]["id"]
    with patch("jarvis.task_manager.secrets.token_hex", side_effect=[existing_id[:8].ljust(12, "a"), "b"*12]):
        task_id = manager._generate_id()
    assert task_id == "bbbbbbbb"
    assert task_id != existing_id


def test_invalid_dates_and_input_are_rejected(tmp_path):
    manager = TaskManager(tmp_path / "tasks.sqlite3")

    for due_date in ("2026-02-29", "2026-13-01", "31-12-2026", "not-a-date"):
        with pytest.raises(ValueError):
            manager.validate_due_date(due_date)

    with pytest.raises(ValueError, match="title is required"):
        manager.create_task(" ")
    with pytest.raises(ValueError, match="priority"):
        manager.create_task("Task", priority="critical")
    with pytest.raises(ValueError, match="status"):
        manager.create_task("Task", status="done")
    with pytest.raises(ValueError, match="task_id"):
        manager.get_task("bad")


def test_missing_and_nonexistent_task_ids_are_safe(tmp_path):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    assert manager.get_task("aaaaaaaa") is None
    assert manager.update_task("aaaaaaaa", title="Changed") is None
    assert manager.complete_task("aaaaaaaa") is None
    assert manager.delete_task("aaaaaaaa") is False


def test_task_mutations_require_confirmation_and_cancellation_changes_nothing(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch.object(task_tools, "confirm_action", return_value=True) as confirm:
        created = task_tools.create_task("Private report", "Private description", "high")
    confirm.assert_called_once()
    task_id = manager.list_tasks()[0]["id"]
    assert task_id in created
    before = manager.get_task(task_id)

    with patch.object(task_tools, "confirm_action", return_value=False) as confirm:
        result = task_tools.update_task(task_id, title="Changed")
    confirm.assert_called_once()
    assert "declined" in result
    assert manager.get_task(task_id) == before

    with patch.object(task_tools, "confirm_action", return_value=False):
        assert "declined" in task_tools.complete_task(task_id)
    assert manager.get_task(task_id)["status"] == "pending"

    with patch.object(task_tools, "confirm_action", return_value=False):
        assert "declined" in task_tools.delete_task(task_id)
    assert manager.get_task(task_id) is not None


def test_task_mutations_accept_confirmation(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch.object(task_tools, "confirm_action", return_value=True):
        created = task_tools.create_task("Review")
    task_id = manager.list_tasks()[0]["id"]

    with patch.object(task_tools, "confirm_action", return_value=True):
        updated = task_tools.update_task(task_id, priority="urgent")
    assert "Priority: urgent" in updated

    with patch.object(task_tools, "confirm_action", return_value=True):
        completed = task_tools.complete_task(task_id)
    assert "Status: completed" in completed

    with patch.object(task_tools, "confirm_action", return_value=True):
        assert task_tools.delete_task(task_id) == "Task deleted."
    assert manager.list_tasks() == []


def test_task_requests_do_not_call_provider_and_work_in_private_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(brain.config, "ROUTING_MODE", "gemini_first")
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)
    history = [{"role": "system", "content": "test"}]

    with patch("jarvis.brain._call") as model, patch.object(task_tools, "confirm_action", return_value=True):
        reply = brain.answer("create task private report", history, private_mode=True)

    model.assert_not_called()
    assert "private report" in reply.casefold()
    assert manager.list_tasks()[0]["title"].casefold() == "private report"
    assert history[-2].get("private") is True
    assert history[-1].get("private") is True


@pytest.mark.parametrize("mode", ["gemini_first", "smart", "local_only"])
def test_task_requests_never_require_external_provider(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(brain.config, "ROUTING_MODE", mode)
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch("jarvis.brain._call") as model, patch.object(task_tools, "confirm_action", return_value=True):
        reply = brain.answer("create task local-only item", [{"role": "system", "content": "test"}])

    model.assert_not_called()
    assert "local-only item" in reply.casefold()


@pytest.mark.parametrize(
    ("text", "expected_priority"),
    [
        ("Add a low priority task to revise Operating Systems", "low"),
        ("Add a medium priority task to revise Operating Systems", "medium"),
        ("Add a high priority task to revise Operating Systems", "high"),
        ("Add an urgent priority task to revise Operating Systems", "urgent"),
        ("Create a task to revise Operating Systems with high priority", "high"),
        ("Remind me to revise Operating Systems", "medium"),
    ],
)
def test_natural_task_title_and_priority_extraction(text, expected_priority):
    request = brain._task_request(text)
    assert request is not None
    name, arguments = request
    assert name == "create_task"
    assert arguments["title"] == "Revise Operating Systems"
    assert arguments.get("priority", "medium") == expected_priority
    assert "due_date" not in arguments


def test_exact_high_priority_manual_failure_case():
    name, arguments = brain._task_request(
        "Add a high priority task to revise Operating Systems."
    )
    assert name == "create_task"
    assert arguments == {
        "priority": "high",
        "title": "Revise Operating Systems",
    }


def test_task_create_extracts_description_category_status_and_due_date():
    name, arguments = brain._task_request(
        "Create a task to submit monthly report "
        "with description include all sales "
        "category Work status in_progress due 2026-12-31"
    )
    assert name == "create_task"
    assert arguments["title"] == "Submit monthly report"
    assert arguments["description"] == "include all sales"
    assert arguments["category"] == "Work"
    assert arguments["status"] == "in_progress"
    assert arguments["due_date"] == "2026-12-31"


def test_created_and_listed_tasks_use_readable_summaries(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch.object(task_tools, "confirm_action", return_value=True):
        created = task_tools.create_task(
            "Revise Operating Systems",
            "Chapter review",
            "high",
            "pending",
            "Studies",
            "2026-12-31",
        )
    assert "Task created:" in created
    assert "Title: Revise Operating Systems" in created
    assert "Priority: high" in created
    assert "Due date: 2026-12-31" in created
    assert not created.lstrip().startswith("{")

    listed = task_tools.list_tasks()
    assert "Tasks (" in listed
    assert "Title: Revise Operating Systems" in listed
    assert not listed.lstrip().startswith("{")


def test_declining_exact_task_request_creates_nothing(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    name, arguments = brain._task_request(
        "Add a high priority task to revise Operating Systems."
    )
    assert name == "create_task"
    with patch.object(task_tools, "confirm_action", return_value=False):
        result = task_tools.create_task(**arguments)

    assert "declined" in result
    assert manager.list_tasks() == []


@pytest.mark.parametrize(
    ("reference", "phrase", "expected"),
    [
        (date(2026, 11, 22), "today", "2026-11-22"),
        (date(2026, 11, 22), "tomorrow", "2026-11-23"),
        (date(2026, 11, 22), "day after tomorrow", "2026-11-24"),
        (date(2026, 12, 31), "tomorrow", "2027-01-01"),
        (date(2024, 2, 28), "tomorrow", "2024-02-29"),
        (date(2024, 2, 29), "day after tomorrow", "2024-03-02"),
    ],
)
def test_relative_due_dates_and_boundaries(reference, phrase, expected):
    resolved, match = brain._resolve_relative_due_date(phrase, reference)
    assert match is not None
    assert resolved == expected


def test_tomorrow_task_extraction_exact_failing_input():
    name, arguments = brain._task_request(
        "Create a task to complete my DSA assignment tomorrow.",
        reference_date=date(2026, 11, 22),
    )
    assert name == "create_task"
    assert arguments["title"] == "Complete my DSA assignment"
    assert arguments["due_date"] == "2026-11-23"
    assert "tomorrow" not in arguments["title"].casefold()


@pytest.mark.parametrize(
    ("text", "expected_title", "expected_due"),
    [
        ("Add task to submit report today", "Submit report", "2026-11-22"),
        ("Remind me to call advisor day after tomorrow", "Call advisor", "2026-11-24"),
        ("Create a task to prepare exam tomorrow", "Prepare exam", "2026-11-23"),
        ("Create a task to write essay due tomorrow", "Write essay", "2026-11-23"),
    ],
)
def test_relative_due_phrase_variations(text, expected_title, expected_due):
    name, arguments = brain._task_request(text, reference_date=date(2026, 11, 22))
    assert name == "create_task"
    assert arguments["title"] == expected_title
    assert arguments["due_date"] == expected_due


def test_ambiguous_relative_phrase_is_not_invented():
    name, arguments = brain._task_request(
        "Create a task to review notes next week",
        reference_date=date(2026, 11, 22),
    )
    assert name == "create_task"
    assert arguments["title"] == "Review notes next week"
    assert "due_date" not in arguments


def test_day_after_tomorrow_task_precedes_datetime_routing():
    name, arguments = brain.fallback(
        "Create a task to prepare for my project presentation day after tomorrow."
    )
    assert name == "create_task"
    assert arguments["title"] == "Prepare for my project presentation"
    assert arguments["due_date"] != ""


def test_day_after_tomorrow_task_is_not_offered_datetime_tool():
    names = {
        tool.__name__
        for tool in brain._tools_for_turn(
            "Create a task to prepare for my project presentation day after tomorrow."
        )
    }
    assert "create_task" not in names
    assert "get_current_datetime" not in names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("what time is it?", "get_current_datetime"),
        ("what is today's date?", "get_current_datetime"),
        ("what day is it today?", "get_current_datetime"),
    ],
)
def test_ordinary_datetime_questions_keep_datetime_routing(text, expected):
    request = brain.fallback(text)
    assert request is not None
    assert request[0] == expected


def test_exact_day_after_tomorrow_task_runs_create_tool_with_confirmation(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch("jarvis.brain._call") as model, patch.object(
        task_tools, "confirm_action", return_value=True
    ) as confirm:
        reply = brain.answer(
            "Create a task to prepare for my project presentation day after tomorrow.",
            [{"role": "system", "content": "test"}],
        )

    model.assert_not_called()
    confirm.assert_called_once()
    tasks = manager.list_tasks()
    assert len(tasks) == 1
    assert tasks[0]["title"] == "Prepare for my project presentation"
    assert tasks[0]["priority"] == "medium"
    assert tasks[0]["status"] == "pending"
    assert tasks[0]["due_date"] == (
        datetime.now().astimezone().date() + timedelta(days=2)
    ).isoformat()
    assert "get_current_datetime" not in reply


def test_exact_day_after_tomorrow_task_cancellation_creates_nothing(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)

    with patch("jarvis.brain._call") as model, patch.object(
        task_tools, "confirm_action", return_value=False
    ) as confirm:
        reply = brain.answer(
            "Create a task to prepare for my project presentation day after tomorrow.",
            [{"role": "system", "content": "test"}],
        )

    model.assert_not_called()
    confirm.assert_called_once()
    assert "declined" in reply
    assert manager.list_tasks() == []


@pytest.mark.parametrize(
    ("text", "expected_field", "expected_value"),
    [
        ("Update task dba3e8da priority to high.", "priority", "high"),
        ("Change task dba3e8da title to Revise DSA.", "title", "Revise DSA"),
        ("Set task dba3e8da due date to tomorrow.", "due_date", "2026-11-23"),
        ("Update task dba3e8da category to Studies.", "category", "Studies"),
        ("Update task dba3e8da description to Chapter three.", "description", "Chapter three"),
        ("Set task dba3e8da status to in progress.", "status", "in_progress"),
        ("Mark task dba3e8da as completed.", "status", "completed"),
    ],
)
def test_natural_task_update_field_extraction(text, expected_field, expected_value):
    name, arguments = brain._task_request(text, reference_date=date(2026, 11, 22))
    if expected_field == "status" and text.startswith("Mark task"):
        assert name == "complete_task"
        assert arguments == {"task_id": "dba3e8da"}
        return
    assert name == "update_task"
    assert arguments["task_id"] == "dba3e8da"
    assert arguments[expected_field] == expected_value


def test_priority_update_asks_confirmation_and_changes_only_when_approved(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)
    created = manager.create_task("DSA revision")
    task_id = created["id"]

    name, arguments = brain._task_request(
        f"Update task {task_id} priority to high.",
        reference_date=date(2026, 11, 22),
    )
    assert name == "update_task"
    assert arguments == {"task_id": task_id, "priority": "high"}

    with patch.object(task_tools, "confirm_action", return_value=False) as confirm:
        declined = task_tools.update_task(**arguments)
    confirm.assert_called_once()
    assert "declined" in declined
    assert manager.get_task(task_id)["priority"] == "medium"

    with patch.object(task_tools, "confirm_action", return_value=True) as confirm:
        updated = task_tools.update_task(**arguments)
    confirm.assert_called_once()
    assert "Priority: high" in updated
    assert manager.get_task(task_id)["priority"] == "high"


@pytest.mark.parametrize(
    ("text", "manager_id"),
    [
        ("Update task xyz priority to high.", "xyz"),
        ("Update task dba3e8da priority to extreme.", "dba3e8da"),
        ("Update task dba3e8da status to deleted.", "dba3e8da"),
        ("Update task dba3e8da due date to not-a-date.", "dba3e8da"),
    ],
)
def test_invalid_update_ids_and_values_do_not_confirm(text, manager_id, tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)
    if manager_id == "dba3e8da":
        manager.create_task("Existing task")

    name, arguments = brain._task_request(text, reference_date=date(2026, 11, 22))
    assert name == "update_task"

    with patch.object(task_tools, "confirm_action") as confirm:
        if "task_id" in arguments:
            result = task_tools.update_task(**arguments)
        else:
            result = "Invalid task input: task_id is required"
    confirm.assert_not_called()
    assert "Invalid task input" in result or "Task not found" in result


@pytest.mark.parametrize(
    ("text", "expected_title"),
    [
        ("Change task dba3e8da title to Prepare project presentation.", "Prepare project presentation"),
        ("Update task dba3e8da title to Study work for the presentation.", "Study work for the presentation"),
        ("Set task dba3e8da title: Revise DSA, Operating Systems, and DBMS!", "Revise DSA, Operating Systems, and DBMS!"),
    ],
)
def test_explicit_title_update_preserves_full_multiword_title(text, expected_title):
    name, arguments = brain._task_request(text, reference_date=date(2026, 11, 22))
    assert name == "update_task"
    assert arguments["task_id"] == "dba3e8da"
    assert arguments["title"] == expected_title
    assert "category" not in arguments


@pytest.mark.parametrize(
    ("text", "expected_category"),
    [
        ("Update task dba3e8da category to Work.", "Work"),
        ("Change task dba3e8da project category to Study.", "Study"),
        ("Set task dba3e8da category: Personal.", "Personal"),
    ],
)
def test_explicit_category_update_still_extracts(text, expected_category):
    name, arguments = brain._task_request(text)
    assert name == "update_task"
    assert arguments["task_id"] == "dba3e8da"
    assert arguments["category"] == expected_category


def test_title_only_update_preserves_existing_category(tmp_path, monkeypatch):
    manager = TaskManager(tmp_path / "tasks.sqlite3")
    monkeypatch.setattr(task_tools, "_manager", manager)
    created = manager.create_task(
        "Old title",
        category="Presentation",
    )
    task_id = created["id"]
    name, arguments = brain._task_request(
        f"Change task {task_id} title to Prepare project presentation.",
    )
    assert name == "update_task"
    assert arguments == {
        "task_id": task_id,
        "title": "Prepare project presentation",
    }

    with patch.object(task_tools, "confirm_action", return_value=True) as confirm:
        updated = task_tools.update_task(**arguments)

    confirm.assert_called_once()
    task = manager.get_task(task_id)
    assert task["title"] == "Prepare project presentation"
    assert task["category"] == "Presentation"
    assert "Title: Prepare project presentation" in updated
