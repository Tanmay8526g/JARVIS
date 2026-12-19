"""Tests for bounded in-memory conversation sessions."""
from jarvis.memory import ConversationMemory


def test_add_and_retrieve_messages_in_order():
    """User and assistant entries preserve their order and metadata."""
    memory = ConversationMemory(max_messages=4)
    user = memory.add_user("Hello")
    assistant = memory.add_assistant("Hi there")
    assert [entry["content"] for entry in memory.recent_history()] == ["Hello", "Hi there"]
    assert user is not None and assistant is not None
    assert user.role == "user" and assistant.role == "assistant"
    assert user.message_id != assistant.message_id
    assert user.timestamp


def test_limit_preserves_complete_oldest_turns():
    """Overflow removes the oldest complete user/assistant turn first."""
    memory = ConversationMemory(max_messages=4)
    memory.add_user("one")
    memory.add_assistant("one answer")
    memory.add_user("two")
    memory.add_assistant("two answer")
    memory.add_user("three")
    memory.add_assistant("three answer")
    assert [entry["content"] for entry in memory.recent_history()] == ["two", "two answer", "three", "three answer"]


def test_duplicate_adjacent_entries_are_ignored():
    """The same adjacent event is not recorded twice."""
    memory = ConversationMemory()
    assert memory.add_user("repeat") is not None
    assert memory.add_user("repeat") is None
    assert len(memory) == 1


def test_private_entries_are_filtered_for_gemini_but_available_locally():
    """Private context is available only to local provider projections."""
    memory = ConversationMemory()
    memory.add_user("private detail", private=True)
    memory.add_assistant("private answer", private=True)
    memory.add_user("normal question")
    assert len(memory.for_provider("gemini")) == 1
    assert len(memory.for_provider("ollama")) == 3
    assert all(message["content"] != "private detail" for message in memory.for_provider("gemini"))


def test_clear_removes_current_session():
    """Clearing removes all retained short-term entries."""
    memory = ConversationMemory()
    memory.add_user("hello")
    memory.clear()
    assert memory.inspect() == []
    assert memory.recent_history() == []
