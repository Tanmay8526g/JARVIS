"""Bounded, process-local conversation memory for one JARVIS session."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class MemoryEntry:
    """One non-persistent conversation entry."""

    message_id: str
    role: str
    content: str
    timestamp: str
    private: bool
    event_type: str

    def as_message(self) -> dict[str, Any]:
        """Return the provider-compatible message representation."""
        message: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "private": self.private,
        }
        return message


class ConversationMemory:
    """Maintain bounded short-term conversation context without persistence."""

    def __init__(self, max_messages: int = 20) -> None:
        """Create an empty session with a finite retained-message limit."""
        try:
            limit = int(max_messages)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("max_messages must be a positive integer") from error
        if limit <= 0:
            raise ValueError("max_messages must be positive")
        self.max_messages = limit
        self._entries: list[MemoryEntry] = []
        self._session_prefix = uuid4().hex
        self._sequence = 0

    def _add(self, role: str, content: str, private: bool, event_type: str) -> MemoryEntry | None:
        """Add one entry unless it duplicates the immediately previous event."""
        normalized_role = str(role).strip().casefold()
        normalized_content = str(content)
        if normalized_role not in {"user", "assistant"}:
            raise ValueError("conversation entries must be user or assistant messages")
        if not normalized_content.strip():
            raise ValueError("conversation content must not be empty")
        if self._entries:
            previous = self._entries[-1]
            if (
                previous.role == normalized_role
                and previous.content == normalized_content
                and previous.private is bool(private)
                and previous.event_type == event_type
            ):
                return None
        self._sequence += 1
        entry = MemoryEntry(
            message_id=f"{self._session_prefix}-{self._sequence}",
            role=normalized_role,
            content=normalized_content,
            timestamp=datetime.now(timezone.utc).isoformat(),
            private=bool(private),
            event_type=event_type,
        )
        self._entries.append(entry)
        self._trim()
        return entry

    def add_user(self, content: str, private: bool = False) -> MemoryEntry | None:
        """Add a user message to the bounded session."""
        return self._add("user", content, private, "message")

    def add_assistant(self, content: str, private: bool = False) -> MemoryEntry | None:
        """Add an assistant response to the bounded session."""
        return self._add("assistant", content, private, "message")

    def _trim(self) -> None:
        """Remove oldest entries while preserving complete turns when possible."""
        while len(self._entries) > self.max_messages:
            if len(self._entries) >= 2 and self._entries[0].role == "user" and self._entries[1].role == "assistant":
                del self._entries[:2]
            else:
                del self._entries[0]

    def recent_history(self, limit: int | None = None, include_private: bool = True) -> list[dict[str, Any]]:
        """Return ordered provider-compatible recent messages."""
        entries = self._entries if limit is None else self._entries[-max(0, int(limit)):]
        if not include_private:
            entries = [entry for entry in entries if not entry.private]
        return [entry.as_message() for entry in entries]

    def for_provider(self, provider: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Return context with private entries excluded from Gemini."""
        include_private = str(provider).casefold() != "gemini"
        return self.recent_history(limit=limit, include_private=include_private)

    def inspect(self) -> list[MemoryEntry]:
        """Return a snapshot of entries for in-process inspection."""
        return list(self._entries)

    def clear(self) -> None:
        """Clear all entries in the current session."""
        self._entries.clear()

    def __len__(self) -> int:
        """Return the number of retained messages."""
        return len(self._entries)
