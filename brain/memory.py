"""Long-term user memories: stored in SQLite, cached in RAM."""

import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "zara.db"
MAX_MEMORIES = 50
MAX_LENGTH = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    dedup_key TEXT NOT NULL UNIQUE
)
"""


class DuplicateMemoryError(ValueError):
    """Raised when an update would repeat another memory."""


class MemoryFullError(RuntimeError):
    """Raised when the memory limit is reached."""


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    id: int
    content: str


def _clean(content: str) -> tuple[str, str]:
    """Return the text to store and the key used to detect duplicates."""
    text = " ".join(content.split())
    key = unicodedata.normalize("NFKC", text).casefold().rstrip(" .!")
    if not key:
        raise ValueError("Memory must not be empty.")
    if len(text) > MAX_LENGTH:
        raise ValueError(f"Memory is longer than {MAX_LENGTH} characters.")
    return text, key


class Memory:
    """Save, read, update and delete memories. Reads come from RAM."""

    def __init__(self, path: Path | str = DB_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        try:
            # Overwrite deleted text instead of leaving it in the file.
            self._db.execute("PRAGMA secure_delete = ON")
            with self._db:
                self._db.execute(_SCHEMA)
            rows = self._db.execute(
                "SELECT id, content, dedup_key FROM memories ORDER BY id"
            ).fetchall()
        except sqlite3.Error:
            self._db.close()
            raise

        self._entries = {row[0]: MemoryEntry(row[0], row[1]) for row in rows}
        self._keys = {row[2]: row[0] for row in rows}

    def save(self, content: str) -> tuple[MemoryEntry, bool]:
        """Save a memory. Return it, and False if it was already saved."""
        text, key = _clean(content)
        if key in self._keys:
            return self._entries[self._keys[key]], False
        if len(self._entries) >= MAX_MEMORIES:
            raise MemoryFullError(f"Memory is full ({MAX_MEMORIES}). Delete one first.")

        with self._db:
            cursor = self._db.execute(
                "INSERT INTO memories (content, dedup_key) VALUES (?, ?)", (text, key)
            )
        entry = MemoryEntry(cursor.lastrowid, text)
        self._entries[entry.id] = entry
        self._keys[key] = entry.id
        return entry, True

    def get(self, memory_id: int) -> MemoryEntry | None:
        return self._entries.get(memory_id)

    def all(self) -> list[MemoryEntry]:
        """Return every memory, oldest first."""
        return list(self._entries.values())

    def search(self, query: str) -> list[MemoryEntry]:
        """Return memories containing the text, ignoring case."""
        needle = " ".join(unicodedata.normalize("NFKC", query).casefold().split())
        needle = needle.rstrip(" .!")
        if not needle:
            return []
        matches = sorted(i for key, i in self._keys.items() if needle in key)
        return [self._entries[memory_id] for memory_id in matches]

    def update(self, memory_id: int, content: str) -> bool:
        """Replace a memory's text. Return False if the id does not exist."""
        text, key = _clean(content)
        old = self._entries.get(memory_id)
        if old is None:
            return False
        if self._keys.get(key, memory_id) != memory_id:
            raise DuplicateMemoryError(f"Already saved as #{self._keys[key]}.")
        if text == old.content:
            return True

        with self._db:
            self._db.execute(
                "UPDATE memories SET content = ?, dedup_key = ? WHERE id = ?",
                (text, key, memory_id),
            )
        del self._keys[_clean(old.content)[1]]
        self._keys[key] = memory_id
        self._entries[memory_id] = MemoryEntry(memory_id, text)
        return True

    def delete(self, memory_id: int) -> bool:
        """Delete a memory. Return False if the id does not exist."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return False
        with self._db:
            self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        del self._entries[memory_id]
        del self._keys[_clean(entry.content)[1]]
        return True

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
