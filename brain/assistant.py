"""Connect long-term memory to Zara's Gemini replies."""

import re
import sqlite3
from collections.abc import AsyncIterator, Sequence

from brain.llm import Message, stream_reply
from brain.memory import Memory, MemoryFullError

_OPEN = "<save>"
_CLOSE = "</save>"
_ANY_TAG = re.compile(r"</?save>", re.IGNORECASE)
_CLOSE_TAG = re.compile(_CLOSE, re.IGNORECASE)

_MEMORY_RULES = """\
Long-term memory:
- If the user's latest message shares a lasting preference, personal fact, or \
recurring instruction, add <save>one short sentence</save> at the end of your \
reply, one tag per fact, never inside a code block.
- Write each sentence so it makes sense on its own, using the user's name if \
known, otherwise "The user".
- Never save temporary information, ordinary questions, general knowledge, \
guesses, passwords, API keys, or payment details.
- Never save anything already listed under saved memories.
- Always answer the user normally too, and never mention the tags.
- Use saved memories when relevant and follow saved preferences."""


class _TagFilter:
    """Remove <save> blocks from streamed text, even when split across chunks."""

    def __init__(self) -> None:
        self.saved: list[str] = []
        self._buffer = ""
        self._inside = False
        self._space = ""
        self._started = False

    def feed(self, chunk: str) -> str:
        """Return the part of the stream that is safe to show now."""
        self._buffer += chunk
        visible: list[str] = []
        while True:
            if self._inside:
                match = _CLOSE_TAG.search(self._buffer)
                if not match:
                    break
                self.saved.append(self._buffer[: match.start()])
                self._inside = False
            else:
                match = _ANY_TAG.search(self._buffer)
                if not match:
                    cut = len(self._buffer) - self._partial_tag_length()
                    visible.append(self._buffer[:cut])
                    self._buffer = self._buffer[cut:]
                    break
                visible.append(self._buffer[: match.start()])
                self._inside = match.group().lower() == _OPEN
            self._buffer = self._buffer[match.end() :]
        return self._trim("".join(visible))

    def finish(self) -> str:
        """Return held text. An unfinished <save> block is discarded."""
        rest = "" if self._inside else self._buffer
        self._buffer = ""
        return self._trim(rest)

    def _partial_tag_length(self) -> int:
        """Length of a possible tag start at the end of the buffer."""
        start = self._buffer.rfind("<")
        if start < 0:
            return 0
        tail = self._buffer[start:].lower()
        return len(tail) if _OPEN.startswith(tail) or _CLOSE.startswith(tail) else 0

    def _trim(self, text: str) -> str:
        """Drop the blank space that removed tags leave at either end."""
        text = self._space + text
        shown = text.rstrip()
        self._space = text[len(shown) :]
        if not self._started:
            shown = shown.lstrip()
            self._started = bool(shown)
        return shown


class Assistant:
    """Add memories to the prompt and save new ones from each reply."""

    def __init__(self, memory: Memory) -> None:
        self._memory = memory
        self.warning: str | None = None

    async def stream_reply(
        self, messages: Sequence[Message], system: str | None = None
    ) -> AsyncIterator[str]:
        """Like llm.stream_reply, with memory and without <save> tags."""
        self.warning = None
        tags = _TagFilter()
        shown = False

        async for chunk in stream_reply(messages, system=self._system(system)):
            if text := tags.feed(chunk):
                shown = True
                yield text
        if text := tags.finish():
            shown = True
            yield text

        # Save only after the whole reply arrived without an error.
        saved = self._save(tags.saved)
        if saved and not shown:
            yield "Got it, I'll remember that."

    def _system(self, base: str | None) -> str:
        memories = "\n".join(f"- {entry.content}" for entry in self._memory.all())
        parts = [
            base,
            _MEMORY_RULES,
            "Saved memories (oldest first; newer ones override older ones):\n"
            + (memories or "none"),
        ]
        return "\n\n".join(part for part in parts if part)

    def _save(self, contents: list[str]) -> bool:
        """Store each memory. Return True if at least one is now saved."""
        saved = False
        for content in contents:
            try:
                self._memory.save(content)
                saved = True
            except MemoryFullError as error:
                self.warning = str(error)
            except sqlite3.Error as error:
                self.warning = f"Could not save memory: {error}"
            except ValueError:
                pass  # Empty or oversized text from the model is not stored.
        return saved
