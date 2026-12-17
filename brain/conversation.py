"""Session-based conversation history, held in RAM only."""

from collections import deque
from types import TracebackType
from typing import Self
from brain.llm import Message

MAX_MESSAGES = 40


class Conversation:
    """Keep the latest complete exchanges of one chat session."""

    def __init__(self, max_messages: int = MAX_MESSAGES) -> None:
        if max_messages < 2 or max_messages % 2:
            raise ValueError("max_messages must be an even number of at least 2.")
        # Messages are added in pairs, so an even limit trims whole exchanges.
        self._messages: deque[Message] = deque(maxlen=max_messages)
        self._max_messages = max_messages

    def request(self, user_input: str) -> list[Message]:
        """Return history plus the new input, within the limit, without saving it."""
        self._require_text(user_input)
        history = self.history()
        if len(history) == self._max_messages:
            del history[:2]
        history.append({"role": "user", "content": user_input})
        return history

    def add_exchange(self, user_input: str, reply: str) -> None:
        """Save a successful exchange. The oldest one is dropped when full."""
        self._require_text(user_input)
        self._require_text(reply)
        self._messages.append({"role": "user", "content": user_input})
        self._messages.append({"role": "model", "content": reply})

    def history(self) -> list[Message]:
        """Return a copy of the stored messages, oldest first."""
        return [message.copy() for message in self._messages]

    def clear(self) -> None:
        """Erase all session data."""
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.clear()

    @staticmethod
    def _require_text(text: str) -> None:
        if not text.strip():
            raise ValueError("Message content must not be empty.")
