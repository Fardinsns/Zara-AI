import asyncio
import os
import re
from collections.abc import AsyncIterator, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types


# Configuration
_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_MAX_OUTPUT_TOKENS = 512
_DEFAULT_MAX_HISTORY_MESSAGES = 12

_KEY_PATTERN = re.compile(r"GEMINI_(?:API_)?KEY_?(\d+)", re.IGNORECASE)
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


# Types and exceptions
class Message(TypedDict):
    role: Literal["user", "assistant", "model"]
    content: str


class GeminiConfigError(Exception):
    """Raised when Gemini configuration is missing or invalid."""


class AllKeysExhaustedError(Exception):
    """Raised when every configured API key is out of quota."""


# Persistent clients and key state
_clients: dict[str, genai.Client] = {}
_client_lock = asyncio.Lock()
_key_index = 0


@lru_cache(maxsize=1)
def _settings() -> tuple[tuple[str, ...], str, int, int]:
    """Load and cache Gemini settings once."""
    load_dotenv(_ENV_PATH, encoding="utf-8-sig")

    numbered_keys = sorted(
        (int(match.group(1)), value.strip())
        for name, value in os.environ.items()
        if (match := _KEY_PATTERN.fullmatch(name)) and value.strip()
    )
    keys = tuple(dict.fromkeys(value for _, value in numbered_keys))

    if not keys:
        raise GeminiConfigError(
            f"No numbered Gemini API keys found in {_ENV_PATH}. "
            "Expected GEMINI_API_KEY_1, GEMINI_API_KEY_2, etc."
        )

    model = os.getenv("GEMINI_MODEL", "").strip() or _DEFAULT_MODEL

    try:
        max_output_tokens = int(
            os.getenv("GEMINI_MAX_OUTPUT_TOKENS", str(_DEFAULT_MAX_OUTPUT_TOKENS))
        )
        max_history_messages = int(
            os.getenv(
                "GEMINI_MAX_HISTORY_MESSAGES",
                str(_DEFAULT_MAX_HISTORY_MESSAGES),
            )
        )
    except ValueError as exc:
        raise GeminiConfigError(
            "Gemini token and history limits must be integers."
        ) from exc

    if max_output_tokens <= 0:
        raise GeminiConfigError("GEMINI_MAX_OUTPUT_TOKENS must be greater than zero.")
    if max_history_messages < 0:
        raise GeminiConfigError(
            "GEMINI_MAX_HISTORY_MESSAGES cannot be negative; use 0 for unlimited."
        )

    return keys, model, max_output_tokens, max_history_messages


async def _next_client(
    keys: tuple[str, ...], tried: set[int]
) -> tuple[int, genai.Client]:
    """Select the next untried key and reuse its persistent client."""
    global _key_index

    async with _client_lock:
        for offset in range(len(keys)):
            index = (_key_index + offset) % len(keys)
            if index in tried:
                continue

            key = keys[index]
            if key not in _clients:
                _clients[key] = genai.Client(api_key=key)
            return index, _clients[key]

    raise AllKeysExhaustedError("All configured Gemini API keys have been tried.")


async def _rotate_key(failed_index: int, key_count: int) -> None:
    """Prefer the next key after a quota failure."""
    global _key_index

    async with _client_lock:
        if _key_index == failed_index:
            _key_index = (failed_index + 1) % key_count


def _is_quota_error(error: errors.APIError) -> bool:
    return error.code == 429 or error.status == "RESOURCE_EXHAUSTED"


def _prepare_messages(
    messages: Sequence[Message], max_history_messages: int
) -> list[types.Content]:
    """Validate messages and optionally retain only the latest messages."""
    if not messages:
        raise ValueError("messages must not be empty.")

    selected = messages
    if max_history_messages and len(messages) > max_history_messages:
        selected = messages[-max_history_messages:]
        # A cut can land mid-exchange; never start with an orphaned reply.
        while len(selected) > 1 and selected[0]["role"] != "user":
            selected = selected[1:]
    contents: list[types.Content] = []

    for message in selected:
        role = message["role"]
        content = message["content"]

        if role not in ("user", "assistant", "model"):
            raise ValueError(f"Unsupported message role: {role!r}")
        if not isinstance(content, str):
            raise TypeError("Message content must be a string.")
        if not content.strip():
            continue

        contents.append(
            types.Content(
                role="user" if role == "user" else "model",
                parts=[types.Part(text=content)],
            )
        )

    if not contents:
        raise ValueError("messages must contain at least one non-empty message.")

    return contents


async def stream_reply(
    messages: Sequence[Message], system: str | None = None
) -> AsyncIterator[str]:
    """Stream generated text immediately; public interface is unchanged."""
    keys, model, max_output_tokens, max_history_messages = _settings()
    contents = _prepare_messages(messages, max_history_messages)

    config = types.GenerateContentConfig(
        system_instruction=system or None,
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.MINIMAL
        ),
    )

    tried: set[int] = set()
    last_error: errors.APIError | None = None

    while len(tried) < len(keys):
        index, client = await _next_client(keys, tried)
        tried.add(index)
        response_started = False

        try:
            stream = await client.aio.models.generate_content_stream(
                model=model,
                contents=contents,
                config=config,
            )

            async for chunk in stream:
                if text := chunk.text:
                    response_started = True
                    yield text
            return

        except errors.APIError as error:
            # Never retry after yielding text; doing so could duplicate output.
            if response_started or not _is_quota_error(error):
                raise

            last_error = error
            await _rotate_key(index, len(keys))

    raise AllKeysExhaustedError(
        f"All {len(keys)} Gemini API keys have exhausted their quota."
    ) from last_error


async def ask(
    messages: Sequence[Message], system: str | None = None
) -> str:
    """Return the complete response as a string."""
    return "".join([chunk async for chunk in stream_reply(messages, system)])
