import asyncio
import sqlite3

from brain.assistant import Assistant
from brain.conversation import Conversation
from brain.llm import GeminiConfigError, Message
from brain.memory import Memory

SYSTEM_PROMPT = (
    "You are Zara, a friendly personal AI assistant. "
    "Answer clearly and briefly in plain text."
)


async def reply(assistant: Assistant, messages: list[Message]) -> str:
    parts: list[str] = []
    print("Zara: ", end="", flush=True)
    async for text in assistant.stream_reply(messages, system=SYSTEM_PROMPT):
        print(text, end="", flush=True)
        parts.append(text)
    print()
    return "".join(parts)


def forget(memory: Memory, target: str) -> None:
    """Delete one memory, chosen by its number or by words it contains."""
    number = target.removeprefix("#")
    if number.isdecimal():
        entry = memory.get(int(number))
        matches = [entry] if entry else []
    elif target.strip(" .!"):
        matches = memory.search(target)
    else:
        print("Use: /forget <words from the memory>")
        return

    if not matches:
        print("No matching memory found.")
    elif len(matches) > 1:
        print("Several memories match. Type /forget and one number:")
        for entry in matches:
            print(f"  {entry.id}. {entry.content}")
    else:
        try:
            memory.delete(matches[0].id)
        except sqlite3.Error as error:
            print(f"Could not delete memory: {error}")
        else:
            print(f"Forgot: {matches[0].content}")


def chat(
    runner: asyncio.Runner,
    conversation: Conversation,
    assistant: Assistant,
    memory: Memory,
) -> None:
    print("Chat with Zara. Type 'exit' to quit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "exit":
            return
        if not user_input:
            continue
        command, _, argument = user_input.partition(" ")
        if command.lower() == "/forget":
            forget(memory, argument.strip())
            continue

        try:
            messages = conversation.request(user_input)
            answer = runner.run(reply(assistant, messages))
        except GeminiConfigError as error:
            print(f"\nSetup error: {error}")
            return
        except Exception as error:
            print(f"\nError: {error}")
            continue

        if answer.strip():
            conversation.add_exchange(user_input, answer)
        else:
            print("No reply received. Try rephrasing.")
        if assistant.warning:
            print(assistant.warning)


def main() -> None:
    try:
        memory = Memory()
    except (sqlite3.Error, OSError) as error:
        print(f"Memory error: {error}")
        return

    with memory, asyncio.Runner() as runner, Conversation() as conversation:
        try:
            chat(runner, conversation, Assistant(memory), memory)
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
