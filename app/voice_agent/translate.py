import json
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

from app.voice_agent.schemas import OpenAIChatMessage


def openai_messages_to_anthropic_history(messages: list[OpenAIChatMessage]) -> list[dict]:
    """generate_reply builds its own system string from SYSTEM_PROMPT +
    build_user_context, so any role="system" message (e.g. the agent's
    dashboard system prompt field, if ElevenLabs forwards it) is dropped
    rather than risking conflicting instructions. Anything that isn't a
    plain user/assistant text turn is dropped too — this app never emits
    tool_calls to ElevenLabs (see app/voice_agent/router.py), so a
    well-formed request should never actually contain any."""
    history: list[dict] = []
    for message in messages:
        if message.role not in ("user", "assistant") or not message.content:
            continue
        history.append({"role": message.role, "content": message.content})
    return history


KEEPALIVE_EVERY_S = 1.0


def stream_openai_chunks(produce_reply: Callable[[], str], model: str) -> Iterator[bytes]:
    """SSE in the OpenAI chunk format ElevenLabs' Custom LLM expects.

    The reply only exists once the whole tool-calling loop is done (several
    seconds), so: send the opening assistant chunk immediately, keep the
    connection visibly alive with empty content chunks while produce_reply
    runs in a thread, then send the full reply as one delta."""
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def frame(delta: dict, finish_reason: str | None) -> bytes:
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(chunk)}\n\n".encode()

    yield frame({"role": "assistant", "content": ""}, None)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(produce_reply)
        while True:
            try:
                reply_text = future.result(timeout=KEEPALIVE_EVERY_S)
                break
            except FuturesTimeout:
                # An empty content delta, not an SSE ": comment" line —
                # ElevenLabs reported "custom_llm generation failed" and its
                # parser may not skip comments; this is the exact shape of a
                # normal chunk.
                yield frame({"content": ""}, None)
    yield frame({"content": reply_text}, None)
    yield frame({}, "stop")
    yield b"data: [DONE]\n\n"
