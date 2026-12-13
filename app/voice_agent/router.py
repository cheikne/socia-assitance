import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.ai_services.chat import generate_reply
from app.ai_services.context import build_user_context
from app.ai_services.router import _flatten_content_blocks
from app.ai_services.tools import TOOL_DISPATCH
from app.conversations.models import Conversation, Message
from app.core.database import SessionLocal, get_db
from app.core.security import verify_service_token
from app.users.models import User
from app.voice_agent.schemas import OpenAIChatCompletionRequest
from app.voice_agent.translate import (
    openai_messages_to_anthropic_history,
    stream_openai_chunks,
)

router = APIRouter(prefix="/voice-agent", tags=["voice_agent"])
logger = logging.getLogger(__name__)


def get_voice_agent_user(
    authorization: str | None = Header(default=None),
    token: str | None = None,
    db: Session = Depends(get_db),
) -> User:
    """Auth for server-to-server callers (currently ElevenLabs' Custom LLM
    config). ElevenLabs' Server URL field is just a base URL it appends
    /chat/completions to itself — no room for a query string there — so the
    real path is its "API Key" field, sent as a standard Authorization:
    Bearer header (this whole contract mimics OpenAI's API, which uses that
    convention). The query param is kept as a fallback for any other
    caller/manual testing."""
    raw_token = token
    if authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization[len("bearer ") :].strip()
    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing token"
        )
    user_id = verify_service_token(raw_token, expected_purpose="voice_agent")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token"
        )
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token"
        )
    return user


@router.post("/chat/completions")
def voice_agent_completions(
    payload: OpenAIChatCompletionRequest,
    current_user: User = Depends(get_voice_agent_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """OpenAI Chat Completions-shaped endpoint for ElevenLabs' Custom LLM
    integration. Reuses the exact same tool-calling loop as /api/ai/chat
    (see app/ai_services/router.py) — all tool calls resolve fully
    server-side, ElevenLabs only ever sees the final text reply, never a
    tool_use/tool_call.

    Persistence: ElevenLabs, not our DB, holds the running transcript for a
    live session (it resends the full history every turn), so there's no
    conversation_id to key off of. A history of length <=1 means this is
    the first real completion of a brand new ElevenLabs session (their
    session always starts from zero), so that's when a new Conversation
    row is created; every later turn in the same session attaches to
    whichever Conversation this user touched most recently. That's safe
    because a new ElevenLabs session never arrives with history <= 1 more
    than once, and nothing else plausibly updates this single user's
    Conversation.updated_at mid-call. Only the single newest user message
    and the freshly generated turns are written each call — the rest of
    `history` was already persisted on earlier turns of this same session."""
    history = openai_messages_to_anthropic_history(payload.messages)

    # TEMP DEBUG (remove once the len(history)<=1 "new session" heuristic is
    # confirmed/fixed against real ElevenLabs payloads): a misattribution bug
    # was reported where a new voice session's turns got saved onto an old,
    # unrelated Conversation instead of a fresh one — need to see the exact
    # raw shape ElevenLabs sends on the very first real call of a session.
    print(
        "[voice-agent-debug] raw_messages="
        f"{[(m.role, m.content) for m in payload.messages]} "
        f"history_len={len(history)} extra={payload.model_extra}"
    )

    # Claude + tools take several seconds, and ElevenLabs retries the turn
    # (then hangs up) if nothing comes back quickly. So the response starts
    # streaming at once and the turn runs in a worker thread with its own DB
    # session (the request's session closes when this function returns).
    user_id = current_user.id
    return StreamingResponse(
        stream_openai_chunks(
            lambda: _run_turn(user_id, history), model=payload.model or "claude"
        ),
        media_type="text/event-stream",
    )


def _run_turn(user_id, history: list[dict]) -> str:
    with SessionLocal() as db:
        current_user = db.get(User, user_id)
        try:
            return _run_turn_in(db, current_user, history)
        except Exception:
            db.rollback()
            logger.exception("voice turn crashed")
            return "Sorry, something went wrong on my side. Could you say that again?"


def _run_turn_in(db: Session, current_user: User, history: list[dict]) -> str:
    conversation: Conversation | None = None
    if len(history) > 1:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.user_id == current_user.id)
            .order_by(Conversation.updated_at.desc())
            .first()
        )
    if conversation is None:
        conversation = Conversation(user_id=current_user.id)
        db.add(conversation)
        db.flush()

    if history and history[-1]["role"] == "user":
        db.add(
            Message(
                conversation_id=conversation.id,
                role="user",
                content=history[-1]["content"],
            )
        )

    def execute_tool(name: str, tool_input: dict) -> dict:
        # Savepoint per tool: a DB error inside one tool rolls back only that
        # tool, instead of poisoning the transaction and losing the whole turn.
        with db.begin_nested():
            return TOOL_DISPATCH[name](db, current_user, tool_input)

    started = time.monotonic()
    last_user = history[-1]["content"] if history and history[-1]["role"] == "user" else ""
    logger.info("voice turn ← %r", str(last_user)[:120])
    user_context = build_user_context(db, current_user)
    reply, turns = generate_reply(history, execute_tool, user_context)
    # ElevenLabs gives up (and may say something on its own) when this is slow
    # — compare with the soft-timeout setting in the agent's dashboard.
    logger.info("voice turn → %.1fs, %d tool round(s): %r",
                time.monotonic() - started, len(turns) // 2, reply[:120])

    for turn in turns:
        db.add(
            Message(
                conversation_id=conversation.id,
                role=turn["role"],
                content=_flatten_content_blocks(turn["content"]),
                content_blocks=turn["content"],
            )
        )
    conversation.updated_at = datetime.now(timezone.utc)
    db.commit()
    return reply
