import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.ai_services.chat import generate_reply
from app.ai_services.context import build_user_context
from app.ai_services.schemas import ChatRequest, ChatResponse
from app.ai_services.tools import TOOL_DISPATCH
from app.auth.dependencies import get_current_user
from app.conversations.models import Conversation, Message
from app.core.database import get_db
from app.users.models import User

router = APIRouter(prefix="/ai", tags=["ai_services"])


def _flatten_content_blocks(blocks: list[dict]) -> str:
    parts = []
    for block in blocks:
        if block["type"] == "text":
            parts.append(block["text"])
        elif block["type"] == "tool_use":
            parts.append(f"[calling {block['name']}]")
        elif block["type"] == "tool_result":
            parts.append("[tool result]")
    return "\n".join(parts)


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    if payload.conversation_id is not None:
        conversation = (
            db.query(Conversation)
            .filter(
                Conversation.id == payload.conversation_id,
                Conversation.user_id == current_user.id,
            )
            .first()
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found"
            )
    else:
        conversation = Conversation(user_id=current_user.id)
        db.add(conversation)
        db.flush()

    history = [
        {"role": m.role, "content": m.content_blocks if m.content_blocks is not None else m.content}
        for m in db.query(Message)
        .filter(Message.conversation_id == conversation.id)
        .order_by(Message.seq)
        .all()
    ]
    history.append({"role": "user", "content": payload.message})

    db.add(Message(conversation_id=conversation.id, role="user", content=payload.message))

    def execute_tool(name: str, tool_input: dict) -> dict:
        # Savepoint per tool: a DB error inside one tool rolls back only that
        # tool, instead of poisoning the transaction and losing the whole turn.
        with db.begin_nested():
            return TOOL_DISPATCH[name](db, current_user, tool_input)

    user_context = build_user_context(db, current_user)

    t7 = time.monotonic()
    print("[voice-timing] T7_claude_generate_start")
    reply, turns = generate_reply(history, execute_tool, user_context)
    print(f"[voice-timing] T7b_claude_generate_done elapsed={(time.monotonic() - t7) * 1000:.0f}ms")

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

    return ChatResponse(reply=reply, conversation_id=conversation.id)
