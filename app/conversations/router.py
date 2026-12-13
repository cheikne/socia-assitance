import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, selectinload

from app.auth.dependencies import get_current_user
from app.conversations.models import Conversation, Message
from app.conversations.schemas import (
    ConversationCreate,
    ConversationDetailResponse,
    ConversationResponse,
    MessageResponse,
)
from app.core.database import get_db
from app.users.models import User

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _display_messages(messages: list[Message]) -> list[MessageResponse]:
    """Filters the internal tool-calling turns (tool_use/tool_result) that
    get persisted alongside real messages so Claude can replay full
    history — those aren't something the user said and shouldn't appear as
    chat bubbles. `content_blocks is None` marks a genuinely typed/spoken
    user message; every synthetic turn (see ai_services/router.py) always
    sets it.

    A single user message can drive several tool-calling loop iterations,
    each producing its own assistant Message row; only the *last* one's
    text is what generate_reply actually returned live (see chat.py), so
    only that one is kept here too — otherwise a reload would show
    "Let me check..." as its own bubble when it never appeared live."""
    display: list[MessageResponse] = []
    pending_reply: MessageResponse | None = None
    for m in messages:
        if m.content_blocks is None:
            if pending_reply is not None:
                display.append(pending_reply)
                pending_reply = None
            display.append(MessageResponse.model_validate(m))
            continue
        if m.role == "user":
            continue  # synthetic tool_result turn, not user input
        text = "\n".join(
            block["text"]
            for block in m.content_blocks
            if block.get("type") == "text" and block.get("text")
        )
        if text:
            pending_reply = MessageResponse(
                id=m.id, role=m.role, content=text, created_at=m.created_at
            )
    if pending_reply is not None:
        display.append(pending_reply)
    return display


@router.post("", response_model=ConversationResponse, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: ConversationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Conversation:
    conversation = Conversation(
        user_id=current_user.id,
        social_account_id=payload.social_account_id,
        title=payload.title,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


@router.get("", response_model=list[ConversationResponse])
def list_conversations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[Conversation]:
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == current_user.id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Conversation:
    conversation = (
        db.query(Conversation)
        .options(selectinload(Conversation.messages))
        .filter(
            Conversation.id == conversation_id,
            Conversation.user_id == current_user.id,
        )
        .first()
    )
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found"
        )
    return ConversationDetailResponse(
        id=conversation.id,
        social_account_id=conversation.social_account_id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=_display_messages(conversation.messages),
    )
