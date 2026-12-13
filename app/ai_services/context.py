from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.ai_services.tools import TOOL_DISPATCH
from app.media.models import MediaAsset
from app.meta_integration.models import SocialAccount
from app.tasks.models import Task
from app.users.context_models import UserContext
from app.users.models import User

# Hand-maintained — shrink this as each capability actually ships (see the
# plan's phases). `tools_available` below is *not* hand-maintained: it's
# derived straight from TOOL_DISPATCH so it can never drift from what's
# actually callable.
CAPABILITY_GAPS = [
    {"capability": "get_page_insights", "status": "not_implemented"},
]
PENDING_MAX_AGE = timedelta(hours=24)


def _confidence(sample_count: int) -> str:
    """Derived from sample_count rather than stored — a stored confidence
    field could drift out of sync with how much signal actually backs it."""
    if sample_count == 0:
        return "none"
    if sample_count < 5:
        return "low"
    if sample_count < 15:
        return "medium"
    return "high"


def build_user_context(db: Session, user: User) -> dict:
    """Assembles the manifest injected into the system prompt: what the
    user has connected, what Claude can actually call, and what's been
    learned about them so far. Read-only — never creates a UserContext row
    (tools.py's _get_or_create_user_context does that the first time a tool
    actually needs to write to it)."""
    accounts = db.query(SocialAccount).filter(SocialAccount.user_id == user.id).all()
    connected_accounts: dict[str, list[dict]] = {}
    for account in accounts:
        connected_accounts.setdefault(account.platform, []).append(
            {
                "account_id": str(account.id),
                "name": account.name,
                "status": account.status,
            }
        )

    context = db.query(UserContext).filter(UserContext.user_id == user.id).first()
    if context is None:
        settings_block = {
            "auto_publish_without_confirmation": False,
            "preferred_caption_length": None,
            "prefers_emoji": None,
            "timezone": None,
        }
        avoid_topics: list[str] = []
        brand_voice = {"value": None, "sample_count": 0, "confidence": "none"}
        content_pillars = {"value": [], "sample_count": 0, "confidence": "none"}
    else:
        settings_block = {
            "auto_publish_without_confirmation": context.auto_publish_without_confirmation,
            "preferred_caption_length": context.preferred_caption_length,
            "prefers_emoji": context.prefers_emoji,
            "timezone": context.timezone,
        }
        avoid_topics = context.avoid_topics or []
        brand_voice = {
            "value": context.brand_voice,
            "sample_count": context.brand_voice_sample_count,
            "confidence": _confidence(context.brand_voice_sample_count),
        }
        content_pillars = {
            "value": context.content_pillars or [],
            "sample_count": context.content_pillars_sample_count,
            "confidence": _confidence(context.content_pillars_sample_count),
        }

    # Posts waiting for the user's yes. The voice client (ElevenLabs) resends
    # only the spoken text each turn, never tool results — without this the
    # task_id from publish_post is gone by the time the user says "yes".
    pending = (
        db.query(Task)
        .filter(
            Task.user_id == user.id,
            Task.status == "pending_confirmation",
            Task.created_at > datetime.now(timezone.utc) - PENDING_MAX_AGE,
        )
        .order_by(Task.created_at.desc())
        .limit(5)
        .all()
    )
    pending_posts = [
        {
            "task_id": str(t.id),
            "type": t.task_type,
            "account_id": str(t.social_account_id) if t.social_account_id else None,
            "text": ((t.input_params or {}).get("message")
                     or (t.input_params or {}).get("caption") or "")[:300],
            "scheduled_for": t.scheduled_for.isoformat() if t.scheduled_for else None,
            "created_at": t.created_at.isoformat(),
        }
        for t in pending
    ]

    return {
        "connected_accounts": connected_accounts,
        "pending_posts_awaiting_confirmation": pending_posts,
        "tools_available": sorted(TOOL_DISPATCH.keys()),
        "capability_gaps": CAPABILITY_GAPS,
        "settings": settings_block,
        "guardrails": {"avoid_topics": avoid_topics},
        "brand_voice": brand_voice,
        "content_pillars": content_pillars,
        "content_library": {
            "draft_count": db.query(MediaAsset)
            .filter(MediaAsset.user_id == user.id, MediaAsset.status == "draft")
            .count(),
            "scheduled_count": db.query(MediaAsset)
            .filter(MediaAsset.user_id == user.id, MediaAsset.status == "scheduled")
            .count(),
        },
    }
