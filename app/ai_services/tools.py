import logging
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.media.models import MediaAsset
from app.meta_integration import graph_client
from app.meta_integration.models import SocialAccount
from app.post_timing import service as post_timing
from app.tasks.models import Task
from app.users.context_models import UserContext, get_or_create_user_context
from app.users.models import User

logger = logging.getLogger(__name__)
MAX_SCHEDULE_AHEAD = timedelta(days=60)


def list_connected_accounts(db: Session, current_user: User, tool_input: dict) -> dict:
    accounts = (
        db.query(SocialAccount).filter(SocialAccount.user_id == current_user.id).all()
    )
    return {
        "accounts": [
            {
                "id": str(account.id),
                "platform": account.platform,
                "name": account.name,
                "status": account.status,
            }
            for account in accounts
        ]
    }


def _reinforce_learned_profile(db: Session, user_id: uuid.UUID) -> None:
    """Very lightweight reinforcement: each successful publish that wasn't
    corrected is one more data point that today's brand_voice/
    content_pillars still hold. Doesn't invent new values by analyzing the
    caption text — that's real extraction work, deliberately deferred (see
    the plan). Only reinforces a trait that's already been set by
    update_learned_preference; a null value never gains samples on its own."""
    context = db.query(UserContext).filter(UserContext.user_id == user_id).first()
    if context is None:
        return
    if context.brand_voice:
        context.brand_voice_sample_count += 1
    if context.content_pillars:
        context.content_pillars_sample_count += 1
    db.flush()


def _execute_publish(db: Session, task: Task, account: SocialAccount, message: str) -> dict:
    task.status = "running"
    try:
        result = graph_client.publish_text_post(
            account.external_account_id, account.access_token, message
        )
        task.status = "succeeded"
    except Exception as exc:
        logger.warning("publish_post task %s failed: %s", task.id, exc)
        result = {"error": str(exc)}
        task.status = "failed"
        _flag_dead_token(account, exc, result)

    task.result = result
    task.completed_at = datetime.now(timezone.utc)
    if task.status == "succeeded":
        _reinforce_learned_profile(db, task.user_id)
        _record_publication(db, task, account, result.get("id") or result.get("post_id"))
    db.flush()
    return result


def _flag_dead_token(account: SocialAccount, exc: Exception, result: dict) -> None:
    """Mark the account so the agent's context shows it needs reconnecting
    (status is listed in connected_accounts) instead of every later publish
    failing the same way."""
    if isinstance(exc, graph_client.GraphAPIError) and exc.token_invalid:
        account.status = "reconnect_required"
        result["action_needed"] = (
            "The user must reconnect this account in the app (disconnect and "
            "connect it again) — the saved Meta token is no longer valid."
        )


def _record_publication(db: Session, task: Task, account: SocialAccount, external_id: str | None) -> None:
    """Hand the published post to the posting-time learner (48h later its
    likes/comments update this account's bandit). Never lets a learning
    problem affect the publish itself."""
    try:
        post_timing.mark_published(db, task, account, external_id, task.user_id)
    except Exception:
        logger.exception("post_timing.mark_published failed for task %s", task.id)


def _public_media_url(asset: MediaAsset) -> str | None:
    """Absolute URL Meta's Graph API can fetch — None if this backend
    doesn't know its own public origin (e.g. local dev, nothing outside the
    machine could fetch it anyway) or the file's already gone."""
    settings = get_settings()
    if not settings.public_base_url or not asset.storage_path:
        return None
    filename = Path(asset.storage_path).name
    return f"{settings.public_base_url.rstrip('/')}/media-files/{filename}"


def _execute_media_publish(db: Session, task: Task, account: SocialAccount) -> dict:
    input_params = task.input_params or {}
    caption = input_params.get("caption", "")
    asset = (
        db.query(MediaAsset)
        .filter(MediaAsset.id == uuid.UUID(input_params["media_asset_id"]))
        .first()
    )
    if asset is None or not asset.storage_path:
        result = {"error": "Media asset not found or already removed."}
        task.status = "failed"
        task.result = result
        task.completed_at = datetime.now(timezone.utc)
        db.flush()
        return result

    task.status = "running"
    try:
        media_url = _public_media_url(asset)
        if media_url is None:
            raise RuntimeError(
                "PUBLIC_BASE_URL isn't configured on this backend, so there's "
                "no fetchable URL to hand Meta for this media."
            )
        if not Path(asset.storage_path).is_file():
            raise RuntimeError(
                "The media file is no longer on the server (lost in an earlier "
                "redeploy?) — ask the user to upload it again in the Media Library."
            )
        logger.info(
            "publish_media task %s: %s %s → %s, url=%s (%d bytes)",
            task.id, asset.media_type, asset.id, account.platform, media_url,
            Path(asset.storage_path).stat().st_size,
        )

        if account.platform == "facebook":
            if asset.media_type == "image":
                api_result = graph_client.publish_photo(
                    account.external_account_id, account.access_token, media_url, caption
                )
            else:
                api_result = graph_client.publish_video(
                    account.external_account_id, account.access_token, media_url, caption
                )
            published_id = api_result.get("id") or api_result.get("post_id")
        else:  # instagram
            container_id = graph_client.create_media_container(
                account.external_account_id,
                account.access_token,
                media_url,
                caption,
                asset.media_type,
            )
            if asset.media_type == "video":
                status_code = graph_client.wait_for_container_ready(
                    container_id, account.access_token
                )
                if status_code != "FINISHED":
                    raise RuntimeError(
                        f"Instagram hasn't finished processing this video yet "
                        f"(status={status_code}) — try confirming again shortly."
                    )
            api_result = graph_client.publish_media_container(
                account.external_account_id, account.access_token, container_id
            )
            published_id = api_result.get("id")

        task.status = "succeeded"
        asset.status = "posted"
        asset.published_external_id = published_id
        asset.social_account_id = account.id
        # Meta hosts it from here — see get_post_details. Never delete on a
        # failed/pending publish (the except branch below skips this).
        Path(asset.storage_path).unlink(missing_ok=True)
        logger.info("publish_media task %s succeeded: %s", task.id, api_result)
        result = api_result
    except Exception as exc:
        logger.warning("publish_media task %s (%s) failed: %s", task.id, account.platform, exc)
        result = {"error": str(exc)}
        task.status = "failed"
        asset.status = "failed"
        _flag_dead_token(account, exc, result)

    task.result = result
    task.completed_at = datetime.now(timezone.utc)
    if task.status == "succeeded":
        _reinforce_learned_profile(db, task.user_id)
        _record_publication(db, task, account, published_id)
    db.flush()
    return result


def _parse_schedule(db: Session, user: User, value: str | None) -> tuple[datetime | None, str | None]:
    """ISO 8601 time → aware datetime (a time without offset is read in the
    user's timezone). Returns (datetime, None) or (None, error message)."""
    if not value:
        return None, None
    try:
        when = datetime.fromisoformat(value)
    except ValueError:
        return None, f"scheduled_for '{value}' is not an ISO 8601 date-time."
    if when.tzinfo is None:
        when = when.replace(tzinfo=ZoneInfo(post_timing.user_timezone(db, user.id)))
    now = datetime.now(timezone.utc)
    if when <= now + timedelta(minutes=2):
        return None, None  # in the past / right now → publish immediately
    if when > now + MAX_SCHEDULE_AHEAD:
        return None, "scheduled_for is more than 60 days ahead."
    return when, None


def _schedule_or_publish(db: Session, task: Task, account: SocialAccount, run) -> dict:
    """Publish now, or park the task as 'scheduled' for the worker."""
    if task.scheduled_for and task.scheduled_for > datetime.now(timezone.utc):
        task.status = "scheduled"
        result = {
            "status": "scheduled",
            "task_id": str(task.id),
            "scheduled_for": task.scheduled_for.isoformat(),
            "message": "Scheduled — it will be published automatically at that time.",
        }
        task.result = result
        db.flush()
        return result
    return run()


def run_scheduled_task(db: Session, task: Task) -> dict:
    """Used by the scheduler worker for a task whose time has come."""
    account = db.query(SocialAccount).filter(SocialAccount.id == task.social_account_id).first()
    if account is None:
        task.status = "failed"
        task.result = {"error": "The account for this task is no longer connected."}
        task.completed_at = datetime.now(timezone.utc)
        db.flush()
        return task.result
    if task.task_type == "publish_media":
        return _execute_media_publish(db, task, account)
    return _execute_publish(db, task, account, (task.input_params or {}).get("message", ""))


def suggest_post_time(db: Session, current_user: User, tool_input: dict) -> dict:
    account = (
        db.query(SocialAccount)
        .filter(SocialAccount.id == tool_input.get("social_account_id"),
                SocialAccount.user_id == current_user.id)
        .first()
    )
    if account is None:
        return {"error": "Connected account not found for this account id."}
    content_type = tool_input.get("content_type", "photo")
    if content_type not in post_timing.CONTENT_FORMATS:
        return {"error": f"content_type must be one of {sorted(post_timing.CONTENT_FORMATS)}."}

    tz_input = tool_input.get("timezone")
    tz = post_timing.valid_timezone(tz_input)
    if tz_input and tz is None:
        return {"error": f"Unknown timezone '{tz_input}'. Use an IANA name like 'Europe/Paris'."}
    if tz:  # remember it for next time
        get_or_create_user_context(db, current_user.id).timezone = tz
    else:
        tz = post_timing.user_timezone(db, current_user.id)
    result = post_timing.suggest(db, current_user.id, account, content_type, tz)
    if tz == "UTC" and not tz_input:
        result["note"] = "Times are in UTC because the user's timezone is unknown — ask for it and call again."
    return result


def publish_post(db: Session, current_user: User, tool_input: dict) -> dict:
    task = Task(
        user_id=current_user.id,
        task_type="publish_post",
        status="pending",
        input_params=tool_input,
    )
    db.add(task)
    db.flush()

    account = (
        db.query(SocialAccount)
        .filter(
            SocialAccount.id == tool_input.get("social_account_id"),
            SocialAccount.user_id == current_user.id,
            SocialAccount.platform == "facebook",
        )
        .first()
    )
    if account is None:
        result = {"error": "Facebook Page not found for this account id."}
        task.status = "failed"
        task.result = result
        task.completed_at = datetime.now(timezone.utc)
        return result

    task.social_account_id = account.id
    scheduled_for, error = _parse_schedule(db, current_user, tool_input.get("scheduled_for"))
    if error:
        task.status, task.result = "failed", {"error": error}
        task.completed_at = datetime.now(timezone.utc)
        return task.result
    task.scheduled_for = scheduled_for
    post_timing.record_choice(db, tool_input.get("suggestion_id"), task, account, scheduled_for)

    user_context = get_or_create_user_context(db, current_user.id)
    if not user_context.auto_publish_without_confirmation:
        # Doesn't call the Graph API at all yet — the only way this task
        # actually publishes is a separate confirm_pending_task call, which
        # re-checks this exact status. That's the enforcement: it doesn't
        # depend on Claude having asked the user first, only on this branch
        # never running until confirm_pending_task runs it.
        task.status = "pending_confirmation"
        result = {
            "status": "pending_confirmation",
            "task_id": str(task.id),
            "scheduled_for": scheduled_for.isoformat() if scheduled_for else None,
            "message": (
                "Not published yet. Show the user the exact text (and the scheduled "
                "time, if any) and get their explicit yes, then call "
                "confirm_pending_task with this task_id."
            ),
        }
        task.result = result
        # The session doesn't autoflush (see core/database.py) — without an
        # explicit flush here, a confirm_pending_task call re-checking this
        # exact status within the same session/transaction (e.g. if the
        # model ever called both tools in one turn, despite being told not
        # to) would still see the pre-update DB row and reject it.
        db.flush()
        return result

    return _schedule_or_publish(
        db, task, account, lambda: _execute_publish(db, task, account, tool_input["message"]))


def confirm_pending_task(db: Session, current_user: User, tool_input: dict) -> dict:
    task = (
        db.query(Task)
        .filter(
            Task.id == tool_input.get("task_id"),
            Task.user_id == current_user.id,
            Task.status == "pending_confirmation",
        )
        .first()
    )
    if task is None:
        return {
            "error": "No pending task found for that task_id — it may already "
            "be confirmed, or the id is wrong."
        }

    account = (
        db.query(SocialAccount)
        .filter(
            SocialAccount.id == task.social_account_id,
            SocialAccount.user_id == current_user.id,
        )
        .first()
    )
    if account is None:
        result = {"error": "The account for this task is no longer connected."}
        task.status = "failed"
        task.result = result
        task.completed_at = datetime.now(timezone.utc)
        return result

    if task.task_type == "publish_media":
        return _schedule_or_publish(db, task, account, lambda: _execute_media_publish(db, task, account))

    message = (task.input_params or {}).get("message", "")
    return _schedule_or_publish(db, task, account, lambda: _execute_publish(db, task, account, message))


def publish_media(db: Session, current_user: User, tool_input: dict) -> dict:
    task = Task(
        user_id=current_user.id,
        task_type="publish_media",
        status="pending",
        input_params=tool_input,
    )
    db.add(task)
    db.flush()

    account = (
        db.query(SocialAccount)
        .filter(
            SocialAccount.id == tool_input.get("social_account_id"),
            SocialAccount.user_id == current_user.id,
            SocialAccount.platform.in_(("facebook", "instagram")),
        )
        .first()
    )
    if account is None:
        result = {"error": "Connected Facebook/Instagram account not found for this account id."}
        task.status = "failed"
        task.result = result
        task.completed_at = datetime.now(timezone.utc)
        return result

    asset = (
        db.query(MediaAsset)
        .filter(
            MediaAsset.id == tool_input.get("media_asset_id"),
            MediaAsset.user_id == current_user.id,
        )
        .first()
    )
    if asset is None or asset.status not in ("draft", "failed"):
        result = {
            "error": "Media asset not found, or not in a publishable state "
            "(see list_media_assets for current status)."
        }
        task.status = "failed"
        task.result = result
        task.completed_at = datetime.now(timezone.utc)
        return result

    task.social_account_id = account.id
    scheduled_for, error = _parse_schedule(db, current_user, tool_input.get("scheduled_for"))
    if error:
        task.status, task.result = "failed", {"error": error}
        task.completed_at = datetime.now(timezone.utc)
        return task.result
    task.scheduled_for = scheduled_for
    post_timing.record_choice(db, tool_input.get("suggestion_id"), task, account, scheduled_for)

    user_context = get_or_create_user_context(db, current_user.id)
    if not user_context.auto_publish_without_confirmation:
        task.status = "pending_confirmation"
        asset.status = "scheduled"
        result = {
            "status": "pending_confirmation",
            "task_id": str(task.id),
            "scheduled_for": scheduled_for.isoformat() if scheduled_for else None,
            "message": (
                "Not published yet. Show the user the exact caption (and the "
                "scheduled time, if any) and get their explicit yes, then call "
                "confirm_pending_task with this task_id."
            ),
        }
        task.result = result
        db.flush()
        return result

    if scheduled_for:
        asset.status = "scheduled"
    return _schedule_or_publish(db, task, account, lambda: _execute_media_publish(db, task, account))


def get_post_details(db: Session, current_user: User, tool_input: dict) -> dict:
    account = (
        db.query(SocialAccount)
        .filter(
            SocialAccount.id == tool_input.get("social_account_id"),
            SocialAccount.user_id == current_user.id,
        )
        .first()
    )
    if account is None:
        return {"error": "Connected account not found for this account id."}

    try:
        return graph_client.get_post_details(tool_input.get("post_id"), account.access_token)
    except Exception as exc:
        return {"error": str(exc)}


# "list"-kind fields replace the whole array (Claude is told to include
# existing entries it wants to keep); "scalar"-kind fields overwrite as-is.
LEARNED_PREFERENCE_FIELDS = {
    "brand_voice": "scalar",
    "preferred_caption_length": "scalar",
    "prefers_emoji": "scalar",
    "content_pillars": "list",
    "avoid_topics": "list",
}


def update_learned_preference(db: Session, current_user: User, tool_input: dict) -> dict:
    field = tool_input.get("field")
    if field not in LEARNED_PREFERENCE_FIELDS:
        return {"error": f"Unknown field '{field}'."}

    value = tool_input.get("value")
    context = get_or_create_user_context(db, current_user.id)

    setattr(context, field, value)
    if field == "brand_voice":
        context.brand_voice_sample_count += 1
    elif field == "content_pillars":
        context.content_pillars_sample_count += 1

    db.flush()
    return {"status": "saved", "field": field}


def list_media_assets(db: Session, current_user: User, tool_input: dict) -> dict:
    assets = (
        db.query(MediaAsset)
        .filter(MediaAsset.user_id == current_user.id)
        .order_by(MediaAsset.created_at.desc())
        .limit(20)
        .all()
    )
    return {
        "assets": [
            {
                "id": str(asset.id),
                "media_type": asset.media_type,
                "status": asset.status,
                "caption_draft": asset.caption_draft,
                "created_at": asset.created_at.isoformat(),
            }
            for asset in assets
        ]
    }


TOOL_DISPATCH = {
    "list_connected_accounts": list_connected_accounts,
    "publish_post": publish_post,
    "confirm_pending_task": confirm_pending_task,
    "update_learned_preference": update_learned_preference,
    "list_media_assets": list_media_assets,
    "publish_media": publish_media,
    "get_post_details": get_post_details,
    "suggest_post_time": suggest_post_time,
}
