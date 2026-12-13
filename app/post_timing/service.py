"""Post-timing policy in the app (milestone 3, docs/rl_spec.md §10).

The policy chosen from the experiments: a per-account **LinUCB** bandit
(slot × format value, warm-started from the population prior) plus a
**threshold** (only recommend slots at least as good as the account's
average slot). Claude calls `suggest`, presents the options and asks the
user; the publish tools then record what was chosen; the scheduler worker
publishes and, 48h later, `collect_rewards` reads likes/comments from Meta
and updates the account's bandit — so every post makes the next suggestion
better, including posts the user timed themselves.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
from sqlalchemy.orm import Session

from app.meta_integration import graph_client
from app.meta_integration.models import SocialAccount
from app.post_timing.models import PostDecision, PostingPolicy
from app.rl.actions import BLOCK_NAMES, N_ACTIONS, N_BLOCKS, encode, format_mask
from app.rl.agents.linear import LinearUCB
from app.rl.prior import load_prior, prior_source
from app.rl.sim.bandit_env import Context
from app.tasks.models import Task
from app.users.context_models import UserContext

logger = logging.getLogger(__name__)

ALPHA = 0.1             # LinUCB exploration (tuned range on calibrated params: 0.05–0.5)
THRESHOLD = 1.0         # recommend slots ≥ THRESHOLD × the account's average slot
N_OPTIONS = 3
HORIZON_DAYS = 7
REWARD_DELAY = timedelta(hours=48)
GIVE_UP_AFTER = timedelta(days=7)
SUGGESTED_HOUR = {0: 3, 1: 9, 2: 15, 3: 21}  # middle of each 6h block

# Content the app can publish → the bandit's two formats.
CONTENT_FORMATS = {"text": 0, "photo": 0, "carousel": 0, "video": 0, "reel": 1, "short_video": 1}
FORMAT_NAMES = ("standard post", "short video")
DAY_NAMES_FULL = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_Z = np.zeros(2)  # post features are unknown when timing is decided


def _ctx() -> Context:
    return Context(t=0, z=_Z, mask=format_mask(None))


# ---- timezone ----------------------------------------------------------------------


def user_timezone(db: Session, user_id: uuid.UUID) -> str:
    ctx = db.query(UserContext).filter(UserContext.user_id == user_id).first()
    return (ctx.timezone if ctx and ctx.timezone else None) or "UTC"


def valid_timezone(name: str | None) -> str | None:
    if not name:
        return None
    try:
        ZoneInfo(name)
        return name
    except (ZoneInfoNotFoundError, ValueError):
        return None


def slot_of(moment: datetime, tz: str) -> int:
    local = moment.astimezone(ZoneInfo(tz))
    return local.weekday() * N_BLOCKS + local.hour // 6


# ---- policy state ----------------------------------------------------------------------


def get_or_create_policy(db: Session, account: SocialAccount) -> tuple[PostingPolicy, LinearUCB]:
    row = db.get(PostingPolicy, account.id)
    model = LinearUCB(ALPHA)
    if row is None:
        prior = load_prior()
        for action in range(N_ACTIONS):  # one pseudo-post per action
            model.update(_ctx(), action, float(prior[action]))
        row = PostingPolicy(social_account_id=account.id, state=model.state_dict(),
                            reward_sum=0.0, n_rewards=0, prior_source=prior_source()[:100])
        db.add(row)
        db.flush()
    else:
        model.load_state_dict(row.state)
    return row, model


def _action_values(model: LinearUCB) -> tuple[np.ndarray, np.ndarray]:
    Phi = model.phi(_Z)
    mean = Phi @ model.theta
    width = np.sqrt(np.einsum("ij,jk,ik->i", Phi, model.A_inv, Phi))
    return mean, width


# ---- suggest -------------------------------------------------------------------------------


def upcoming_blocks(now: datetime, tz: str, days: int = HORIZON_DAYS) -> list[dict]:
    """The next `days` × 4 time blocks in the user's timezone. The current
    block counts only if ≥ 45 min of it remain (suggested: in 10 minutes)."""
    zone = ZoneInfo(tz)
    local_now = now.astimezone(zone)
    block = local_now.hour // 6
    current_start = local_now.replace(hour=block * 6, minute=0, second=0, microsecond=0)
    blocks = []
    for k in range(days * N_BLOCKS + 1):
        start = current_start + timedelta(hours=6 * k)
        end = start + timedelta(hours=6)
        if k == 0:
            if end - local_now < timedelta(minutes=45):
                continue
            suggested = local_now + timedelta(minutes=10)
        else:
            suggested = start.replace(hour=SUGGESTED_HOUR[start.hour // 6])
        blocks.append({"slot": start.weekday() * N_BLOCKS + start.hour // 6, "start": start, "end": end,
                       "suggested": suggested, "is_now": k == 0})
        if len(blocks) == days * N_BLOCKS:
            break
    return blocks


def suggest(db: Session, user_id: uuid.UUID, account: SocialAccount, content_type: str,
            tz: str, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    fmt = CONTENT_FORMATS[content_type]
    policy, model = get_or_create_policy(db, account)
    mean, width = _action_values(model)
    fmt_actions = [encode(s, fmt) for s in range(N_ACTIONS // 2)]
    average = float(mean[fmt_actions].mean())

    blocks = upcoming_blocks(now, tz)
    for b in blocks:
        a = encode(b["slot"], fmt)
        b.update(action=a, mean=float(mean[a]), ucb=float(mean[a] + ALPHA * width[a]),
                 width=float(width[a]))
    good = [b for b in blocks if b["mean"] >= THRESHOLD * average]
    ranked = sorted(good, key=lambda b: b["ucb"], reverse=True)
    if len(ranked) < N_OPTIONS:  # not enough good slots → fill with the best of the rest
        rest = sorted([b for b in blocks if b not in good], key=lambda b: b["ucb"], reverse=True)
        ranked += rest[: N_OPTIONS - len(ranked)]

    n_posts = policy.n_rewards
    options = []
    for rank, b in enumerate(ranked[:N_OPTIONS], 1):
        vs_avg = b["mean"] / average if average > 0 else 1.0
        options.append({
            "option": rank,
            "action": b["action"],
            "slot_label": f"{DAY_NAMES_FULL[b['start'].weekday()]} {BLOCK_NAMES[b['start'].hour // 6]}",
            "window": f"{b['start'].strftime('%a %d %b %H:%M')}–{b['end'].strftime('%H:%M')}",
            "suggested_time": b["suggested"].isoformat(timespec="minutes"),
            "expected_vs_average_slot": round(vs_avg, 2),
            "above_threshold": b in good,
            "is_now": b["is_now"],
        })
    now_block = next((b for b in blocks if b["is_now"]), None)

    decision = PostDecision(
        user_id=user_id, social_account_id=account.id, content_type=content_type, format_index=fmt,
        timezone=tz, options=options, status="suggested",
    )
    db.add(decision)
    db.flush()
    return {
        "suggestion_id": str(decision.id),
        "timezone": tz,
        "format": FORMAT_NAMES[fmt],
        "options": options,
        "posting_now_is_good": bool(now_block and now_block in good),
        "learned_from_posts": n_posts,
        "basis": ("general patterns from many creators (no results from this account yet)" if n_posts == 0
                  else f"this account's own results from {n_posts} post(s), plus general patterns"),
    }


# ---- choice / publication --------------------------------------------------------------------


def record_choice(db: Session, decision_id: str | None, task: Task, account: SocialAccount,
                  scheduled_for: datetime | None) -> None:
    """Called by the publish tools: link the suggestion to the task and log
    what was chosen. A choice that matches a suggested option is
    source='policy'; any other time is source='user'. Propensity is the
    probability the (deterministic) policy would have picked that action:
    1 for its top option, 0 otherwise."""
    decision = None
    if decision_id:
        try:
            decision = db.get(PostDecision, uuid.UUID(str(decision_id)))
        except ValueError:
            decision = None
        if decision and (decision.social_account_id != account.id or decision.task_id is not None):
            decision = None
    if decision is None:
        return
    when = scheduled_for or datetime.now(UTC)
    action = encode(slot_of(when, decision.timezone), decision.format_index)
    rank = next((o["option"] for o in (decision.options or []) if o["action"] == action), None)
    decision.task_id = task.id
    decision.chosen_action = action
    decision.chosen_rank = rank
    decision.source = "policy" if rank is not None else "user"
    decision.propensity = 1.0 if rank == 1 else 0.0
    decision.scheduled_for = scheduled_for
    decision.status = "chosen"
    db.flush()


def content_type_for_task(db: Session, task: Task, account: SocialAccount) -> str:
    if task.task_type == "publish_post":
        return "text"
    from app.media.models import MediaAsset
    asset_id = (task.input_params or {}).get("media_asset_id")
    asset = db.get(MediaAsset, uuid.UUID(asset_id)) if asset_id else None
    if asset is not None and asset.media_type == "video":
        return "reel" if account.platform == "instagram" else "video"
    return "photo"


def mark_published(db: Session, task: Task, account: SocialAccount, external_id: str | None,
                   user_id: uuid.UUID) -> None:
    """Every published post becomes a decision row — also posts the user
    timed without asking — so the bandit learns from all of them."""
    if not external_id:
        return
    now = datetime.now(UTC)
    decision = db.query(PostDecision).filter(PostDecision.task_id == task.id).first()
    if decision is None:
        content_type = content_type_for_task(db, task, account)
        tz = user_timezone(db, user_id)
        fmt = CONTENT_FORMATS[content_type]
        decision = PostDecision(
            user_id=user_id, social_account_id=account.id, task_id=task.id, content_type=content_type,
            format_index=fmt, timezone=tz, source="user", status="chosen",
            chosen_action=encode(slot_of(now, tz), fmt),
        )
        db.add(decision)
    decision.published_external_id = str(external_id)
    decision.published_at = now
    decision.status = "published"
    db.flush()


# ---- learning from outcomes ---------------------------------------------------------------------


def collect_rewards(db: Session, now: datetime | None = None) -> int:
    """For posts published ≥ 48h ago: read likes/comments and followers from
    Meta, compute the reward and update the account's bandit."""
    now = now or datetime.now(UTC)
    due = (
        db.query(PostDecision)
        .filter(PostDecision.status == "published", PostDecision.published_at <= now - REWARD_DELAY)
        .all()
    )
    done = 0
    for decision in due:
        account = db.get(SocialAccount, decision.social_account_id)
        if account is None:
            decision.status = "reward_failed"
            continue
        try:
            engagement = graph_client.get_post_engagement(
                account.platform, decision.published_external_id, account.access_token)
            followers = graph_client.get_follower_count(
                account.platform, account.external_account_id, account.access_token)
        except Exception:
            logger.exception("Could not read outcome of post %s", decision.published_external_id)
            if now - decision.published_at > GIVE_UP_AFTER:
                decision.status = "reward_failed"
            continue
        decision.likes, decision.comments, decision.followers = engagement["likes"], engagement["comments"], followers
        decision.reward = (engagement["likes"] + engagement["comments"]) / max(followers, 1)
        decision.rewarded_at = now
        decision.status = "rewarded"
        update_policy(db, account, decision.chosen_action, decision.reward)
        done += 1
    db.flush()
    return done


def update_policy(db: Session, account: SocialAccount, action: int, reward: float) -> None:
    policy, model = get_or_create_policy(db, account)
    policy.reward_sum += reward
    policy.n_rewards += 1
    usual = policy.reward_sum / policy.n_rewards
    model.update(_ctx(), action, reward / usual if usual > 0 else 1.0)
    policy.state = model.state_dict()
    db.flush()
