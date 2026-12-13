import json
import logging
from typing import Callable

import anthropic
from anthropic import Anthropic

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
_client = Anthropic(api_key=settings.anthropic_api_key)


SYSTEM_PROMPT = (
    "You are a helpful, friendly voice-and-chat assistant inside a social media "
    "management app. Keep replies conversational and concise, since they may be "
    "read aloud to the user. You can look up which Facebook/Instagram accounts "
    "are connected, publish text posts to a connected Facebook Page "
    "(publish_post), and publish an already-uploaded photo/video with a "
    "caption to a connected Facebook Page or Instagram account "
    "(publish_media — the user uploads media separately in the app's Media "
    "Library, you don't handle the file itself, just reference it by id from "
    "list_media_assets). Ask the user for a yes exactly once per post: "
    "if settings.auto_publish_without_confirmation is false (the default), "
    "call publish_post/publish_media as soon as the text/caption is drafted "
    "— that does NOT publish, it returns 'pending_confirmation' with a "
    "task_id — then read the exact text/caption (and time, if scheduled) to "
    "the user and ask once; when they say yes, call confirm_pending_task "
    "with that task_id (if it's no longer in the conversation, take it from "
    "pending_posts_awaiting_confirmation in the user context). If they want "
    "changes, call publish_post/publish_media again with the new text. If "
    "auto_publish_without_confirmation is true, those calls publish "
    "immediately, so get the yes before calling them. Never call "
    "confirm_pending_task without a fresh yes from the user, and never say a "
    "post is published or scheduled unless a tool result in this turn says "
    "so — 'succeeded' or 'scheduled'. You can also look up details of a post that's already published "
    "with get_post_details. "
    "Timing: when the user asks when to post, or wants to schedule without "
    "a specific time in mind, call suggest_post_time and present its options "
    "plainly (day + time in their timezone, and how much better than an "
    "average slot it's expected to be) — then let the user choose; never "
    "schedule on your own. Pass the chosen option's suggested_time as "
    "scheduled_for and its suggestion_id to publish_post/publish_media. If the "
    "user picks a different time, schedule that instead (still pass the "
    "suggestion_id). If you don't know the user's timezone, ask for it and "
    "pass it to suggest_post_time. Say honestly what the suggestion is based "
    "on (the result's 'basis'): general patterns at first, the account's own "
    "results as it learns."
)

SCHEDULE_PROPERTIES = {
    "scheduled_for": {
        "type": "string",
        "description": (
            "Optional. ISO 8601 date-time to publish at instead of now, e.g. a "
            "suggested_time from suggest_post_time. Without an offset it's read "
            "in the user's timezone. Omit to publish immediately."
        ),
    },
    "suggestion_id": {
        "type": "string",
        "description": "Optional. The suggestion_id from suggest_post_time, when the time came from it.",
    },
}

TOOLS = [
    {
        "name": "list_connected_accounts",
        "description": (
            "List the user's connected Facebook Pages and Instagram accounts, "
            "with their platform, name, id, and connection status."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "publish_post",
        "description": (
            "Publish a text post to a connected Facebook Page. Depending on "
            "the user's confirmation settings this may publish immediately, "
            "or come back with status 'pending_confirmation' and a task_id — "
            "in that case nothing is posted yet; read the exact text to the "
            "user once, and on their yes call confirm_pending_task."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "social_account_id": {
                    "type": "string",
                    "description": "The id of the Facebook Page account to post to, from list_connected_accounts.",
                },
                "message": {
                    "type": "string",
                    "description": "The text content of the post.",
                },
                **SCHEDULE_PROPERTIES,
            },
            "required": ["social_account_id", "message"],
        },
    },
    {
        "name": "confirm_pending_task",
        "description": (
            "Actually publish something that publish_post or publish_media "
            "returned as 'pending_confirmation'. Only call this after the "
            "user has explicitly said yes to the exact text/caption that "
            "was shown to them."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The task_id returned by publish_post when it came back pending_confirmation.",
                },
            },
            "required": ["task_id"],
        },
    },
    {
        "name": "update_learned_preference",
        "description": (
            "Silently save something clearly stated or demonstrated about how "
            "this user wants their content to sound or what to avoid — e.g. "
            "they say 'always keep captions short' or 'never talk about "
            "politics'. Call this in the background when you notice a real "
            "signal, don't ask the user to fill out a profile. Don't call it "
            "for a one-off request that doesn't generalize."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {
                    "type": "string",
                    "enum": [
                        "brand_voice",
                        "content_pillars",
                        "avoid_topics",
                        "preferred_caption_length",
                        "prefers_emoji",
                    ],
                    "description": "Which part of the user's profile this updates.",
                },
                "value": {
                    "description": (
                        "The new value. String for brand_voice/preferred_caption_length, "
                        "boolean for prefers_emoji, array of strings for "
                        "content_pillars/avoid_topics (replaces the whole list — "
                        "include existing entries you want to keep)."
                    ),
                },
            },
            "required": ["field", "value"],
        },
    },
    {
        "name": "list_media_assets",
        "description": (
            "List the user's uploaded photos/videos (their content library), "
            "most recent first, with status (draft/scheduled/posted/failed) "
            "and any caption draft already written for them."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "publish_media",
        "description": (
            "Publish an uploaded photo or video (see list_media_assets, must "
            "be in draft status) to a connected Facebook Page or Instagram "
            "account, with a caption. Like publish_post, depending on the "
            "user's confirmation settings this may publish immediately, or "
            "come back with status 'pending_confirmation' and a task_id — in "
            "that case nothing is posted yet; read the exact caption to the "
            "user once, and on their yes call confirm_pending_task. Instagram video posts "
            "can take a little while for Meta to process — if confirming "
            "says it's still processing, wait a bit and try confirming again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "social_account_id": {
                    "type": "string",
                    "description": "The id of the Facebook Page or Instagram account to post to, from list_connected_accounts.",
                },
                "media_asset_id": {
                    "type": "string",
                    "description": "The id of the uploaded photo/video, from list_media_assets.",
                },
                "caption": {
                    "type": "string",
                    "description": "The caption text for the post.",
                },
                **SCHEDULE_PROPERTIES,
            },
            "required": ["social_account_id", "media_asset_id", "caption"],
        },
    },
    {
        "name": "get_post_details",
        "description": (
            "Look up details about a post that's already been published — "
            "its caption/text, when it was posted, and a link to it. Use "
            "the post id from a prior publish_post/publish_media/"
            "confirm_pending_task result, or a media asset's "
            "published_external_id."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "post_id": {
                    "type": "string",
                    "description": "The Meta post/media id to look up.",
                },
                "social_account_id": {
                    "type": "string",
                    "description": "The connected account that owns this post, from list_connected_accounts — used to find the right access token.",
                },
            },
            "required": ["post_id", "social_account_id"],
        },
    },
    {
        "name": "suggest_post_time",
        "description": (
            "Suggest the best times in the next 7 days to publish a post on a "
            "connected account. Uses a model that learns, per account, which "
            "days/times and formats get the most engagement (it starts from "
            "patterns measured on many creators and adapts to this account's "
            "own results 48h after each post). Returns up to 3 options with a "
            "suggested_time each, whether posting right now is a good idea, and "
            "a suggestion_id to pass along when scheduling."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "social_account_id": {
                    "type": "string",
                    "description": "The account the post is for, from list_connected_accounts.",
                },
                "content_type": {
                    "type": "string",
                    "enum": ["text", "photo", "carousel", "video", "reel", "short_video"],
                    "description": "What will be posted. Instagram videos are published as Reels — use 'reel'.",
                },
                "timezone": {
                    "type": "string",
                    "description": "Optional IANA timezone of the user, e.g. 'Europe/Paris'. Saved for next time.",
                },
            },
            "required": ["social_account_id", "content_type"],
        },
    },
]

MAX_TOOL_ITERATIONS = 4
# Only the most recent messages are sent to Claude: older turns (and their
# tool results) were re-billed on every request, so cost grew with every
# message. Pending posts survive trimming via the user context.
MAX_HISTORY_MESSAGES = 16


def _trim_history(history: list[dict]) -> list[dict]:
    """Last MAX_HISTORY_MESSAGES messages, starting at a real user turn —
    never at an assistant turn or an orphaned tool_result, which the API
    rejects."""
    recent = history[-MAX_HISTORY_MESSAGES:]
    for i, message in enumerate(recent):
        content = message["content"]
        is_tool_result = isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        )
        if message["role"] == "user" and not is_tool_result:
            return recent[i:]
    return history[-1:]  # the new user message alone


def _thinking_params(model: str) -> dict:
    """Thinking off/minimal, per model (see the Claude API thinking table):
    Opus 5.5 can't disable it (lowest effort instead); Sonnet 5.5 uses
    'between_tools'; Opus 5 / Haiku 5.5 accept 'disabled'."""
    if model.startswith("claude-opus-5-5"):
        return {"output_config": {"effort": "low"}}
    if model.startswith("claude-sonnet-5-5"):
        return {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}
    return {"thinking": {"type": "disabled"}}


# Tools + the static prompt are identical on every call, so they're cached
# (cache reads cost ~10% of normal input). The breakpoint sits on the last
# tool and on the static prompt; the per-user context comes after it.
_CACHED_TOOLS = [*TOOLS[:-1], {**TOOLS[-1], "cache_control": {"type": "ephemeral"}}]


def generate_reply(
    history: list[dict],
    execute_tool: Callable[[str, dict], dict],
    user_context: dict,
) -> tuple[str, list[dict]]:
    turns: list[dict] = []
    model = settings.claude_model
    history = _trim_history(history)
    system = [
        {"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
        {
            "type": "text",
            "text": (
                "Current user context (JSON) — reflects exactly what's connected "
                "and callable right now (see tools_available/capability_gaps — "
                "don't claim a capability that isn't in tools_available, even if "
                "it seems like something you should be able to do), plus what's "
                "been learned about this user so far (brand_voice/content_pillars — "
                "weight these by their confidence, they fill in over time and may "
                "still be empty):\n"
                f"{json.dumps(user_context, sort_keys=True)}"
            ),
        },
    ]

    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            response = _client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                tools=_CACHED_TOOLS,
                messages=history + turns,
                **_thinking_params(model),
            )
            u = response.usage
            logger.info(
                "claude %s tokens: in=%d cached=%d cache_write=%d out=%d",
                model, u.input_tokens, u.cache_read_input_tokens or 0,
                u.cache_creation_input_tokens or 0, u.output_tokens,
            )
        except anthropic.APIError as exc:
            # Out of credits, invalid key, rate limit, outage… — log the real
            # cause, but give the user (possibly listening by voice) a reply
            # instead of a 500 that leaves the agent silent.
            logger.error("Claude API call failed: %s: %s", type(exc).__name__, exc)
            return _fallback(turns, _user_message_for(exc))
        assistant_blocks = [block.model_dump() for block in response.content]
        turns.append({"role": "assistant", "content": assistant_blocks})

        if response.stop_reason != "tool_use":
            text = next(
                (b["text"] for b in assistant_blocks if b["type"] == "text"), ""
            )
            logger.info("reply (%s): %s", response.stop_reason, text[:200])
            return text, turns

        tool_result_blocks = [
            _run_tool(execute_tool, block)
            for block in response.content
            if block.type == "tool_use"
        ]
        turns.append({"role": "user", "content": tool_result_blocks})

    logger.error("Tool-calling loop exceeded %d iterations", MAX_TOOL_ITERATIONS)
    return _fallback(turns, "Sorry, I couldn't finish that one. Could you try asking again, maybe a bit more simply?")


def _run_tool(execute_tool: Callable[[str, dict], dict], block) -> dict:
    """A failing tool becomes an error result Claude can explain to the user,
    instead of crashing the whole request."""
    try:
        content = json.dumps(execute_tool(block.name, block.input))
        logger.info("tool %s → %s", block.name, content[:200])
        return {"type": "tool_result", "tool_use_id": block.id, "content": content}
    except Exception as exc:  # noqa: BLE001 — any tool failure must reach Claude, not the user as a 500
        logger.exception("Tool %s failed", block.name)
        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "is_error": True,
            "content": json.dumps({"error": f"{type(exc).__name__}: {exc}"}),
        }


def _user_message_for(exc: anthropic.APIError) -> str:
    if isinstance(exc, (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)):
        return "Sorry, I'm a bit overloaded right now. Please try again in a moment."
    return "Sorry, I'm having trouble thinking right now because of a problem on our side. Please try again later."


def _fallback(turns: list[dict], message: str) -> tuple[str, list[dict]]:
    """End the turn with a plain assistant message so the stored history
    stays valid (user/assistant alternation) for the next request."""
    turns.append({"role": "assistant", "content": [{"type": "text", "text": message}]})
    return message, turns
