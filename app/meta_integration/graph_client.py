import time

import httpx

from app.core.config import get_settings

settings = get_settings()

GRAPH_API_BASE = "https://graph.facebook.com/v21.0"


class GraphAPIError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code

    @property
    def token_invalid(self) -> bool:
        """Meta code 190: the saved token is dead (password change, security
        reset, app removed) — only reconnecting the account fixes it."""
        return self.code == 190


def _check(response: httpx.Response) -> None:
    """Like raise_for_status, but keeps Meta's own explanation (e.g. a
    missing permission or expired token) instead of a bare '400 Bad Request',
    so the agent can tell the user what's actually wrong. Never includes the
    URL, which can carry an access token."""
    if response.is_success:
        return
    try:
        err = response.json().get("error", {})
        detail = err.get("error_user_msg") or err.get("message") or response.text[:300]
        code = err.get("code")
    except ValueError:
        detail, code = response.text[:300], None
    raise GraphAPIError(f"Meta API error {response.status_code}"
                        f"{f' (code {code})' if code else ''}: {detail}", code)


def exchange_code_for_token(code: str) -> str:
    response = httpx.get(
        f"{GRAPH_API_BASE}/oauth/access_token",
        params={
            "client_id": settings.meta_app_id,
            "client_secret": settings.meta_app_secret,
            "redirect_uri": settings.meta_redirect_uri,
            "code": code,
        },
    )
    _check(response)
    return response.json()["access_token"]


def exchange_for_long_lived_token(short_lived_token: str) -> str:
    response = httpx.get(
        f"{GRAPH_API_BASE}/oauth/access_token",
        params={
            "grant_type": "fb_exchange_token",
            "client_id": settings.meta_app_id,
            "client_secret": settings.meta_app_secret,
            "fb_exchange_token": short_lived_token,
        },
    )
    _check(response)
    return response.json()["access_token"]


def get_user_pages(user_token: str) -> list[dict]:
    response = httpx.get(
        f"{GRAPH_API_BASE}/me/accounts",
        params={"access_token": user_token},
    )
    _check(response)
    return response.json().get("data", [])


def get_instagram_business_account(page_id: str, page_token: str) -> dict | None:
    response = httpx.get(
        f"{GRAPH_API_BASE}/{page_id}",
        params={
            "fields": "instagram_business_account{id,username}",
            "access_token": page_token,
        },
    )
    _check(response)
    return response.json().get("instagram_business_account")


def publish_text_post(page_id: str, page_access_token: str, message: str) -> dict:
    response = httpx.post(
        f"{GRAPH_API_BASE}/{page_id}/feed",
        data={"message": message, "access_token": page_access_token},
    )
    _check(response)
    return response.json()


def publish_photo(page_id: str, page_access_token: str, image_url: str, caption: str) -> dict:
    response = httpx.post(
        f"{GRAPH_API_BASE}/{page_id}/photos",
        data={"url": image_url, "caption": caption, "access_token": page_access_token},
    )
    _check(response)
    return response.json()


def publish_video(page_id: str, page_access_token: str, video_url: str, caption: str) -> dict:
    response = httpx.post(
        f"{GRAPH_API_BASE}/{page_id}/videos",
        data={
            "file_url": video_url,
            "description": caption,
            "access_token": page_access_token,
        },
    )
    _check(response)
    return response.json()


def create_media_container(
    ig_user_id: str,
    page_access_token: str,
    media_url: str,
    caption: str,
    media_type: str,
) -> str:
    """First step of Instagram's required two-step publish flow. `media_type`
    is 'image' or 'video' (video posts as a Reel — Meta's `IGTV`-style single
    video type is deprecated). Returns the new container's id; for video,
    wait_for_container_ready() must confirm it's FINISHED (Meta processes it
    asynchronously) before publish_media_container() will succeed."""
    params = {"caption": caption, "access_token": page_access_token}
    if media_type == "video":
        params["video_url"] = media_url
        params["media_type"] = "REELS"
    else:
        params["image_url"] = media_url

    response = httpx.post(f"{GRAPH_API_BASE}/{ig_user_id}/media", data=params)
    _check(response)
    return response.json()["id"]


def get_media_container_status(container_id: str, access_token: str) -> str:
    """One of 'IN_PROGRESS', 'FINISHED', 'ERROR', 'EXPIRED'."""
    response = httpx.get(
        f"{GRAPH_API_BASE}/{container_id}",
        params={"fields": "status_code", "access_token": access_token},
    )
    _check(response)
    return response.json()["status_code"]


def wait_for_container_ready(
    container_id: str,
    access_token: str,
    max_attempts: int = 10,
    delay_seconds: float = 3.0,
) -> str:
    """Bounded poll (~30s by default) rather than indefinite — this runs
    synchronously inside a single tool call. Returns the last-seen status;
    callers should treat anything but 'FINISHED' as not ready to publish."""
    for _ in range(max_attempts):
        status_code = get_media_container_status(container_id, access_token)
        if status_code in ("FINISHED", "ERROR", "EXPIRED"):
            return status_code
        time.sleep(delay_seconds)
    return "IN_PROGRESS"


def publish_media_container(ig_user_id: str, page_access_token: str, container_id: str) -> dict:
    response = httpx.post(
        f"{GRAPH_API_BASE}/{ig_user_id}/media_publish",
        data={"creation_id": container_id, "access_token": page_access_token},
    )
    _check(response)
    return response.json()


def get_post_details(
    post_id: str,
    access_token: str,
    fields: str = "message,caption,created_time,timestamp,permalink_url,media_type",
) -> dict:
    """Looks up an already-published post/media item. `fields` mixes
    Facebook (message, permalink_url) and Instagram (caption, timestamp,
    media_type) field names — Graph API silently ignores fields that don't
    apply to the object type, so one call works for either."""
    response = httpx.get(
        f"{GRAPH_API_BASE}/{post_id}",
        params={"fields": fields, "access_token": access_token},
    )
    _check(response)
    return response.json()


def get_post_engagement(platform: str, post_id: str, access_token: str) -> dict:
    """Likes + comments of a published post (used as the RL reward, see
    app/post_timing/). Facebook counts all reactions as likes."""
    if platform == "instagram":
        response = httpx.get(
            f"{GRAPH_API_BASE}/{post_id}",
            params={"fields": "like_count,comments_count", "access_token": access_token},
        )
        _check(response)
        data = response.json()
        return {"likes": int(data.get("like_count", 0)), "comments": int(data.get("comments_count", 0))}
    response = httpx.get(
        f"{GRAPH_API_BASE}/{post_id}",
        params={
            "fields": "reactions.summary(true).limit(0),comments.summary(true).limit(0)",
            "access_token": access_token,
        },
    )
    _check(response)
    data = response.json()
    return {
        "likes": int(data.get("reactions", {}).get("summary", {}).get("total_count", 0)),
        "comments": int(data.get("comments", {}).get("summary", {}).get("total_count", 0)),
    }


def get_follower_count(platform: str, account_external_id: str, access_token: str) -> int:
    response = httpx.get(
        f"{GRAPH_API_BASE}/{account_external_id}",
        params={"fields": "followers_count", "access_token": access_token},
    )
    _check(response)
    return int(response.json().get("followers_count") or 0)
