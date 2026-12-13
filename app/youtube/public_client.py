"""Thin client for the public YouTube Data API v3 (API key, no OAuth), plus
the two no-quota endpoints the collector relies on: channel RSS feeds (new
upload detection) and youtube.com/shorts/{id} (Shorts detection).

Every API call is charged against a shared daily counter in the DB
(`yt_quota_usage`) *before* it is sent, so parallel collector commands can't
blow the 10k/day quota between them."""

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from datetime import date, datetime
from zoneinfo import ZoneInfo

import httpx
from sqlalchemy import text

from app.core.config import get_settings
from app.core.database import SessionLocal

settings = get_settings()

API_BASE = "https://www.googleapis.com/youtube/v3"
COST = {"search": 100, "videos": 1, "channels": 1, "playlistItems": 1}
PACIFIC = ZoneInfo("America/Los_Angeles")

# Bypasses the EU cookie-consent interstitial, which otherwise turns every
# youtube.com request into a redirect to consent.youtube.com.
_WEB_COOKIES = {"CONSENT": "YES+cb", "SOCS": "CAI"}
_WEB_HEADERS = {"User-Agent": "Mozilla/5.0 (research data collector)"}


class QuotaBudgetExceeded(Exception):
    """Our own budget would be exceeded — stop cleanly, resume tomorrow."""


class QuotaExhausted(Exception):
    """Google says the project's daily quota is used up."""


def quota_day() -> date:
    return datetime.now(PACIFIC).date()


def units_used_today() -> int:
    with SessionLocal() as db:
        row = db.execute(
            text("SELECT units FROM yt_quota_usage WHERE day = :d"), {"d": quota_day()}
        ).first()
        return row[0] if row else 0


def _charge(units: int, reserve: int) -> None:
    """Atomically reserve `units` for today, refusing if that would leave
    less than `reserve` units of the daily quota."""
    limit = settings.youtube_daily_quota - reserve
    with SessionLocal() as db:
        row = db.execute(
            text(
                """
                INSERT INTO yt_quota_usage (day, units) VALUES (:d, :u)
                ON CONFLICT (day) DO UPDATE SET units = yt_quota_usage.units + :u
                    WHERE yt_quota_usage.units + :u <= :limit
                RETURNING units
                """
            ),
            {"d": quota_day(), "u": units, "limit": limit},
        ).first()
        db.commit()
    if row is None or row[0] > limit:
        raise QuotaBudgetExceeded(f"would exceed today's budget ({limit} units)")


class YouTubeClient:
    def __init__(self, reserve: int = 0, timeout: float = 20.0):
        """`reserve` = units this client must leave untouched for others
        (bulk jobs leave room for the live collector)."""
        if not settings.youtube_api_key:
            raise RuntimeError("YOUTUBE_API_KEY is not set in socia-back/.env")
        self.reserve = reserve
        self.http = httpx.Client(timeout=timeout)
        self.web = httpx.Client(
            timeout=timeout, headers=_WEB_HEADERS, cookies=_WEB_COOKIES, follow_redirects=False
        )

    def close(self) -> None:
        self.http.close()
        self.web.close()

    # ---- Data API ---------------------------------------------------------

    def _get(self, endpoint: str, params: dict) -> dict:
        _charge(COST[endpoint], self.reserve)
        response = self.http.get(
            f"{API_BASE}/{endpoint}", params={**params, "key": settings.youtube_api_key}
        )
        if response.status_code == 403 and "quotaExceeded" in response.text:
            raise QuotaExhausted("YouTube daily quota exhausted")
        response.raise_for_status()
        return response.json()

    def search_recent_videos(
        self,
        query: str,
        published_after: datetime,
        region_code: str | None = None,
        language: str | None = None,
    ) -> list[dict]:
        params = {
            "part": "snippet",
            "type": "video",
            "order": "date",
            "q": query,
            "publishedAfter": published_after.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "maxResults": 50,
        }
        if region_code:
            params["regionCode"] = region_code
        if language:
            params["relevanceLanguage"] = language
        return self._get("search", params).get("items", [])

    def channels(self, channel_ids: list[str]) -> list[dict]:
        out: list[dict] = []
        for batch in _batches(channel_ids, 50):
            out += self._get(
                "channels",
                {"part": "snippet,statistics,contentDetails", "id": ",".join(batch), "maxResults": 50},
            ).get("items", [])
        return out

    def videos(self, video_ids: list[str], parts: str = "snippet,contentDetails,statistics,liveStreamingDetails") -> list[dict]:
        out: list[dict] = []
        for batch in _batches(video_ids, 50):
            out += self._get(
                "videos", {"part": parts, "id": ",".join(batch), "maxResults": 50}
            ).get("items", [])
        return out

    def playlist_video_ids(self, playlist_id: str, max_videos: int) -> list[str]:
        ids: list[str] = []
        page_token: str | None = None
        while len(ids) < max_videos:
            params = {"part": "contentDetails", "playlistId": playlist_id, "maxResults": 50}
            if page_token:
                params["pageToken"] = page_token
            try:
                data = self._get("playlistItems", params)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:  # deleted / private uploads list
                    return ids
                raise
            ids += [item["contentDetails"]["videoId"] for item in data.get("items", [])]
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return ids[:max_videos]

    # ---- No-quota web endpoints ------------------------------------------

    def rss_recent_uploads(self, channel_id: str) -> list[tuple[str, datetime]]:
        """Latest ~15 uploads (incl. Shorts) as (video_id, published_at)."""
        response = self.web.get(
            "https://www.youtube.com/feeds/videos.xml", params={"channel_id": channel_id}
        )
        if response.status_code != 200:
            return []
        ns = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015"}
        root = ET.fromstring(response.content)
        out = []
        for entry in root.findall("a:entry", ns):
            vid = entry.findtext("yt:videoId", namespaces=ns)
            published = entry.findtext("a:published", namespaces=ns)
            if vid and published:
                out.append((vid, datetime.fromisoformat(published)))
        return out

    def is_short(self, video_id: str) -> bool | None:
        """True/False if youtube.com/shorts/{id} answers clearly, else None.
        A Short serves 200 there; a regular video redirects to /watch."""
        try:
            response = self.web.head(f"https://www.youtube.com/shorts/{video_id}")
        except httpx.HTTPError:
            return None
        if response.status_code == 200:
            return True
        if response.is_redirect and "/watch" in response.headers.get("location", ""):
            return False
        return None


# ---- Parsing helpers -------------------------------------------------------

_DURATION_RE = re.compile(
    r"P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+)S)?)?$"
)
_HASHTAG_RE = re.compile(r"#\w+", re.UNICODE)


def parse_duration(iso: str | None) -> int | None:
    if not iso:
        return None
    match = _DURATION_RE.match(iso)
    if not match:
        return None
    parts = {k: int(v) if v else 0 for k, v in match.groupdict().items()}
    return parts["d"] * 86400 + parts["h"] * 3600 + parts["m"] * 60 + parts["s"]


def count_hashtags(*texts: str | None) -> int:
    return sum(len(_HASHTAG_RE.findall(t)) for t in texts if t)


def to_int(value) -> int | None:
    return int(value) if value is not None else None


def _batches(items: Iterable[str], size: int) -> Iterator[list[str]]:
    items = list(items)
    for i in range(0, len(items), size):
        yield items[i : i + size]
