"""YouTube data collector for the RL scheduling study (docs/rl_spec.md §6).

Run from socia-back/ (needs the DB migrated and YOUTUBE_API_KEY set):

    python -m app.youtube.collector discover      # find & vet channels   (~3,200 units)
    python -m app.youtube.collector backfill      # last ~200 uploads each (~8 units/channel, resumable)
    python -m app.youtube.collector classify      # long vs Short          (no quota)
    python -m app.youtube.collector watch         # live 1h/24h/48h snapshots — leave running
    python -m app.youtube.collector status
    python -m app.youtube.collector export        # CSVs → data/youtube/ for app/rl

Bulk commands (discover/backfill) leave `--reserve` units (default 1,000)
of the daily quota untouched so `watch` never starves. Every command stops
cleanly when the budget is reached and can simply be re-run the next day.
"""

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.database import SessionLocal
from app.youtube.models import YtChannel, YtSnapshot, YtVideo
from app.youtube.public_client import (
    QuotaBudgetExceeded,
    QuotaExhausted,
    YouTubeClient,
    count_hashtags,
    parse_duration,
    to_int,
    units_used_today,
)

log = logging.getLogger("yt-collector")

# Niches where small businesses and solo creators post — the app's users.
NICHE_QUERIES = [
    "small business", "small business vlog", "etsy shop", "bakery", "restaurant",
    "coffee shop", "home cooking recipe", "fitness workout", "yoga", "makeup tutorial",
    "skincare routine", "hair salon", "barber", "fashion haul", "handmade jewelry",
    "pottery", "woodworking", "real estate tips", "personal finance", "photography tips",
    "travel vlog", "dog training", "pet grooming", "gardening", "interior design",
    "diy crafts", "nail art", "tattoo artist", "car detailing", "music cover",
    "language learning", "tech review",
]

MIN_SUBSCRIBERS = 1_000
MAX_SUBSCRIBERS = 500_000
MIN_VIDEOS = 30
SNAPSHOT_TARGETS_H = (1, 24, 48)
LIVE_WINDOW_H = 48          # RSS uploads younger than this become "live" videos
SHORTS_MAX_SECONDS = 180    # Shorts can be up to 3 min; longer is always long-form
EXPORT_DIR = Path("data/youtube")


def _now() -> datetime:
    return datetime.now(UTC)


# ---- discover ---------------------------------------------------------------


def discover(client: YouTubeClient, days: int, region: str | None, language: str | None) -> None:
    published_after = _now() - timedelta(days=days)
    with SessionLocal() as db:
        known = set(db.scalars(select(YtChannel.channel_id)))
        done_queries = set(db.scalars(select(YtChannel.discovered_via).distinct()))
        for query in NICHE_QUERIES:
            if query in done_queries:
                log.info("skip %r (already searched)", query)
                continue
            try:
                items = client.search_recent_videos(query, published_after, region, language)
            except QuotaBudgetExceeded as exc:
                log.warning("stopping search: %s", exc)
                break
            new = {i["snippet"]["channelId"] for i in items} - known
            for channel_id in new:
                db.add(YtChannel(channel_id=channel_id, discovered_via=query))
            known |= new
            db.commit()
            log.info("%-22s → %2d results, %2d new channels", query, len(items), len(new))
        _vet_candidates(client, db)


def _vet_candidates(client: YouTubeClient, db: Session) -> None:
    candidates = list(db.scalars(select(YtChannel).where(YtChannel.status == "candidate")))
    if not candidates:
        return
    by_id = {c.channel_id: c for c in candidates}
    try:
        items = client.channels(list(by_id))
    except QuotaBudgetExceeded as exc:
        log.warning("vetting postponed: %s", exc)
        return
    seen = set()
    for item in items:
        channel = by_id[item["id"]]
        seen.add(item["id"])
        stats, snippet = item.get("statistics", {}), item.get("snippet", {})
        channel.title = (snippet.get("title") or "")[:255]
        channel.country = snippet.get("country")
        channel.subscriber_count = to_int(stats.get("subscriberCount"))
        channel.video_count = to_int(stats.get("videoCount"))
        channel.view_count = to_int(stats.get("viewCount"))
        channel.uploads_playlist_id = (
            item.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
        )
        reason = None
        if stats.get("hiddenSubscriberCount"):
            reason = "hidden_subscribers"
        elif not channel.subscriber_count or channel.subscriber_count < MIN_SUBSCRIBERS:
            reason = "too_small"
        elif channel.subscriber_count > MAX_SUBSCRIBERS:
            reason = "too_large"
        elif (channel.video_count or 0) < MIN_VIDEOS:
            reason = "too_few_videos"
        elif not channel.uploads_playlist_id:
            reason = "no_uploads_playlist"
        channel.status = "rejected" if reason else "tracked"
        channel.reject_reason = reason
    for channel_id, channel in by_id.items():
        if channel_id not in seen:
            channel.status, channel.reject_reason = "rejected", "not_found"
    db.commit()
    tracked = sum(c.status == "tracked" for c in candidates)
    log.info("vetted %d candidates → %d tracked", len(candidates), tracked)


# ---- backfill ---------------------------------------------------------------


def backfill(client: YouTubeClient, per_channel: int, limit: int | None) -> None:
    with SessionLocal() as db:
        query = (
            select(YtChannel)
            .where(YtChannel.status == "tracked", YtChannel.backfilled_at.is_(None))
            .order_by(YtChannel.created_at)
        )
        if limit:
            query = query.limit(limit)
        channels = list(db.scalars(query))
        log.info("backfilling %d channels (%d units used today)", len(channels), units_used_today())
        added = 0
        for n, channel in enumerate(channels, 1):
            try:
                ids = client.playlist_video_ids(channel.uploads_playlist_id, per_channel)
                existing = set(
                    db.scalars(select(YtVideo.video_id).where(YtVideo.video_id.in_(ids)))
                )
                items = client.videos([i for i in ids if i not in existing])
            except QuotaBudgetExceeded as exc:
                log.warning("stopping backfill after %d channels: %s", n - 1, exc)
                return
            fetched_at = _now()
            for item in items:
                db.add(_video_from_item(item, "backfill", channel.subscriber_count, fetched_at))
            channel.backfilled_at = fetched_at
            db.commit()
            added += len(items)
            if n % 10 == 0 or n == len(channels):
                log.info("%d/%d channels, %d videos added so far (%d units used today)",
                         n, len(channels), added, units_used_today())


def _video_from_item(item: dict, source: str, subscribers: int | None, fetched_at: datetime) -> YtVideo:
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    title = snippet.get("title") or ""
    description = snippet.get("description") or ""
    duration = parse_duration(item.get("contentDetails", {}).get("duration"))
    video = YtVideo(
        video_id=item["id"],
        channel_id=snippet["channelId"],
        published_at=datetime.fromisoformat(snippet["publishedAt"]),
        source=source,
        title=title[:255],
        title_length=len(title),
        description_length=len(description),
        n_hashtags=count_hashtags(title, description),
        n_tags=len(snippet.get("tags") or []),
        category_id=snippet.get("categoryId"),
        language=snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage"),
        duration_seconds=duration,
        was_live="liveStreamingDetails" in item,
        view_count=to_int(stats.get("viewCount")),
        like_count=to_int(stats.get("likeCount")),
        comment_count=to_int(stats.get("commentCount")),
        channel_subscribers_at_fetch=subscribers,
        stats_fetched_at=fetched_at,
    )
    if duration is not None and duration > SHORTS_MAX_SECONDS:
        video.format, video.format_method = "long", "duration"
    return video


# ---- classify (long vs Short) ------------------------------------------------


def classify(client: YouTubeClient, workers: int, batch: int = 500) -> None:
    total = 0
    while True:
        with SessionLocal() as db:
            videos = list(
                db.scalars(
                    select(YtVideo)
                    .where(YtVideo.format.is_(None), YtVideo.duration_seconds.is_not(None))
                    .limit(batch)
                )
            )
            if not videos:
                break
            _classify_videos(client, videos, workers)
            db.commit()
            total += len(videos)
            log.info("classified %d videos", total)
    log.info("classification done (%d videos)", total)


def _classify_videos(client: YouTubeClient, videos: list[YtVideo], workers: int) -> None:
    pending = []
    for video in videos:
        if video.duration_seconds > SHORTS_MAX_SECONDS:
            video.format, video.format_method = "long", "duration"
        else:
            pending.append(video)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda v: client.is_short(v.video_id), pending))
    for video, short in zip(pending, results):
        if short is None:
            # Ambiguous page response — fall back to duration, flagged so the
            # analysis can drop these rows in a robustness check.
            video.format = "short" if video.duration_seconds <= SHORTS_MAX_SECONDS else "long"
            video.format_method = "duration"
        else:
            video.format, video.format_method = ("short" if short else "long"), "shorts_url"


# ---- watch (live snapshots) ---------------------------------------------------


def watch(client: YouTubeClient, interval_min: int, rss_every_min: int, workers: int) -> None:
    log.info("watching: loop every %d min, RSS per channel every %d min", interval_min, rss_every_min)
    while True:
        started = time.monotonic()
        try:
            new = _rss_scan(client, rss_every_min, workers)
            taken = _take_due_snapshots(client)
            log.info("loop: %d new live videos, %d snapshots (%d units used today)",
                     new, taken, units_used_today())
        except (QuotaBudgetExceeded, QuotaExhausted) as exc:
            log.warning("quota: %s — retrying next loop", exc)
        except Exception:  # keep a 10-day collector alive through transient failures
            log.exception("loop failed — retrying next loop")
        time.sleep(max(0.0, interval_min * 60 - (time.monotonic() - started)))


def _rss_scan(client: YouTubeClient, rss_every_min: int, workers: int) -> int:
    now = _now()
    with SessionLocal() as db:
        due = list(
            db.scalars(
                select(YtChannel).where(
                    YtChannel.status == "tracked",
                    (YtChannel.last_rss_check_at.is_(None))
                    | (YtChannel.last_rss_check_at < now - timedelta(minutes=rss_every_min)),
                )
            )
        )
        if not due:
            return 0

        def fetch(channel_id: str):
            try:
                return client.rss_recent_uploads(channel_id)
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=workers) as pool:
            feeds = list(pool.map(fetch, [c.channel_id for c in due]))

        fresh = {
            vid
            for feed in feeds
            for vid, published in feed
            if now - published < timedelta(hours=LIVE_WINDOW_H)
        }
        for channel in due:
            channel.last_rss_check_at = now
        if fresh:
            existing = set(db.scalars(select(YtVideo.video_id).where(YtVideo.video_id.in_(fresh))))
            fresh -= existing
        subs = {c.channel_id: c.subscriber_count for c in due}
        new_videos = []
        if fresh:
            for item in client.videos(sorted(fresh)):
                channel_id = item["snippet"]["channelId"]
                if channel_id not in subs:  # RSS can list collabs from other channels
                    continue
                video = _video_from_item(item, "live", subs[channel_id], now)
                db.add(video)
                new_videos.append(video)
            _classify_videos(client, [v for v in new_videos if v.format is None and v.duration_seconds is not None], workers)
        db.commit()
        return len(new_videos)


def _take_due_snapshots(client: YouTubeClient) -> int:
    now = _now()
    horizon = max(SNAPSHOT_TARGETS_H) * 1.5 + 2
    with SessionLocal() as db:
        videos = list(
            db.scalars(
                select(YtVideo).where(
                    YtVideo.source == "live",
                    YtVideo.published_at > now - timedelta(hours=horizon),
                )
            )
        )
        if not videos:
            return 0
        taken = {
            (vid, target)
            for vid, target in db.execute(
                select(YtSnapshot.video_id, YtSnapshot.target_hours).where(
                    YtSnapshot.video_id.in_([v.video_id for v in videos])
                )
            )
        }
        due: dict[str, list[int]] = {}
        for video in videos:
            age = (now - video.published_at).total_seconds() / 3600
            for target in SNAPSHOT_TARGETS_H:
                # Too late to count as "around" the target → skip that target.
                if (video.video_id, target) not in taken and target <= age <= target * 1.5 + 2:
                    due.setdefault(video.video_id, []).append(target)
        if not due:
            return 0

        stats = {item["id"]: item.get("statistics", {}) for item in client.videos(list(due), parts="statistics")}
        by_id = {v.video_id: v for v in videos}
        channel_ids = sorted({by_id[vid].channel_id for vid in due})
        subs = {
            item["id"]: to_int(item.get("statistics", {}).get("subscriberCount"))
            for item in client.channels(channel_ids)
        }
        count = 0
        for vid, targets in due.items():
            if vid not in stats:  # deleted or made private
                continue
            s, video = stats[vid], by_id[vid]
            age = (now - video.published_at).total_seconds() / 3600
            values = dict(
                view_count=to_int(s.get("viewCount")),
                like_count=to_int(s.get("likeCount")),
                comment_count=to_int(s.get("commentCount")),
            )
            for target in targets:
                db.add(YtSnapshot(
                    video_id=vid, target_hours=target, age_hours=round(age, 3), taken_at=now,
                    channel_subscribers=subs.get(video.channel_id), **values,
                ))
                count += 1
            for key, value in values.items():
                setattr(video, key, value)
            video.stats_fetched_at = now
        db.commit()
        return count


# ---- status / export ----------------------------------------------------------


def status() -> None:
    with SessionLocal() as db:
        print("Channels:")
        for st, reason, n in db.execute(
            select(YtChannel.status, YtChannel.reject_reason, func.count())
            .group_by(YtChannel.status, YtChannel.reject_reason)
            .order_by(YtChannel.status)
        ):
            print(f"  {st:<10} {reason or '':<20} {n}")
        backfilled = db.scalar(select(func.count()).where(YtChannel.backfilled_at.is_not(None)))
        print(f"  backfilled: {backfilled}")
        print("Videos:")
        for source, fmt, n in db.execute(
            select(YtVideo.source, YtVideo.format, func.count())
            .group_by(YtVideo.source, YtVideo.format)
            .order_by(YtVideo.source)
        ):
            print(f"  {source:<9} {fmt or 'unclassified':<13} {n}")
        print("Snapshots:")
        for target, n in db.execute(
            select(YtSnapshot.target_hours, func.count())
            .group_by(YtSnapshot.target_hours)
            .order_by(YtSnapshot.target_hours)
        ):
            print(f"  {target:>3}h  {n}")
    print(f"Quota used today: {units_used_today()}")


def export() -> None:
    import pandas as pd

    from app.core.database import engine

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for table in ("yt_channels", "yt_videos", "yt_snapshots"):
        df = pd.read_sql_table(table, engine)
        path = EXPORT_DIR / f"{table.removeprefix('yt_')}.csv"
        df.to_csv(path, index=False)
        print(f"{path}: {len(df)} rows")


# ---- CLI ------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.youtube.collector")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="search niches for active channels and vet them")
    p.add_argument("--days", type=int, default=14, help="only channels that uploaded in the last N days")
    p.add_argument("--region", help="ISO country code bias for search, e.g. US, FR")
    p.add_argument("--language", help="relevance language for search, e.g. en, fr")
    p.add_argument("--reserve", type=int, default=1000)

    p = sub.add_parser("backfill", help="fetch recent uploads of tracked channels")
    p.add_argument("--per-channel", type=int, default=200)
    p.add_argument("--limit", type=int, help="max channels this run")
    p.add_argument("--reserve", type=int, default=1000)

    p = sub.add_parser("classify", help="label unclassified videos long vs Short (no quota)")
    p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("watch", help="long-running live collector")
    p.add_argument("--interval", type=int, default=20, help="minutes between loops")
    p.add_argument("--rss-every", type=int, default=60, help="minutes between RSS checks per channel")
    p.add_argument("--workers", type=int, default=8)

    sub.add_parser("status")
    sub.add_parser("export")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.command == "status":
        return status()
    if args.command == "export":
        return export()

    client = YouTubeClient(reserve=getattr(args, "reserve", 0))
    try:
        if args.command == "discover":
            discover(client, args.days, args.region, args.language)
        elif args.command == "backfill":
            backfill(client, args.per_channel, args.limit)
        elif args.command == "classify":
            classify(client, args.workers)
        elif args.command == "watch":
            watch(client, args.interval, args.rss_every, args.workers)
    except QuotaExhausted as exc:
        log.error("%s — re-run tomorrow (quota resets at midnight Pacific)", exc)
    finally:
        client.close()


if __name__ == "__main__":
    main()
