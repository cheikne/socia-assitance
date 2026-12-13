"""Scheduler worker: publishes scheduled posts when their time comes, and
collects 48h outcomes for the posting-time learner (app/post_timing/).

    python -m app.scheduler.worker            # long-running (docker compose service "scheduler")
    python -m app.scheduler.worker --once     # one pass, for testing

Each due task is claimed with SELECT … FOR UPDATE SKIP LOCKED and moved to
"running" in its own transaction before publishing, so a post can't go out
twice even if two workers run at once.
"""

import argparse
import logging
import time
from datetime import UTC, datetime

from sqlalchemy import select

from app.ai_services.tools import run_scheduled_task
from app.core.database import SessionLocal
from app.post_timing.service import collect_rewards
from app.tasks.models import Task

log = logging.getLogger("scheduler")
REWARD_EVERY_S = 30 * 60


def publish_due() -> int:
    published = 0
    while True:
        with SessionLocal() as db:
            task = db.scalars(
                select(Task)
                .where(Task.status == "scheduled", Task.scheduled_for <= datetime.now(UTC))
                .order_by(Task.scheduled_for)
                .limit(1)
                .with_for_update(skip_locked=True)
            ).first()
            if task is None:
                return published
            task.status = "running"
            db.commit()  # claimed — no other worker will pick it up
            try:
                result = run_scheduled_task(db, task)
                db.commit()
                log.info("task %s → %s %s", task.id, task.status, result.get("error", ""))
            except Exception:
                db.rollback()
                log.exception("task %s crashed", task.id)
                task = db.get(Task, task.id)
                task.status = "failed"
                task.result = {"error": "Scheduler crashed while publishing — see server logs."}
                task.completed_at = datetime.now(UTC)
                db.commit()
            published += 1


def collect() -> int:
    with SessionLocal() as db:
        n = collect_rewards(db)
        db.commit()
        return n


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.scheduler.worker")
    parser.add_argument("--interval", type=int, default=60, help="seconds between passes")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    last_rewards = 0.0
    while True:
        try:
            n = publish_due()
            if n:
                log.info("published %d scheduled task(s)", n)
            if args.once or time.monotonic() - last_rewards >= REWARD_EVERY_S:
                r = collect()
                last_rewards = time.monotonic()
                if r:
                    log.info("learned from %d post outcome(s)", r)
        except Exception:
            log.exception("pass failed — retrying next pass")
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
