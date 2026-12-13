"""Parameter-recovery check for app.rl.calibrate.

Generates a fake collector export (channels.csv, videos.csv) from the
simulator with *known* parameters, runs the calibration on it, and compares
the recovered values with the truth. If calibration can't recover what we
planted, its output on real data can't be trusted either.

    python -m app.rl.calibration_check
"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from app.rl.actions import ACTION_BLOCK, ACTION_DAY, ACTION_FORMAT, BLOCK_HOURS, FORMATS
from app.rl.calibrate import calibrate
from app.rl.sim.bandit_env import BanditSim
from app.rl.sim.params import SimParams

OUT = Path("data/rl/calibration_check")


def truth_params(seed: int = 7) -> SimParams:
    rng = np.random.default_rng(seed)
    reach = rng.normal(0, 0.25, 28)
    rate = rng.normal(0, 0.12, 28)
    return replace(
        SimParams(source="truth"),
        reach_slot=(reach - reach.mean()).round(4).tolist(),
        rate_slot=(rate - rate.mean()).round(4).tolist(),
        reach_format=[0.0, 0.7], rate_format=[0.0, -0.8],
        habit_sharpness=0.7,  # creators spread posts over several slots, as real ones do
    )


def fake_export(params: SimParams, n_channels: int, n_videos: int, out: Path) -> None:
    tz = ZoneInfo("Europe/Paris")
    now = datetime(2026, 11, 20, tzinfo=UTC)
    channels, videos = [], []
    for c in range(n_channels):
        env = BanditSim(params, seed=50_000 + c, horizon=n_videos, n_history=0)
        rng = np.random.default_rng([c, 9])
        probs = env.habit_probs()
        cid = f"UC_fake_{c}"
        channels.append({"channel_id": cid, "status": "tracked", "country": "FR",
                         "subscriber_count": env.followers})
        for t in range(n_videos):
            a = int(rng.choice(len(probs), p=probs))
            out_ = env.step(t, a)
            z_title, z_tags = env.context(t).z
            week = n_videos - t + 5  # oldest first, all older than 30 days
            lo, hi = BLOCK_HOURS[ACTION_BLOCK[a]]
            monday = (now - timedelta(weeks=week)).astimezone(tz)
            monday = monday - timedelta(days=monday.weekday())
            local = monday.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
                days=int(ACTION_DAY[a]), hours=float(rng.uniform(lo, hi)))
            videos.append({
                "video_id": f"v{c}_{t}", "channel_id": cid, "source": "backfill", "was_live": False,
                "format": FORMATS[ACTION_FORMAT[a]],
                "published_at": local.astimezone(UTC).replace(tzinfo=None).isoformat(),
                "stats_fetched_at": now.replace(tzinfo=None).isoformat(),
                "view_count": max(out_.views, 0), "like_count": out_.engagement, "comment_count": 0,
                "title_length": 50 + 15 * z_title, "n_hashtags": max(0, round(np.expm1(1 + 0.6 * z_tags))),
            })
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(channels).to_csv(out / "channels.csv", index=False)
    pd.DataFrame(videos).to_csv(out / "videos.csv", index=False)


def main() -> None:
    truth = truth_params()
    fake_export(truth, n_channels=300, n_videos=150, out=OUT)
    fitted, info = calibrate(OUT, exclude_multi_tz=False, lifetime_to_48h=1.0)

    def cmp(name, t, f):
        t, f = np.asarray(t, float), np.asarray(f, float)
        if t.size > 1:
            return {"parameter": name, "truth": "28 values", "recovered": "28 values",
                    "check": f"corr {np.corrcoef(t, f)[0, 1]:.3f}, RMSE {np.sqrt(((t - f) ** 2).mean()):.3f}"}
        return {"parameter": name, "truth": round(float(t), 3), "recovered": round(float(f), 3),
                "check": f"error {float(f - t):+.3f}"}

    rows = [
        cmp("reach slot effects", truth.reach_slot, fitted.reach_slot),
        cmp("rate slot effects", truth.rate_slot, fitted.rate_slot),
        cmp("reach: Short vs long", truth.reach_format[1], fitted.reach_format[1]),
        cmp("rate: Short vs long", truth.rate_format[1], fitted.rate_format[1]),
        cmp("reach base (mean log)", truth.reach_base_mu, fitted.reach_base_mu),
        cmp("rate base (mean log)", truth.rate_base_mu, fitted.rate_base_mu),
        cmp("reach base sd", truth.reach_base_sd, fitted.reach_base_sd),
        cmp("rate base sd", truth.rate_base_sd, fitted.rate_base_sd),
        cmp("σ reach (noise)", truth.sigma_reach, fitted.sigma_reach),
        cmp("σ rate (noise)", truth.sigma_rate, fitted.sigma_rate),
        cmp("per-account slot sd (reach)", truth.sd_reach_slot, fitted.sd_reach_slot),
        cmp("per-account slot sd (rate)", truth.sd_rate_slot, fitted.sd_rate_slot),
        cmp("per-account format sd (reach)", truth.sd_reach_format, fitted.sd_reach_format),
        cmp("per-account format sd (rate)", truth.sd_rate_format, fitted.sd_rate_format),
    ]
    table = pd.DataFrame(rows).to_markdown(index=False)
    report = (f"# Calibration parameter-recovery check\n\n300 simulated channels × 150 videos, "
              f"{len(info['df'])} rows after filters.\n\n{table}\n")
    (OUT / "report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
