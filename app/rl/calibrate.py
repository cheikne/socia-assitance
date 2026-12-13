"""Fit simulator parameters from the collected YouTube data (docs/rl_spec.md §3, §6).

    python -m app.rl.calibrate                       # data/youtube/*.csv → data/rl/sim_params.json
    python -m app.rl.calibrate --exclude-multi-tz    # robustness: single-timezone countries only

Model (one per outcome, OLS with channel fixed effects):

    log(views / subscribers)                 = channel + slot[day, block] + β·short + controls + ε
    log((likes + comments + ½) / (views + 1)) = channel + slot[day, block] + β·short + controls + ε

Controls: standardized title length, hashtags, short×hashtags, log video age.
Fixed effects absorb everything constant within a channel (size, niche,
audience), so slot/format effects come from *within-channel* comparisons.

Outputs (data/rl/calibration/): sim_params.json, report.md, effects.png,
coverage.csv (posts per slot × format, for the OPE coverage check).
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from app.rl.actions import BLOCK_NAMES, DAY_NAMES, N_SLOTS
from app.rl.sim.params import DEFAULT_PARAMS_PATH, SimParams

DATA_DIR = Path("data/youtube")
OUT_DIR = Path("data/rl/calibration")
MIN_AGE_DAYS = 30
MIN_VIDEOS_PER_CHANNEL = 20

# Country → primary IANA timezone. Multi-timezone countries use their most
# populous zone and can be excluded with --exclude-multi-tz.
COUNTRY_TZ = {
    "US": "America/New_York", "CA": "America/Toronto", "MX": "America/Mexico_City",
    "BR": "America/Sao_Paulo", "AR": "America/Argentina/Buenos_Aires", "CL": "America/Santiago",
    "CO": "America/Bogota", "PE": "America/Lima", "GB": "Europe/London", "IE": "Europe/Dublin",
    "FR": "Europe/Paris", "DE": "Europe/Berlin", "ES": "Europe/Madrid", "IT": "Europe/Rome",
    "PT": "Europe/Lisbon", "NL": "Europe/Amsterdam", "BE": "Europe/Brussels", "CH": "Europe/Zurich",
    "AT": "Europe/Vienna", "SE": "Europe/Stockholm", "NO": "Europe/Oslo", "DK": "Europe/Copenhagen",
    "FI": "Europe/Helsinki", "PL": "Europe/Warsaw", "CZ": "Europe/Prague", "RO": "Europe/Bucharest",
    "GR": "Europe/Athens", "TR": "Europe/Istanbul", "UA": "Europe/Kyiv", "RU": "Europe/Moscow",
    "MA": "Africa/Casablanca", "DZ": "Africa/Algiers", "TN": "Africa/Tunis", "EG": "Africa/Cairo",
    "NG": "Africa/Lagos", "KE": "Africa/Nairobi", "ZA": "Africa/Johannesburg", "SN": "Africa/Dakar",
    "CI": "Africa/Abidjan", "CM": "Africa/Douala", "AE": "Asia/Dubai", "SA": "Asia/Riyadh",
    "IL": "Asia/Jerusalem", "IN": "Asia/Kolkata", "PK": "Asia/Karachi", "BD": "Asia/Dhaka",
    "TH": "Asia/Bangkok", "VN": "Asia/Ho_Chi_Minh", "MY": "Asia/Kuala_Lumpur", "SG": "Asia/Singapore",
    "ID": "Asia/Jakarta", "PH": "Asia/Manila", "CN": "Asia/Shanghai", "HK": "Asia/Hong_Kong",
    "TW": "Asia/Taipei", "KR": "Asia/Seoul", "JP": "Asia/Tokyo", "AU": "Australia/Sydney",
    "NZ": "Pacific/Auckland",
}
MULTI_TZ = {"US", "CA", "MX", "BR", "RU", "AU", "ID", "CL"}


# ---- data preparation --------------------------------------------------------------


def load(data_dir: Path, exclude_multi_tz: bool, shorts_check_only: bool = False) -> tuple[pd.DataFrame, dict]:
    channels = pd.read_csv(data_dir / "channels.csv")
    videos = pd.read_csv(data_dir / "videos.csv", parse_dates=["published_at", "stats_fetched_at"])
    log = {"videos_total": len(videos)}

    channels = channels[channels.status == "tracked"]
    df = videos.merge(channels[["channel_id", "country", "subscriber_count"]], on="channel_id")
    steps = [
        ("backfill only", df.source == "backfill"),
        ("not a livestream", ~df.was_live.astype(bool)),
        ("format known", df.format.notna()),
        (f"older than {MIN_AGE_DAYS} days",
         (df.stats_fetched_at - df.published_at).dt.days >= MIN_AGE_DAYS),
        ("views > 0, likes visible", (df.view_count > 0) & df.like_count.notna()),
        ("subscribers known", df.subscriber_count > 0),
        ("country with timezone", df.country.isin(COUNTRY_TZ)),
    ]
    if exclude_multi_tz:
        steps.append(("single-timezone country", ~df.country.isin(MULTI_TZ)))
    if shorts_check_only:
        # Drop ≤3-min videos whose Short/long label fell back to duration
        # (the youtube.com/shorts check gave no clear answer).
        steps.append(("format verified", ~((df.format_method == "duration") & (df.duration_seconds <= 180))))
    for name, keep in steps:
        df = df[keep.reindex(df.index, fill_value=False)]
        log[name] = len(df)
    counts = df.channel_id.value_counts()
    df = df[df.channel_id.isin(counts[counts >= MIN_VIDEOS_PER_CHANNEL].index)].copy()
    log[f"channels with ≥ {MIN_VIDEOS_PER_CHANNEL} videos"] = len(df)
    log["channels"] = df.channel_id.nunique()

    # Local posting time → (day, block).
    local_day, local_hour = pd.Series(index=df.index, dtype=float), pd.Series(index=df.index, dtype=float)
    utc = df.published_at.dt.tz_localize("UTC") if df.published_at.dt.tz is None else df.published_at
    for country, idx in df.groupby("country").groups.items():
        local = utc.loc[idx].dt.tz_convert(COUNTRY_TZ[country])
        local_day.loc[idx], local_hour.loc[idx] = local.dt.day_of_week, local.dt.hour
    df["day"] = local_day.astype(int)
    df["block"] = (local_hour // 6).astype(int)
    df["slot"] = df.day * 4 + df.block
    df["is_short"] = (df.format == "short").astype(float)

    engagement = df.like_count.fillna(0) + df.comment_count.fillna(0)
    df["y_reach"] = np.log(df.view_count / df.subscriber_count)
    df["y_rate"] = np.log((engagement + 0.5) / (df.view_count + 1))
    df["z_title"] = _standardize(df.title_length.fillna(df.title_length.median()))
    df["z_tags"] = _standardize(np.log1p(df.n_hashtags.fillna(0)))
    age_days = (df.stats_fetched_at - df.published_at).dt.total_seconds() / 86400
    df["log_age"] = np.log(age_days.clip(lower=1))
    return df.reset_index(drop=True), log


def _standardize(x: pd.Series) -> pd.Series:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else x * 0


# ---- fixed-effects regression ---------------------------------------------------------


def design(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    slots = np.zeros((len(df), N_SLOTS - 1))  # slot 0 (Mon night) = reference
    nz = df.slot.to_numpy() > 0
    slots[np.flatnonzero(nz), df.slot.to_numpy()[nz] - 1] = 1
    other = df[["is_short", "z_title", "z_tags", "log_age"]].to_numpy()
    short_tags = (df.is_short * df.z_tags).to_numpy()[:, None]
    names = [f"slot{s}" for s in range(1, N_SLOTS)] + ["is_short", "z_title", "z_tags", "log_age", "short_x_tags"]
    return np.hstack([slots, other, short_tags]), names


def fe_ols(df: pd.DataFrame, y_col: str) -> dict:
    X, names = design(df)
    y = df[y_col].to_numpy()
    groups = df.channel_id.to_numpy()
    Xd = X - pd.DataFrame(X).groupby(groups).transform("mean").to_numpy()
    yd = y - pd.Series(y).groupby(groups).transform("mean").to_numpy()
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    resid = yd - Xd @ beta
    n, k, g = len(y), X.shape[1], len(np.unique(groups))
    sigma = float(np.sqrt(resid @ resid / max(1, n - k - g)))
    # Classical standard errors (enough to flag noisy slot effects).
    cov = sigma**2 * np.linalg.pinv(Xd.T @ Xd)
    coef = dict(zip(names, beta))
    se = dict(zip(names, np.sqrt(np.clip(np.diag(cov), 0, None))))

    slot = np.array([0.0] + [coef[f"slot{s}"] for s in range(1, N_SLOTS)])
    slot_mean = slot.mean()
    # Channel effect at the average slot, long format, average controls.
    fe = (pd.Series(y - X @ beta).groupby(groups).mean() + slot_mean
          + coef["log_age"] * df.log_age.mean())
    return {
        "coef": coef, "se": se, "sigma": sigma, "resid": resid,
        "slot": slot - slot_mean, "channel_effect": fe,
    }


def account_deviation_sd(df: pd.DataFrame, fit: dict) -> tuple[float, float]:
    """Method of moments: how much channels differ from the global pattern.
    Per (channel, slot) cell — the same granularity at which the simulator
    draws account deviations (averaging over a block would shrink independent
    cell deviations by √7) — and per channel for short-vs-long."""
    r = pd.DataFrame({"ch": df.channel_id, "slot": df.slot, "short": df.is_short, "e": fit["resid"]})
    s2 = fit["sigma"] ** 2  # total residual variance = sampling noise of each observation

    cells = r.groupby(["ch", "slot"]).e.agg(["mean", "count"])
    cells = cells[cells["count"] >= 2]
    tau2_slot = float((cells["mean"] ** 2 - s2 / cells["count"]).mean()) if len(cells) else 0.0

    fmt = r.groupby(["ch", "short"]).e.agg(["mean", "count"]).unstack("short")
    fmt = fmt.dropna()
    if len(fmt):
        fmt = fmt[(fmt[("count", 0.0)] >= 5) & (fmt[("count", 1.0)] >= 5)]
    if len(fmt):
        d = fmt[("mean", 1.0)] - fmt[("mean", 0.0)]
        noise = s2 * (1 / fmt[("count", 0.0)] + 1 / fmt[("count", 1.0)])
        tau2_fmt = float(((d**2 - noise).mean()) / 2)
    else:
        tau2_fmt = float("nan")
    return float(np.sqrt(max(tau2_slot, 0.0))), float(np.sqrt(max(tau2_fmt, 0.0))) if np.isfinite(tau2_fmt) else float("nan")


# ---- calibration -------------------------------------------------------------------------


def calibrate(data_dir: Path, exclude_multi_tz: bool, lifetime_to_48h: float,
              shorts_check_only: bool = False) -> tuple[SimParams, dict]:
    df, filter_log = load(data_dir, exclude_multi_tz, shorts_check_only)
    if df.channel_id.nunique() < 10:
        raise SystemExit(f"Only {df.channel_id.nunique()} usable channels — collect more data first.\n{filter_log}")
    reach, rate = fe_ols(df, "y_reach"), fe_ols(df, "y_rate")
    sd_reach_slot, sd_reach_format = account_deviation_sd(df, reach)
    sd_rate_slot, sd_rate_format = account_deviation_sd(df, rate)
    defaults = SimParams()

    # The residual variance mixes four things the simulator draws separately:
    #   lognormal noise σ² (what we want) + Poisson counting noise
    #   + the account's own slot deviations τ²_slot
    #   + the account's own format deviations, 2·τ²_fmt·p(1−p) for a channel
    #     with a share p of Shorts (its fixed effect absorbs the rest).
    # Var[log N] ≈ 1/E[N] for Poisson counts (delta method).
    engagement = df.like_count.fillna(0) + df.comment_count.fillna(0)
    share = df.groupby("channel_id").is_short.transform("mean")
    mix = float((2 * share * (1 - share)).mean())
    poisson_reach = float((1 / (df.view_count + 1)).mean())
    poisson_rate = float((1 / (engagement + 0.5)).mean()) + poisson_reach

    def noise_sigma(total, poisson, tau_slot, tau_fmt):
        tau_fmt = tau_fmt if np.isfinite(tau_fmt) else 0.0
        return float(np.sqrt(max(total**2 - poisson - tau_slot**2 - mix * tau_fmt**2, 0.0)))

    sigma_reach = noise_sigma(reach["sigma"], poisson_reach, sd_reach_slot, sd_reach_format)
    sigma_rate = noise_sigma(rate["sigma"], poisson_rate, sd_rate_slot, sd_rate_format)

    # Reach level: lifetime views → 48h views. Prefer the live 48h snapshots.
    reach_level_source = f"lifetime × {lifetime_to_48h} (assumed)"
    reach_mu = float(reach["channel_effect"].mean() + np.log(lifetime_to_48h))
    snap_path = data_dir / "snapshots.csv"
    if snap_path.exists():
        snaps = pd.read_csv(snap_path)
        snaps = snaps[(snaps.target_hours == 48) & (snaps.channel_subscribers > 0) & (snaps.view_count > 0)]
        if len(snaps) >= 100:
            reach_mu = float(np.log(snaps.view_count / snaps.channel_subscribers).median())
            reach_level_source = f"live 48h snapshots (n={len(snaps)})"

    subs = df.groupby("channel_id").subscriber_count.first()
    params = SimParams(
        source=f"calibrated:{date.today().isoformat()}" + (":single-tz" if exclude_multi_tz else "")
        + (":verified-format" if shorts_check_only else ""),
        log10_followers_min=float(np.log10(subs.quantile(0.05))),
        log10_followers_max=float(np.log10(subs.quantile(0.95))),
        reach_base_mu=reach_mu,
        reach_base_sd=float(reach["channel_effect"].std()),
        rate_base_mu=float(rate["channel_effect"].mean()),
        rate_base_sd=float(rate["channel_effect"].std()),
        reach_slot=reach["slot"].round(4).tolist(),
        rate_slot=rate["slot"].round(4).tolist(),
        reach_format=[0.0, round(float(reach["coef"]["is_short"]), 4)],
        rate_format=[0.0, round(float(rate["coef"]["is_short"]), 4)],
        rate_tags=round(float(rate["coef"]["z_tags"]), 4),
        rate_title=round(float(rate["coef"]["z_title"]), 4),
        reach_short_tags=round(float(reach["coef"]["short_x_tags"]), 4),
        sd_reach_slot=sd_reach_slot,
        sd_rate_slot=sd_rate_slot,
        sd_reach_format=sd_reach_format if np.isfinite(sd_reach_format) else defaults.sd_reach_format,
        sd_rate_format=sd_rate_format if np.isfinite(sd_rate_format) else defaults.sd_rate_format,
        sd_slot_format=defaults.sd_slot_format,   # not identifiable with this data — kept as set
        sigma_reach=sigma_reach,
        sigma_rate=sigma_rate,
        habit_skill=defaults.habit_skill,         # behavioural knob, not fitted
        habit_sharpness=defaults.habit_sharpness,
    )
    info = {"filter_log": filter_log, "reach": reach, "rate": rate, "df": df,
            "reach_level_source": reach_level_source}
    return params, info


# ---- outputs -------------------------------------------------------------------------------


def write_outputs(params: SimParams, info: dict, out_dir: Path, params_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    params.save(out_dir / "sim_params.json")
    params.save(params_path)
    df = info["df"]

    coverage = df.pivot_table(index="slot", columns="format", values="video_id", aggfunc="count", fill_value=0)
    coverage.index = [f"{DAY_NAMES[s // 4]} {BLOCK_NAMES[s % 4]}" for s in coverage.index]
    coverage.to_csv(out_dir / "coverage.csv")

    def slot_table(effects: np.ndarray) -> pd.DataFrame:
        t = pd.DataFrame(np.asarray(effects).reshape(7, 4), index=DAY_NAMES, columns=BLOCK_NAMES)
        return (100 * (np.exp(t) - 1)).round(0).astype(int)

    lines = [
        f"# Simulator calibration — {params.source}", "",
        "## Data after filters", "", pd.Series(info["filter_log"]).to_frame("rows").to_markdown(), "",
        f"Formats: {df.format.value_counts().to_dict()} · countries: {df.country.nunique()} "
        f"(top: {df.country.value_counts().head(5).to_dict()})", "",
        "## Fitted effects", "",
        "| | Reach (views / subscriber) | Rate (engagement / view) |", "|---|---|---|",
    ]
    for key, label in [("is_short", "Short vs long"), ("z_tags", "+1 sd hashtags"), ("z_title", "+1 sd title length"),
                       ("short_x_tags", "hashtags × Short"), ("log_age", "log video age")]:
        cells = [f"{info[m]['coef'][key]:+.3f} (se {info[m]['se'][key]:.3f})" for m in ("reach", "rate")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines += [
        f"| Residual σ (total) | {info['reach']['sigma']:.3f} | {info['rate']['sigma']:.3f} |",
        f"| Noise σ used in simulator (minus Poisson & account parts) | {params.sigma_reach:.3f} | {params.sigma_rate:.3f} |",
        f"| Channel spread (sd of channel effects) | {params.reach_base_sd:.3f} | {params.rate_base_sd:.3f} |",
        f"| Per-account slot deviation sd | {params.sd_reach_slot:.3f} | {params.sd_rate_slot:.3f} |",
        f"| Per-account format deviation sd | {params.sd_reach_format:.3f} | {params.sd_rate_format:.3f} |",
        "", f"Reach level source: {info['reach_level_source']}", "",
        "## Time-of-week effect on reach (% vs average slot)", "", slot_table(params.reach_slot).to_markdown(), "",
        "## Time-of-week effect on engagement rate (% vs average slot)", "", slot_table(params.rate_slot).to_markdown(), "",
        "## Coverage (videos per slot × format) — input to the OPE check", "", coverage.to_markdown(), "",
    ]
    (out_dir / "report.md").write_text("\n".join(lines))
    plot_effects(params, out_dir / "effects.png")
    print("\n".join(lines[:40]))
    print(f"\nSaved {params_path} and {out_dir}/")


def plot_effects(params: SimParams, path: Path) -> None:
    from app.rl.experiments import plotting as viz
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Diverging: orange (below average) ↔ neutral gray ↔ blue (above average).
    cmap = LinearSegmentedColormap.from_list("div", ["#d95926", "#f0efec", "#2a78d6"])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=160)
    fig.patch.set_facecolor(viz.SURFACE)
    tables = [("Reach (views per subscriber)", params.reach_slot), ("Engagement rate (per view)", params.rate_slot)]
    lim = max(np.abs(np.exp(np.array(t)) - 1).max() for _, t in tables) * 100
    for ax, (title, effects) in zip(axes, tables):
        pct = 100 * (np.exp(np.array(effects).reshape(7, 4)) - 1)
        im = ax.imshow(pct, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(7):
            for j in range(4):
                ax.text(j, i, f"{pct[i, j]:+.0f}%", ha="center", va="center", fontsize=8, color=viz.TEXT)
        ax.set_xticks(range(4), BLOCK_NAMES, fontsize=8, color=viz.TEXT_MUTED)
        ax.set_yticks(range(7), DAY_NAMES, fontsize=8, color=viz.TEXT_MUTED)
        ax.set_title(title, loc="left", color=viz.TEXT, fontsize=10, fontweight="bold")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("vs. average slot (%)", color=viz.TEXT_MUTED, fontsize=8)
    cbar.ax.tick_params(labelsize=7, colors=viz.TEXT_MUTED, length=0)
    cbar.outline.set_visible(False)
    fig.suptitle(f"Time-of-week effects — {params.source}", x=0.01, ha="left", color=viz.TEXT,
                 fontsize=12, fontweight="bold")
    fig.savefig(path, facecolor=viz.SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.rl.calibrate")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--params-out", type=Path, default=DEFAULT_PARAMS_PATH,
                        help="where experiments look for params (default data/rl/sim_params.json)")
    parser.add_argument("--exclude-multi-tz", action="store_true")
    parser.add_argument("--shorts-check-only", action="store_true",
                        help="robustness: drop ≤3-min videos whose format fell back to duration")
    parser.add_argument("--lifetime-to-48h", type=float, default=0.5,
                        help="views at 48h / lifetime views, used only without enough live snapshots")
    args = parser.parse_args()
    params, info = calibrate(args.data_dir, args.exclude_multi_tz, args.lifetime_to_48h, args.shorts_check_only)
    write_outputs(params, info, args.out_dir, args.params_out)


if __name__ == "__main__":
    main()

