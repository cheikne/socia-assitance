"""Milestone 1: contextual bandits vs. baselines in the simulator
(docs/rl_spec.md §7–8).

    python -m app.rl.experiments.bandits tune                 # pick α, v, ε on separate seeds
    python -m app.rl.experiments.bandits run --drift all      # main comparison (none/slow/abrupt)
    python -m app.rl.experiments.bandits run --fixed-format 1 # app case: format given (Shorts)
    python -m app.rl.experiments.bandits sensitivity          # history length × habit quality

Every agent sees the same accounts, contexts and noise (common random
numbers). Each account starts with 20 past posts made under its own habit;
all agents are warm-started on them. Results → data/rl/results/bandits/.

Units: expected rewards are divided by the account's *habit reference*
(true expected reward of its usual posting pattern), so 1.0 = "as good as
what the creator already does" and values are comparable across accounts.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.rl.agents import GreedyAgent, HabitAgent, LinearTS, LinearUCB, PeakHoursAgent, RandomAgent
from app.rl.agents.base import Agent
from app.rl.experiments import plotting as viz
from app.rl.sim.bandit_env import DRIFTS, BanditSim
from app.rl.sim.params import SimParams, load_params

RESULTS_DIR = Path("data/rl/results/bandits")
TUNED_PATH = RESULTS_DIR / "tuned.json"
TUNE_SEED_OFFSET = 10_000   # tuning never uses evaluation accounts
ROLLING = 10                # window for learning curves and posts-to-90%
WINDOWS = ((0, 20), (20, 50), (50, 150), (150, 200), (200, 300))

AgentFactory = Callable[[int], Agent]

DEFAULT_TUNED = {"linucb_alpha": 0.1, "lints_v": 0.05, "epsilon": 0.02, "disc_alpha": 0.3, "gamma": 0.98}
DEFAULT_HORIZON = 300       # ~2 years at 3 posts/week; audience change at post 150


@dataclass
class RunConfig:
    accounts: int = 50
    horizon: int = DEFAULT_HORIZON
    drift: str = "none"
    fixed_format: int | None = None
    seed_offset: int = 0
    n_history: int = 20          # past posts the account brings (warm start)
    habit_skill: float | None = None  # override SimParams.habit_skill


def build_agents(tuned: dict) -> dict[str, AgentFactory]:
    a, v, e = tuned["linucb_alpha"], tuned["lints_v"], tuned["epsilon"]
    da, g = tuned["disc_alpha"], tuned["gamma"]
    agents: list[AgentFactory] = [
        lambda s: RandomAgent(seed=s),
        lambda s: PeakHoursAgent(seed=s),
        lambda s: HabitAgent(seed=s),
        lambda s: GreedyAgent(0.0, seed=s),
        lambda s: GreedyAgent(e, seed=s),
        lambda s: LinearUCB(a, seed=s),
        lambda s: LinearTS(v, seed=s),
        lambda s: LinearUCB(da, gamma=g, seed=s),
    ]
    return {f(0).name: f for f in agents}


# ---- simulation ----------------------------------------------------------------


def simulate(params: SimParams, agents: dict[str, AgentFactory], cfg: RunConfig) -> pd.DataFrame:
    if cfg.habit_skill is not None:
        params = replace(params, habit_skill=cfg.habit_skill)
    rows = []
    for k in range(cfg.accounts):
        seed = cfg.seed_offset + k
        env = BanditSim(params, seed=seed, horizon=cfg.horizon, n_history=cfg.n_history,
                        drift=cfg.drift, fixed_format=cfg.fixed_format)
        history = env.history()
        r_hist = max(np.mean([o.reward for *_, o in history]), 1 / env.followers)
        warm = [(ctx, a, o.reward / r_hist) for ctx, a, o in history]
        ref, ref_views = env.habit_reference(), env.habit_reference_views()
        for name, factory in agents.items():
            agent = factory(seed)
            agent.warm_start(warm)
            for t in range(cfg.horizon):
                ctx = env.context(t)
                action, propensity = agent.act(ctx)
                out = env.step(t, action)
                agent.update(ctx, action, out.reward / r_hist)
                rows.append((
                    cfg.drift, seed, name, t, action, propensity,
                    out.expected / ref, out.oracle / ref, out.expected_views / ref_views,
                    out.oracle_views / ref_views, out.expected_rate, out.reward / ref,
                ))
    return pd.DataFrame(rows, columns=[
        "drift", "account", "agent", "t", "action", "propensity",
        "reward", "oracle", "views", "oracle_views", "rate", "observed_reward",
    ])


# ---- metrics -------------------------------------------------------------------


def _ci(values: np.ndarray) -> float:
    values = values[~np.isnan(values)]
    return 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")


def _pct_oracle_curve(g: pd.DataFrame) -> pd.Series:
    """Mean over accounts of reward/oracle at each step, smoothed (ROLLING)."""
    frac = (g.pivot(index="t", columns="account", values="reward")
            / g.pivot(index="t", columns="account", values="oracle"))
    return frac.mean(axis=1).rolling(ROLLING, min_periods=1).mean()


def _posts_to(curve: pd.Series, threshold: float = 0.9, start: int = 0) -> float:
    """Posts (counted from `start`) until the account-averaged learning curve
    first reaches `threshold` of the oracle; NaN if never within the horizon."""
    after = curve[curve.index >= start]
    hit = np.flatnonzero(after.to_numpy() >= threshold)
    return float(hit[0] + 1) if len(hit) else float("nan")


def summarize(steps: pd.DataFrame, horizon: int, drift_start: int | None) -> pd.DataFrame:
    steps = steps.assign(regret=steps.oracle - steps.reward)
    out = []
    for agent, g in steps.groupby("agent", sort=False):
        per_account = g.groupby("account")
        cum = per_account.regret.sum().to_numpy()
        curve = _pct_oracle_curve(g)
        row = {
            "agent": agent, "n_accounts": len(cum),
            "cum_regret": cum.mean(), "cum_regret_ci95": _ci(cum),
            "reward_vs_habit": g.reward.mean(), "views_vs_habit": g.views.mean(),
            "posts_to_90": _posts_to(curve),
        }
        for lo, hi in WINDOWS:
            w = g[(g.t >= lo) & (g.t < hi)]
            if len(w):
                row[f"pct_oracle_{lo}_{hi}"] = 100 * w.reward.sum() / w.oracle.sum()
        if drift_start is not None:
            after = g[(g.t >= drift_start) & (g.t < drift_start + 50)]
            vals = after.groupby("account").regret.sum().to_numpy()
            row["regret_50_after_drift"] = vals.mean()
            row["regret_50_after_drift_ci95"] = _ci(vals)
            # Only meaningful for an abrupt change; a slow drift starts while the
            # curve is still above 90%, so "recovery" would be trivially 1.
            if (g.drift == "abrupt").all():
                row["recovery_posts"] = _posts_to(curve, start=drift_start)
        out.append(row)
    return pd.DataFrame(out).sort_values("cum_regret").reset_index(drop=True)


# ---- figures -------------------------------------------------------------------


def plot_regret(steps: pd.DataFrame, title: str, path: Path, drift_start: int | None) -> None:
    fig, ax = viz.new_figure()
    steps = steps.assign(regret=steps.oracle - steps.reward)
    for agent, g in steps.groupby("agent", sort=False):
        cum = g.pivot(index="t", columns="account", values="regret").cumsum()
        mean = cum.mean(axis=1)
        ci = 1.96 * cum.std(axis=1, ddof=1) / np.sqrt(cum.shape[1])
        color = viz.color_for(agent)
        ax.plot(mean.index + 1, mean, color=color, linewidth=2,
                linestyle="--" if viz.is_baseline(agent) else "-", label=viz.display_name(agent))
        ax.fill_between(mean.index + 1, mean - ci, mean + ci, color=color, alpha=0.12, linewidth=0)
    if drift_start is not None:
        ax.axvline(drift_start, color=viz.TEXT_MUTED, linewidth=1, linestyle=":")
        ax.text(drift_start, ax.get_ylim()[1], " audience change", color=viz.TEXT_MUTED, fontsize=8, va="top")
    viz.style_axes(ax, title, "Posts", "Cumulative regret (× habit reward)")
    viz.legend(ax)
    viz.save(fig, path)


def plot_pct_oracle(steps: pd.DataFrame, title: str, path: Path, drift_start: int | None) -> None:
    fig, ax = viz.new_figure()
    for agent, g in steps.groupby("agent", sort=False):
        mean = _pct_oracle_curve(g)
        ax.plot(mean.index + 1, 100 * mean, color=viz.color_for(agent), linewidth=2,
                linestyle="--" if viz.is_baseline(agent) else "-", label=viz.display_name(agent))
    ax.axhline(90, color=viz.TEXT_MUTED, linewidth=1, linestyle=":")
    ax.text(1, 90.5, "90% of oracle", color=viz.TEXT_MUTED, fontsize=8, va="bottom")
    if drift_start is not None:
        ax.axvline(drift_start, color=viz.TEXT_MUTED, linewidth=1, linestyle=":")
    ax.set_ylim(top=100)
    viz.style_axes(ax, title, "Posts", "Expected reward, % of oracle (10-post mean)")
    viz.legend(ax)
    viz.save(fig, path)


def write_markdown(summary: pd.DataFrame, path: Path, header: str) -> None:
    table = pd.DataFrame({"Agent": summary.agent.map(viz.display_name)})
    table["Cum. regret"] = [f"{m:.1f} ± {c:.1f}" for m, c in zip(summary.cum_regret, summary.cum_regret_ci95)]
    for lo, hi in WINDOWS:
        col = f"pct_oracle_{lo}_{hi}"
        if col in summary:
            table[f"% oracle, posts {lo}–{hi}"] = summary[col].round(1)
    table["Reward vs habit"] = summary.reward_vs_habit.round(2)
    table["Reach vs habit"] = summary.views_vs_habit.round(2)
    table["Posts to 90%"] = summary.posts_to_90.map(lambda x: "never" if np.isnan(x) else f"{x:.0f}")
    if "regret_50_after_drift" in summary:
        table["Regret, 50 posts after change"] = [
            f"{m:.1f} ± {c:.1f}" for m, c in zip(summary.regret_50_after_drift, summary.regret_50_after_drift_ci95)]
        if "recovery_posts" in summary:
            table["Recovery to 90% (posts)"] = summary.recovery_posts.map(lambda x: "never" if np.isnan(x) else f"{x:.0f}")
    path.write_text(f"{header}\n\n{table.to_markdown(index=False)}\n")


# ---- commands --------------------------------------------------------------------


def run(cfg: RunConfig, params: SimParams, tuned: dict, tag: str | None = None) -> pd.DataFrame:
    agents = build_agents(tuned)
    steps = simulate(params, agents, cfg)
    drift_start = cfg.horizon // 2 if cfg.drift != "none" else None  # BanditSim default
    summary = summarize(steps, cfg.horizon, drift_start)

    tag = tag or (cfg.drift + ("" if cfg.fixed_format is None else f"_format{cfg.fixed_format}"))
    out = RESULTS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    steps.to_csv(out / "steps.csv.gz", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    header = (f"### Bandits — drift: {cfg.drift}, format: {'free' if cfg.fixed_format is None else cfg.fixed_format}\n\n"
              f"{cfg.accounts} simulated accounts × {cfg.horizon} posts, params: {params.source}, tuned: {tuned}")
    write_markdown(summary, out / "summary.md", header)
    label = {"none": "stable audience", "slow": "slow audience drift", "abrupt": "abrupt audience change"}[cfg.drift]
    plot_regret(steps, f"Cumulative regret — {label}", out / "regret.png", drift_start)
    plot_pct_oracle(steps, f"Learning curves — {label}", out / "pct_oracle.png", drift_start)
    print((out / "summary.md").read_text())
    return summary


def tune(params: SimParams, accounts: int, horizon: int) -> dict:
    """Grid search on tuning seeds (disjoint from evaluation accounts),
    criterion = mean cumulative regret. α, v, ε on a stable audience; the
    discounted agent's (α, γ) jointly on an abrupt audience change — forgetting
    only helps if the agent also explores enough to notice the change."""
    stable = RunConfig(accounts=accounts, horizon=horizon, seed_offset=TUNE_SEED_OFFSET)
    grids = {
        "linucb_alpha": (stable, [0.05, 0.1, 0.2, 0.5, 1.0, 2.0], lambda x: (lambda s: LinearUCB(x, seed=s))),
        "lints_v": (stable, [0.02, 0.05, 0.1, 0.2, 0.5], lambda x: (lambda s: LinearTS(x, seed=s))),
        "epsilon": (stable, [0.01, 0.02, 0.05, 0.1, 0.2], lambda x: (lambda s: GreedyAgent(x, seed=s))),
    }
    best, table = {}, []

    def search(key, cfg, values, make):
        agents = {f"{key}={x}": make(x) for x in values}
        steps = simulate(params, agents, cfg)
        regret = (steps.oracle - steps.reward).groupby([steps.agent, steps.account]).sum().groupby(level=0).mean()
        for name, value in regret.items():
            table.append({"param": key, "value": name.split("=")[1], "drift": cfg.drift,
                          "cum_regret": round(float(value), 2)})
        winner = regret.idxmin().split("=")[1]
        print(f"{key}: " + ", ".join(f"{n.split('=')[1]}→{v:.1f}" for n, v in regret.items()) + f"  ⇒ {winner}")
        return winner

    for key, (cfg, values, make) in grids.items():
        best[key] = float(search(key, cfg, values, make))
    pairs = [f"{a}/{g}" for a in (0.1, 0.2, 0.3, 0.5) for g in (0.95, 0.98, 0.99)]
    winner = search("disc_alpha/gamma", replace(stable, drift="abrupt"), pairs,
                    lambda x: (lambda s: LinearUCB(float(x.split("/")[0]), gamma=float(x.split("/")[1]), seed=s)))
    best["disc_alpha"], best["gamma"] = map(float, winner.split("/"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TUNED_PATH.write_text(json.dumps({"best": best, "grid": table, "params_source": params.source,
                                      "accounts": accounts, "horizon": horizon}, indent=2))
    return best


def load_tuned() -> dict:
    if TUNED_PATH.exists():
        return json.loads(TUNED_PATH.read_text())["best"]
    print("No tuned.json yet — using defaults (run `tune` first for the report).")
    return DEFAULT_TUNED


def sensitivity(params: SimParams, tuned: dict, accounts: int, horizon: int) -> pd.DataFrame:
    """When does exploration pay off? Vary how much the account brings:
    history length (warm start) × how informed the creator's habit is."""
    agents = build_agents(tuned)
    rows, curves = [], {}
    for n_history in (2, 5, 20):
        for skill in (0.0, 1.0):
            cfg = RunConfig(accounts, horizon, n_history=n_history, habit_skill=skill)
            steps = simulate(params, agents, cfg)
            summary = summarize(steps, horizon, None)
            for _, r in summary.iterrows():
                rows.append({"history": n_history, "habit_skill": skill, "agent": r.agent,
                             "cum_regret": r.cum_regret, "cum_regret_ci95": r.cum_regret_ci95,
                             "pct_oracle_0_50": 100 * steps[(steps.agent == r.agent) & (steps.t < 50)].pipe(
                                 lambda w: w.reward.sum() / w.oracle.sum()),
                             "posts_to_90": r.posts_to_90})
            curves[(n_history, skill)] = {a: _pct_oracle_curve(g) for a, g in steps.groupby("agent", sort=False)}
    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False)

    pivot = df.pivot_table(index="agent", columns=["history", "habit_skill"], values="cum_regret", sort=False)
    pivot.index = pivot.index.map(viz.display_name)
    pivot.columns = [f"hist {h}, skill {k:g}" for h, k in pivot.columns]
    (out / "summary.md").write_text(
        "### Sensitivity — cumulative regret (lower is better)\n\n"
        f"{accounts} accounts × {horizon} posts; history = past posts used as warm start; "
        "skill 0 = creator's habit unrelated to what works, 1 = partly informed.\n\n"
        f"{pivot.round(1).to_markdown()}\n")

    # Small multiples: one panel per condition, same y-axis.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(viz.SURFACE)
    for j, n_history in enumerate((2, 5, 20)):
        for i, skill in enumerate((0.0, 1.0)):
            ax = axes[i, j]
            for agent, curve in curves[(n_history, skill)].items():
                ax.plot(curve.index + 1, 100 * curve, color=viz.color_for(agent), linewidth=1.6,
                        linestyle="--" if viz.is_baseline(agent) else "-", label=viz.display_name(agent))
            ax.axhline(90, color=viz.TEXT_MUTED, linewidth=0.8, linestyle=":")
            viz.style_axes(ax, f"history {n_history} · habit skill {skill:g}",
                           "Posts" if i == 1 else "", "% of oracle" if j == 0 else "")
            ax.title.set_fontsize(10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=viz.TEXT, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("When does exploration pay off?", x=0.01, ha="left", color=viz.TEXT, fontsize=12, fontweight="bold")
    viz.save(fig, out / "learning_curves.png")
    print((out / "summary.md").read_text())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.rl.experiments.bandits")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tune")
    p.add_argument("--accounts", type=int, default=30)
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p.add_argument("--params", help="sim params JSON (default: data/rl/sim_params.json if present)")
    p = sub.add_parser("run")
    p.add_argument("--accounts", type=int, default=50)
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p.add_argument("--drift", choices=[*DRIFTS, "all"], default="all")
    p.add_argument("--fixed-format", type=int, choices=[0, 1])
    p.add_argument("--params")
    p = sub.add_parser("sensitivity")
    p.add_argument("--accounts", type=int, default=50)
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p.add_argument("--params")
    args = parser.parse_args()

    params = load_params(args.params)
    print(f"Simulator params: {params.source}")
    if args.command == "tune":
        tune(params, args.accounts, args.horizon)
        return
    tuned = load_tuned()
    if args.command == "sensitivity":
        sensitivity(params, tuned, args.accounts, args.horizon)
        return
    for drift in (DRIFTS if args.drift == "all" else [args.drift]):
        run(RunConfig(args.accounts, args.horizon, drift, args.fixed_format), params, tuned)


if __name__ == "__main__":
    main()
