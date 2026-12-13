"""Milestone 2: posting history, fatigue and WAIT (docs/rl_spec.md §4–5).

    python -m app.rl.experiments.sequential grid                 # all fatigue settings, both value sources
    python -m app.rl.experiments.sequential grid --source true   # one value source only

For every fatigue setting (form × strength α × memory τ) and value source
(true slot values / learned bandit estimates):
  1. tune the myopic threshold θ on tuning accounts,
  2. train differential Q-learning and a DQN on training accounts,
  3. evaluate every policy on the same held-out accounts (common random numbers).

Value is total expected engagement over 12 weeks, in units of "one usual
post" (the creator's typical post without fatigue), so 40 ≈ the value of 40
typical posts.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.rl.agents.sequential import (
    VALUE_SOURCES,
    HabitPolicy,
    QLearningPolicy,
    ThresholdPolicy,
    WeekdayEveningPolicy,
    run_episode,
)
from app.rl.experiments import plotting as viz
from app.rl.sim.fatigue import FORMS, Fatigue
from app.rl.sim.mdp_env import PostingEnv
from app.rl.sim.params import SimParams, load_params

RESULTS_DIR = Path("data/rl/results/sequential")
ALPHAS = (0.0, 0.1, 0.3, 0.5)
TAUS_H = (12.0, 48.0, 168.0)
THETAS = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)  # 0 = ASAP; wide so the baseline is never edge-capped

TRAIN_SEEDS = range(20_000, 21_000)
TUNE_SEEDS = range(30_000, 30_040)
EVAL_SEEDS = range(1_000, 1_050)   # disjoint from the exploratory runs (0–39)
DQN_SEEDS = 3                      # DQN runs per setting; best on TUNE_SEEDS is evaluated


@dataclass(frozen=True)
class Setting:
    form: str
    alpha: float
    tau_h: float
    source: str

    @property
    def fatigue(self) -> Fatigue:
        return Fatigue(self.form, self.alpha, self.tau_h)


def _evaluate(params: SimParams, setting: Setting, agent, seeds) -> list[dict]:
    return [run_episode(PostingEnv(params, s, setting.fatigue), agent) for s in seeds]


def run_setting(params: SimParams, setting: Setting, n_train: int) -> list[dict]:
    # 1. Tune the myopic threshold.
    scores = {th: np.mean([r["value"] for r in _evaluate(params, setting, ThresholdPolicy(th, setting.source), TUNE_SEEDS)])
              for th in THETAS}
    theta = max(scores, key=scores.get)

    # 2. Train Q-learning (one table shared across training accounts).
    q = QLearningPolicy(lr=0.1, epsilon=0.1, value_source=setting.source)
    for s in TRAIN_SEEDS[:n_train]:
        run_episode(PostingEnv(params, s, setting.fatigue), q)
    q.epsilon = 0.02  # keeps learning online, explores less

    # 2b. Train the DQN on the same accounts (frozen at evaluation).
    import torch

    from app.rl.agents.dqn import DQNPolicy
    torch.set_num_threads(1)  # one process per setting already uses every core
    candidates = []
    for seed in range(DQN_SEEDS):
        model = DQNPolicy(value_source=setting.source, seed=seed)
        for s in TRAIN_SEEDS[:n_train]:
            run_episode(PostingEnv(params, s, setting.fatigue), model)
        model.training = False
        score = np.mean([r["value"] for r in _evaluate(params, setting, model, TUNE_SEEDS)])
        candidates.append((score, seed, model))
    tune_scores = [c[0] for c in candidates]
    _, dqn_seed, dqn = max(candidates, key=lambda c: c[0])

    # 3. Evaluate on held-out accounts.
    agents = {
        "habit": HabitPolicy(), "peak_hours": WeekdayEveningPolicy(),
        "asap": ThresholdPolicy(0.0, setting.source), "threshold": ThresholdPolicy(theta, setting.source),
        "q_learning": q, "dqn": dqn,
    }
    rows = []
    for name, agent in agents.items():
        for seed, res in zip(EVAL_SEEDS, _evaluate(params, setting, agent, EVAL_SEEDS)):
            rows.append({**setting.__dict__, "agent": name, "account": seed, "theta": theta,
                         "dqn_seed": dqn_seed, "dqn_tune_min": min(tune_scores),
                         "dqn_tune_max": max(tune_scores), **res})
    return rows


def _paired_gain(df: pd.DataFrame, a: str, b: str) -> tuple[float, float]:
    """Mean % gain of agent a over agent b across accounts, with 95% CI."""
    pa = df[df.agent == a].set_index("account").value
    pb = df[df.agent == b].set_index("account").value
    diff = 100 * (pa - pb) / pb.mean()
    return float(diff.mean()), float(1.96 * diff.std(ddof=1) / np.sqrt(len(diff)))


LEARNERS = ("q_learning", "dqn")


def summarize(df: pd.DataFrame, source: str, out: Path) -> pd.DataFrame:
    rows = []
    for (form, alpha, tau), g in df.groupby(["form", "alpha", "tau_h"]):
        means = g.groupby("agent").value.mean()
        row = {"form": form, "alpha": alpha, "tau_h": tau, "theta": g.theta.iloc[0],
               **{f"value_{a}": means[a] for a in means.index}}
        for a in ("threshold", *LEARNERS):
            sub = g[g.agent == a]
            row[f"posts_week_{a}"] = sub.posts_per_week.mean()
            row[f"fatigue_{a}"] = sub.mean_fatigue.mean()
        for a in LEARNERS:
            row[f"{a}_gain"], row[f"{a}_gain_ci"] = _paired_gain(g, a, "threshold")
        # Stability: how far apart the DQN seeds scored on the tuning accounts.
        row["dqn_seed_spread_pct"] = 100 * (g.dqn_tune_max.iloc[0] - g.dqn_tune_min.iloc[0]) / g.dqn_tune_max.iloc[0]
        rows.append(row)
    s = pd.DataFrame(rows)
    # Gain attributable to posting history = gain at this fatigue − gain with no fatigue
    # (the α=0 gain is the value of planning with limited content alone).
    for a in LEARNERS:
        base = s.loc[s.alpha == 0, f"{a}_gain"].iloc[0]
        s[f"{a}_history_gain"] = s[f"{a}_gain"] - base
    s.to_csv(out / "summary.csv", index=False)

    lines = [f"### Sequential setting — value source: {source}", "",
             f"{len(EVAL_SEEDS)} held-out accounts × 12 weeks. Cells: % gain over the tuned myopic threshold "
             "(paired, 95% CI). The α=0 row is the value of planning with limited content alone; the "
             "difference between a row and α=0 is the part due to posting history.", ""]
    for a in LEARNERS:
        lines += [f"#### {viz.display_name(a)} vs tuned threshold", ""]
        for form in FORMS:
            sub = s[s.form == form]
            t = sub.pivot(index="alpha", columns="tau_h", values=f"{a}_gain")
            c = sub.pivot(index="alpha", columns="tau_h", values=f"{a}_gain_ci")
            cells = t.round(1).astype(str) + " ± " + c.round(1).astype(str)
            cells.index = [f"α={x:g}" for x in cells.index]
            cells.columns = [f"τ={x:g}h" for x in cells.columns]
            lines += [f"**{form}**", "", cells.to_markdown(), ""]
    spread = s.pivot_table(index="alpha", columns=["form", "tau_h"], values="dqn_seed_spread_pct").round(0)
    lines += ["DQN stability — gap between best and worst of the seeds on tuning accounts (% of best):", "",
              spread.to_markdown(), ""]
    agents = ["habit", "peak_hours", "asap", "threshold", *LEARNERS]
    table = s[["form", "alpha", "tau_h"] + [f"value_{a}" for a in agents]
              + [f"posts_week_{a}" for a in ("threshold", *LEARNERS)]]
    table = table.rename(columns={f"value_{a}": viz.display_name(a) for a in agents})
    lines += ["All values (total over 12 weeks, in usual posts) and posts per week:", "",
              table.round(2).to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines))
    plot_gain_heatmap(s, source, out / "gain_heatmap.png")
    return s


def plot_gain_heatmap(s: pd.DataFrame, source: str, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#d95926", "#f0efec", "#2a78d6"])
    cols = [f"{a}_gain" for a in LEARNERS]
    lim = max(5.0, float(np.abs(s[cols]).quantile(0.95).max()))
    fig, axes = plt.subplots(len(LEARNERS), len(FORMS), figsize=(11, 6.4), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(viz.SURFACE)
    for i, agent in enumerate(LEARNERS):
        for j, form in enumerate(FORMS):
            ax = axes[i, j]
            t = s[s.form == form].pivot(index="alpha", columns="tau_h", values=f"{agent}_gain")
            im = ax.imshow(t.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
            for r in range(t.shape[0]):
                for c in range(t.shape[1]):
                    ax.text(c, r, f"{t.iat[r, c]:+.0f}%", ha="center", va="center", fontsize=8, color=viz.TEXT)
            ax.set_xticks(range(t.shape[1]), [f"τ={x:g}h" for x in t.columns], fontsize=8, color=viz.TEXT_MUTED)
            ax.set_yticks(range(t.shape[0]), [f"α={a:g}" for a in t.index], fontsize=8, color=viz.TEXT_MUTED)
            ax.set_title(f"{viz.display_name(agent)} · {form} fatigue", loc="left", color=viz.TEXT,
                         fontsize=10, fontweight="bold")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("vs tuned myopic threshold (%)", color=viz.TEXT_MUTED, fontsize=8)
    cbar.ax.tick_params(labelsize=7, colors=viz.TEXT_MUTED, length=0)
    cbar.outline.set_visible(False)
    title = "true slot values" if source == "true" else "learned slot values (bandit)"
    fig.suptitle(f"Does planning ahead pay off? — {title}", x=0.01, ha="left",
                 color=viz.TEXT, fontsize=12, fontweight="bold")
    fig.savefig(path, facecolor=viz.SURFACE, bbox_inches="tight")
    plt.close(fig)


def _worker(args):
    params_dict, setting, n_train = args
    return run_setting(SimParams(**params_dict), setting, n_train)


def grid(params: SimParams, sources: list[str], n_train: int, workers: int) -> None:
    from dataclasses import asdict

    for source in sources:
        settings = [Setting(f, a, tau, source) for f in FORMS for a in ALPHAS for tau in TAUS_H
                    if not (a == 0 and (f != "exp" or tau != 48.0))]  # α=0 is the same for every form/τ
        print(f"[{source}] {len(settings)} settings on {workers} workers…", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, res in enumerate(pool.map(_worker, [(asdict(params), s, n_train) for s in settings]), 1):
                rows += res
                print(f"  {i}/{len(settings)} {settings[i - 1].fatigue.label}", flush=True)
        df = pd.DataFrame(rows)
        # Copy the α=0 control into every form/τ cell so the tables are complete.
        control = df[df.alpha == 0]
        df = pd.concat([df[df.alpha > 0]] + [
            control.assign(form=f, tau_h=tau) for f in FORMS for tau in TAUS_H], ignore_index=True)
        out = RESULTS_DIR / source
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "episodes.csv.gz", index=False)
        (out / "config.json").write_text(json.dumps({
            "params_source": params.source, "n_train": n_train, "eval_accounts": len(EVAL_SEEDS),
            "thetas": THETAS, "alphas": ALPHAS, "taus_h": TAUS_H, "dqn_seeds": DQN_SEEDS}, indent=2))
        summarize(df, source, out)
        print((out / "summary.md").read_text().split("All values")[0])


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.rl.experiments.sequential")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("grid")
    p.add_argument("--source", choices=[*VALUE_SOURCES, "all"], default="all")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--params")
    args = parser.parse_args()
    params = load_params(args.params)
    print(f"Simulator params: {params.source}")
    grid(params, list(VALUE_SOURCES) if args.source == "all" else [args.source], args.n_train, args.workers)


if __name__ == "__main__":
    main()
