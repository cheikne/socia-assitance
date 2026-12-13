"""Population prior for the in-app bandit (milestone 3).

A newly connected account has no posting history the bandit can learn from,
so its model starts from the *population* pattern measured on real YouTube
channels (calibrated simulator parameters): global time-of-week and format
effects. It is injected as one pseudo-observation per action, i.e. the prior
weighs as much as one real post per action and is quickly overridden by the
account's own results.

    python -m app.rl.prior --params data/rl/sim_params.json   # → app/rl/priors/population_prior.json

The JSON is committed with the code (the backend image doesn't ship data/).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from app.rl.actions import ACTION_FORMAT, ACTION_SLOT, N_ACTIONS
from app.rl.sim.params import SimParams, load_params

PRIOR_PATH = Path(__file__).parent / "priors" / "population_prior.json"


def action_values(params: SimParams) -> np.ndarray:
    """Expected engagement per follower of each action relative to the
    average action (mean 1), from the global effects only."""
    log_v = (np.array(params.reach_slot)[ACTION_SLOT] + np.array(params.rate_slot)[ACTION_SLOT]
             + np.array(params.reach_format)[ACTION_FORMAT] + np.array(params.rate_format)[ACTION_FORMAT])
    v = np.exp(log_v)
    return v / v.mean()


def export(params: SimParams, path: Path = PRIOR_PATH) -> dict:
    prior = {"source": params.source, "values": action_values(params).round(4).tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(prior, indent=2))
    return prior


def load_prior(path: Path = PRIOR_PATH) -> np.ndarray:
    if path.exists():
        values = np.array(json.loads(path.read_text())["values"])
        assert len(values) == N_ACTIONS
        return values
    return np.ones(N_ACTIONS)  # no prior: every action looks average


def prior_source(path: Path = PRIOR_PATH) -> str:
    return "population:" + (json.loads(path.read_text())["source"] if path.exists() else "none")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.rl.prior")
    parser.add_argument("--params", help="calibrated sim params JSON (default data/rl/sim_params.json)")
    args = parser.parse_args()
    prior = export(load_params(args.params))
    best = np.argsort(prior["values"])[::-1][:5]
    from app.rl.actions import label
    print(f"Wrote {PRIOR_PATH} from {prior['source']}. Top actions: "
          + ", ".join(f"{label(int(a))} ({prior['values'][a]:.2f})" for a in best))


if __name__ == "__main__":
    main()
