"""Shared chart style for report figures (static PNG, light background).

Palette: validated categorical slots (colorblind-safe adjacent pairs). Each
agent has a fixed color whatever subset is plotted — color follows the
entity, never its rank. Baselines are dashed, learning agents solid, so
identity never relies on color alone; every figure also ships a table.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#2b2b29"
TEXT_MUTED = "#6b6a63"
GRID = "#e6e5e0"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Fixed slot per agent family (prefix match on agent name).
AGENT_SLOTS = [
    ("linucb_disc", 7), ("linucb", 0), ("lints", 1), ("eps_greedy", 2), ("greedy", 3),
    ("habit", 4), ("peak_hours", 5), ("random", 6),
]
BASELINES = ("random", "peak_hours", "habit", "greedy", "eps_greedy")

DISPLAY = {
    "random": "Random", "peak_hours": "Peak-hours rule", "habit": "Account habit",
    "greedy": "Greedy", "eps_greedy": "ε-greedy", "linucb": "LinUCB", "lints": "Linear TS",
    "threshold": "Tuned threshold (myopic)", "q_learning": "Q-learning", "dqn": "DQN", "asap": "ASAP",
}


def color_for(agent: str) -> str:
    for prefix, slot in AGENT_SLOTS:
        if agent.startswith(prefix) or (prefix == "linucb_disc" and agent.startswith("linucb") and "_disc" in agent):
            return SERIES[slot]
    return TEXT_MUTED


def is_baseline(agent: str) -> bool:
    return any(agent.startswith(b) for b in BASELINES)


def display_name(agent: str) -> str:
    if agent.startswith("linucb") and "_disc" in agent:
        return f"Discounted LinUCB (γ={agent.split('_disc')[1]})"
    for prefix, name in DISPLAY.items():
        if agent.startswith(prefix):
            suffix = agent[len(prefix):].lstrip("_")
            return f"{name} ({suffix})" if suffix else name
    return agent


def style_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=0)


def new_figure(width: float = 7.5, height: float = 4.2):
    fig, ax = plt.subplots(figsize=(width, height), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def legend(ax) -> None:
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="center left", bbox_to_anchor=(1.01, 0.5))
    for line in leg.get_lines():
        line.set_linewidth(2)


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
