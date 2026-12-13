"""DQN for the sequential posting problem — same POST/WAIT decision as the
tabular agent, but over a continuous state (exact gaps since the last three
posts, exact slot values, queue), so it is not limited by discretization.

Average-reward (differential) targets as in the tabular agent, for the same
reason (continuing task; discounted values swamp the POST-vs-WAIT gap):

    δ = r − ρ + max_a' Q_target(s', a') − Q(s, a),     ρ ← ρ + β · mean(δ)

Standard DQN machinery otherwise [Mnih et al., 2015]: experience replay,
target network (Double-DQN targets), ε-greedy with linear decay, Huber
loss, Adam. Invalid POST (empty queue) is masked out of acting and targets.

Single training runs proved unstable (some seeds collapse), so the
experiment trains several seeds per setting and selects one on tuning
accounts — the same treatment the threshold baseline's θ gets.
"""

import numpy as np
import torch
from torch import nn

from app.rl.agents.sequential import SeqAgent
from app.rl.sim.mdp_env import MAX_GAP_H, WAIT, PostingEnv

N_FEATURES = 9


def dqn_features(agent: SeqAgent, env: PostingEnv, obs: np.ndarray, t: int) -> np.ndarray:
    t = min(t, env.horizon - 1)
    mean, _ = agent.vm.current(env, t)
    gaps = sorted(g for g in ((env.t - p) * 6 for p in env.post_steps) if g <= MAX_GAP_H)[:3]
    gaps = (gaps + [MAX_GAP_H] * 3)[:3]
    return np.array([
        mean[0], mean[1], agent.vm.best_upcoming(env, t),
        obs[2] / env.queue_cap,
        *(g / 168.0 for g in gaps),
        obs[4] / 3.0, obs[5] / 7.0,
    ], dtype=np.float32)


class _Net(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return self.body(x)


class DQNPolicy(SeqAgent):
    name = "dqn"

    def __init__(self, value_source: str = "true", lr: float = 1e-3, batch: int = 64,
                 buffer: int = 50_000, target_every: int = 500, train_every: int = 4,
                 eps_start: float = 1.0, eps_end: float = 0.05, eps_decay_steps: int = 100_000,
                 beta: float = 1e-3, seed: int = 0):
        torch.manual_seed(seed)
        self.value_source = value_source
        self.net, self.target = _Net(), _Net()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.batch, self.target_every, self.train_every = batch, target_every, train_every
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.beta, self.rho = beta, 0.0
        self.rng = np.random.default_rng(seed)
        self.buf_s = np.zeros((buffer, N_FEATURES), np.float32)
        self.buf_s2 = np.zeros((buffer, N_FEATURES), np.float32)
        self.buf_a = np.zeros(buffer, np.int64)
        self.buf_r = np.zeros(buffer, np.float32)
        self.buf_valid2 = np.zeros(buffer, bool)  # POST allowed in s'
        self.size = self.ptr = self.steps = 0
        self.training = True

    @property
    def epsilon(self) -> float:
        if not self.training:
            return 0.0
        frac = min(1.0, self.steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, env, obs):
        self._s = dqn_features(self, env, obs, env.t)
        if obs[2] == 0:
            self._choice = 0
            return WAIT
        if self.rng.random() < self.epsilon:
            self._choice = int(self.rng.integers(2))
        else:
            with torch.no_grad():
                self._choice = int(self.net(torch.from_numpy(self._s)).argmax())
        return self._post_best_format(env, env.t) if self._choice == 1 else WAIT

    def observe(self, env, t, obs, action, reward, next_obs, info, done):
        super().observe(env, t, obs, action, reward, next_obs, info, done)
        if not self.training:
            return
        i = self.ptr
        self.buf_s[i], self.buf_a[i], self.buf_r[i] = self._s, self._choice, reward / self.vm.r_hist
        self.buf_s2[i] = dqn_features(self, env, next_obs, t + 1)
        self.buf_valid2[i] = next_obs[2] > 0
        self.ptr = (self.ptr + 1) % len(self.buf_r)
        self.size = min(self.size + 1, len(self.buf_r))
        self.steps += 1
        if self.size >= 1_000 and self.steps % self.train_every == 0:
            self._learn()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def _learn(self) -> None:
        idx = self.rng.integers(0, self.size, self.batch)
        s, s2 = torch.from_numpy(self.buf_s[idx]), torch.from_numpy(self.buf_s2[idx])
        a, r = torch.from_numpy(self.buf_a[idx]), torch.from_numpy(self.buf_r[idx])
        valid2 = torch.from_numpy(self.buf_valid2[idx])
        with torch.no_grad():
            # Double DQN [van Hasselt et al., 2016]: the online net picks a',
            # the target net scores it — curbs the overestimation that can
            # make one action's values run away and the policy collapse.
            online2 = self.net(s2)
            online2[:, 1] = torch.where(valid2, online2[:, 1], torch.tensor(-1e9))
            a2 = online2.argmax(dim=1, keepdim=True)
            target = r - self.rho + self.target(s2).gather(1, a2).squeeze(1)
        q = self.net(s).gather(1, a[:, None]).squeeze(1)
        delta = target - q
        loss = nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
        self.opt.step()
        self.rho += self.beta * float(delta.detach().mean())
