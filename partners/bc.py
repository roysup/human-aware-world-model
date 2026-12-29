"""BC network (numpy) and Carroll's stochastic BC agent with the 2019 unstuck rule.

Network: features -> 64 -> 64 -> 6 logits, tanh hidden units. Same shape as the
2019 stable-baselines MlpPolicy policy network used for BC (2 x 64, tanh),
with the same initialization scheme (orthogonal, gain sqrt(2) for hidden
layers, 0.01 for the logit layer, zero biases).

Pure numpy, so the human models need no torch / TF and give identical results
on every machine. Weights are saved as .npz with their metadata.

Agent: `CarrollBCAgent` reproduces `ImitationAgentFromPolicy` from the 2019
`imitation/behavioural_cloning.py` (stochastic=True, no_waits=False,
stuck_time=3):
  * keep the last stuck_time+1 = 4 (state, action) pairs for this agent;
  * if all 4 slots are filled and the agent's (position, orientation) is the
    same in the last 3 recorded states AND the current state, it is "stuck":
    set the probability of each of the last 3 actions to 0 and renormalize;
  * sample the action from the (possibly renormalized) distribution;
  * append (state, action) to the history.
This is NOT "take a uniformly random action"; it excludes the actions that
just failed to move the agent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

N_ACTIONS = 6
STAY = 4
HIDDEN = (64, 64)


def _ortho(rng, shape, gain):
    a = rng.standard_normal(shape)
    u, _, vt = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == shape else vt
    return (gain * q).astype(np.float64)


class MLP:
    """in_dim -> 64 -> 64 -> 6, tanh."""

    def __init__(self, in_dim: int, seed: int):
        rng = np.random.default_rng(seed)
        dims = [in_dim, *HIDDEN, N_ACTIONS]
        gains = [np.sqrt(2.0)] * len(HIDDEN) + [0.01]
        self.W = [_ortho(rng, (dims[i], dims[i + 1]), gains[i]) for i in range(len(dims) - 1)]
        self.b = [np.zeros(dims[i + 1]) for i in range(len(dims) - 1)]
        self.in_dim = in_dim

    # -- inference -----------------------------------------------------
    def logits(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float64)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.tanh(h @ W + b)
        return h @ self.W[-1] + self.b[-1]

    def probs(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(x)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    # -- training ------------------------------------------------------
    def loss_and_grads(self, x, y):
        acts = [np.asarray(x, dtype=np.float64)]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            acts.append(np.tanh(acts[-1] @ W + b))
        z = acts[-1] @ self.W[-1] + self.b[-1]
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        n = len(y)
        loss = -logp[np.arange(n), y].mean()
        g = np.exp(logp)
        g[np.arange(n), y] -= 1.0
        g /= n
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (1.0 - acts[i] ** 2)
        return loss, gW, gb

    def params(self):
        return self.W + self.b

    # -- io ------------------------------------------------------------
    def save(self, path: str, meta: dict):
        arrs = {f"W{i}": W for i, W in enumerate(self.W)}
        arrs.update({f"b{i}": b for i, b in enumerate(self.b)})
        np.savez(path, meta=json.dumps(meta), **arrs)

    @staticmethod
    def load(path: str):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        n = len([k for k in d.files if k.startswith("W")])
        m = MLP.__new__(MLP)
        m.W = [d[f"W{i}"] for i in range(n)]
        m.b = [d[f"b{i}"] for i in range(n)]
        m.in_dim = m.W[0].shape[0]
        return m, meta


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def evaluate_split(model: MLP, x, y) -> Dict[str, float]:
    p = model.probs(x)
    lp = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
    nll = float(lp.mean())
    pred = p.argmax(1)
    acc = float((pred == y).mean())
    ns = y != STAY
    ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(1)
    return {"nll": nll, "acc": acc,
            "non_stay_acc": float((pred[ns] == y[ns]).mean()) if ns.any() else float("nan"),
            "non_stay_nll": float(lp[ns].mean()) if ns.any() else float("nan"),
            "stay_nll": float(lp[~ns].mean()) if (~ns).any() else float("nan"),
            "entropy": float(ent.mean()),
            "mean_p_stay": float(p[:, STAY].mean()),
            "pred_stay_frac": float((pred == STAY).mean()),
            "n": int(len(y))}


# ----------------------------------------------------------------------
# Agent
# ----------------------------------------------------------------------
@dataclass
class _History:
    entries: List = field(default_factory=lambda: [None] * 4)


class CarrollBCAgent:
    """Stochastic BC agent with the 2019 unstuck rule. One instance per seat."""

    def __init__(self, model: MLP, stuck_time: int = 3, rng: Optional[np.random.Generator] = None,
                 stochastic: bool = True):
        self.model = model
        self.stuck_time = stuck_time
        self.history_length = stuck_time + 1
        self.rng = rng if rng is not None else np.random.default_rng()
        self.stochastic = stochastic
        self.reset()
        self.n_actions = 0
        self.n_stuck = 0
        # Passive diagnostics (read-only; they never touch the RNG or the action):
        # running sums of the model's own policy entropy and P(STAY), before unstuck.
        self.entropy_sum = 0.0
        self.p_stay_sum = 0.0

    def reset(self):
        self.history = [None] * self.history_length

    def _is_stuck(self, pos_and_or):
        if self.stuck_time == 0 or None in self.history:
            return False, []
        last = self.history[-self.stuck_time:]
        pos_ors = [h[0] for h in last] + [pos_and_or]
        if all(po == pos_ors[0] for po in pos_ors):
            return True, [h[1] for h in last]
        return False, []

    def act(self, features: np.ndarray, pos_and_or) -> int:
        """features: this agent's (D,) feature vector; pos_and_or: its (pos, orientation)."""
        p = self.model.probs(features[None])[0]
        self.entropy_sum += float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
        self.p_stay_sum += float(p[STAY])
        stuck, last_actions = self._is_stuck(pos_and_or)
        if stuck:
            p = p.copy()
            p[list(set(last_actions))] = 0.0
            p = p / p.sum()
            self.n_stuck += 1
        a = int(self.rng.choice(N_ACTIONS, p=p)) if self.stochastic else int(p.argmax())
        self.history = self.history[1:] + [(pos_and_or, a)]
        self.n_actions += 1
        return a

    # Resumable state (history, RNG, counters). The model is not part of it.
    def state_dict(self) -> dict:
        return {"history": [None if h is None else (tuple(map(tuple, h[0])), int(h[1])) for h in self.history],
                "rng": self.rng.bit_generator.state, "n_actions": self.n_actions, "n_stuck": self.n_stuck,
                "entropy_sum": self.entropy_sum, "p_stay_sum": self.p_stay_sum}

    def load_state_dict(self, d: dict) -> None:
        self.history = [None if h is None else (tuple(map(tuple, h[0])), int(h[1])) for h in d["history"]]
        self.rng.bit_generator.state = d["rng"]
        self.n_actions, self.n_stuck = int(d["n_actions"]), int(d["n_stuck"])
        self.entropy_sum, self.p_stay_sum = float(d["entropy_sum"]), float(d["p_stay_sum"])
