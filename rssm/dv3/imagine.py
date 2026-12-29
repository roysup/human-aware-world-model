"""Imagination for the DreamerV3-aligned actor-critic.

Reference: dreamerv3/agent.py:188-216 (Agent.loss, imagination part) and dreamerv3/rssm.py:94-118 (RSSM.imagine) at
e3f0224, with ac_grads False and imag_last 0 (configs.yaml), so every one of the B * T posterior states of the batch
starts an imagined trajectory and nothing in imagination carries gradients.

  starts    rssm.starts(entries, K): the last K = T entries of every sequence, flattened in (B, T) order to B * T starts
  policy    applied to sg(carry) at every step (rssm.py:96; agent.py:192): the ego action is sampled from the actor,
            the partner action from the partner head (the imagined teammate is the predictor's marginal); both
            enter the core as the joint action {ego, partner}
  imagine   H = 15 prior steps (configs.yaml imag_length)
  first     the posterior feat of the start (deter, stoch, logit) is prepended: imgfeat has H + 1 steps, step 0 = start
  lastact   the policy at the last imagined state completes imgact to H + 1 steps (agent.py:197-200); imgact[:, i] is
            the action taken at imgfeat[:, i]
  reward    reward-head prediction on every imagined feat (agent.py:205, self.rew(inp, 2).pred()); imag_loss reads the
            reward of the transition i -> i+1 at step i + 1 (lambda_return uses rew[:, 1:])
Everything is computed under torch.no_grad(): with ac_grads False DV3 stops the gradient of first and of every imagined
feat (agent.py:196), the actions are samples, and the reward reaches the losses only inside stop-gradients.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import torch

IMAG_HORIZON = 15                     # configs.yaml imag_length


def make_policy(rssm, actor, partner_head, generator: Optional[torch.Generator] = None) -> Callable:
    """agent.py:192 policyfn: sample(pol(feat2tensor(feat))), here for the joint action {ego (actor), partner}."""
    def policy(carry: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = rssm.feat2tensor(carry)
        if partner_head is None:                 # WM (wmdv3): ego-only dynamics, no imagined teammate action
            return {"ego": actor(x)["ego"].sample(generator)}
        return {"ego": actor(x)["ego"].sample(generator), "partner": partner_head(x).sample(generator)}
    return policy


@torch.no_grad()
def imagine(rssm, actor, partner_head, reward_head, entries: Dict[str, torch.Tensor], feat: Dict[str, torch.Tensor],
            horizon: int = IMAG_HORIZON, nlast: int = 0, generator: Optional[torch.Generator] = None,
            actions: Optional[Dict[str, torch.Tensor]] = None, index: Optional[torch.Tensor] = None):
    """Imagined trajectories from the posterior states of a training batch.

    entries / feat: outputs of RSSMv3.loss for a batch (B, T); nlast: imag_last (0 = all T steps).
    actions (optional, for tests): scripted joint actions {key: (B * K, horizon + 1)} instead of sampling;
    index (optional, for tests): class indices (B * K, horizon, stoch) of the imagined latent samples.
    Returns feat {deter, stoch, logit: (B * K, horizon + 1, ...)}, action {ego, partner: (B * K, horizon + 1)},
    reward (B * K, horizon + 1), tensor = feat2tensor(feat), and (B, K)."""
    B, T = feat["deter"].shape[:2]
    K = min(nlast or T, T)
    starts = rssm.starts(entries, K)
    policy = make_policy(rssm, actor, partner_head, generator)
    if actions is None:
        _, imgfeat, imgprevact = rssm.imagine(starts, policy, horizon, index, generator)
        lastact = policy({k: imgfeat[k][:, -1] for k in ("deter", "stoch")})
    else:
        _, imgfeat, imgprevact = rssm.imagine(starts, {k: v[:, :horizon] for k, v in actions.items()}, horizon,
                                              index, generator)
        lastact = {k: v[:, horizon] for k, v in actions.items()}
    first = {k: v[:, -K:].reshape(B * K, 1, *v.shape[2:]) for k, v in feat.items() if k in imgfeat}
    imgfeat = {k: torch.cat([first[k].detach(), imgfeat[k]], 1) for k in imgfeat}
    imgact = {k: torch.cat([imgprevact[k], lastact[k][:, None].to(imgprevact[k].dtype)], 1) for k in imgprevact}
    x = rssm.feat2tensor(imgfeat)
    reward = reward_head(x).pred()
    return {"feat": imgfeat, "action": imgact, "reward": reward, "tensor": x, "shape": (B, K)}
