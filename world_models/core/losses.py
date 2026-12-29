"""Losses of the DreamerV3-aligned model: world model and actor-critic.

Reference: dreamerv3/agent.py:156-182 (Agent.loss, world-model part) and :237-240 (loss aggregation) at e3f0224;
actor-critic: agent.py:188-235 (imagination and replay parts of Agent.loss), 382-446 (imag_loss), 449-479 (repl_loss),
482-490 (lambda_return), with configs.yaml imag_loss / repl_loss / retnorm / valnorm / advnorm / horizon / contdisc.

  WorldModel   the world-model modules together: ObsSpec, Encoder, RSSMv3, Decoder, RewardHead, PartnerHead.
  wm_loss      as Agent.loss, world-model part:
                 tokens = Encoder(normalize(obs))            batched over (B, T) before the scan
                 RSSM.loss: observe (prevact, is_first resets) -> dyn = KL(sg(post)||prior), rep = KL(post||sg(prior)),
                            each max(., free nats 1) per step
                 rec  = ObsLikelihood NLL of the raw observation, summed over the observation   (decoder on feat)
                 rew  = TwoHot NLL of the INCOMING reward (reward[t] belongs to obs[t]); reward_grad True: no
                        stop-gradient on feat
                 partner = cross-entropy of the partner action a'_t (taken after observing obs_t) from feat_t,
                        masked where the action was not executed (is_last / act_valid False)  (adaptation; no DV3 term)
               total = sum_k scale_k * mean(loss_k) over (B, T); the partner term is the mean over unmasked steps.
               Scales: rec 1, rew 1, dyn 1, rep 0.1 (configs.yaml loss_scales), partner 1 (no DV3 counterpart).
               No continue term. The actor, critic and replay-value terms are below (ac_losses).

Reduction convention of the partner term (deviation from DV3's reduction)
  partner = sum_{b,t} mask * CE / max(1, sum_{b,t} mask)     (mean over the valid steps only)
  The mask is is_last, and act_valid if given. DV3 averages each of its own
  terms over all B * T steps (agent.py:240); with that rule the partner term would be smaller by the factor
  N_valid / (B * T), about 0.9975 for one is_last step per 401 stored steps of a 400-step episode. The valid-step mean
  is kept so that the weight of a counted step does not depend on how many steps of the batch are masked. A batch
  without valid steps gives a partner term of exactly 0 with exactly zero gradient. The per-step tensor losses["partner"] holds the masked CE
  (exactly 0 at masked steps); outs["partner_count"] is N_valid.

Actor-critic, ported line by line from agent.py with DV3's signatures:
  lambda_return(last, term, rew, val, boot, disc, lam)   val is unused, as in DV3
  imag_loss(act, rew, con, policy, value, slowvalue, retnorm, valnorm, advnorm, update, contdisc, slowtar, horizon,
            lam, actent, slowreg) -> losses {policy, value} (N, H), outs {ret, weight}, metrics
  repl_loss(last, term, rew, boot, value, slowvalue, valnorm, update, slowreg, slowtar, horizon, lam)
            -> losses {repval} (B, K - 1), outs {ret}, metrics
  ac_losses  agent.py:188-235: imagination from all B * T posterior states (imagine.py), imag_loss on the imagined
             trajectories, repl_loss on the replay sequence with boot = the imagination return at each start
             (agent.py:222) and repval_grad True (no stop-gradient on the replay feat). Configuration (configs.yaml):
             imag_loss {slowtar False, lam 0.95, actent 3e-4, slowreg 1}, repl_loss {slowtar False, lam 0.95,
             slowreg 1}, horizon 333, contdisc True, loss scales policy 1, value 1, repval 0.3.
  No continue head: the imagined continuation is the constant con = 1 - 1/horizon (what DV3's con head is trained
  towards when nothing terminates: agent.py:174-177 with contdisc). The return normalisers are world_models/core/normalize.py,
  reused unchanged (retnorm perc 5/95, rate 0.01, limit 1, debias False; valnorm and advnorm 'none').
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from .heads import PartnerHead, RewardHead
from .observation import Decoder, Encoder, ObsLikelihood, ObsSpec, categorical_nll
from .rssm import RSSMv3, SIZE12M

WM_LOSS_SCALES = {"rec": 1.0, "rew": 1.0, "dyn": 1.0, "rep": 0.1, "partner": 1.0}
AC_LOSS_SCALES = {"policy": 1.0, "value": 1.0, "repval": 0.3}                       # configs.yaml loss_scales
HORIZON = 333                                                                      # configs.yaml horizon
CONTDISC = True                                                                    # configs.yaml contdisc
IMAG_LOSS_KW = dict(contdisc=CONTDISC, slowtar=False, horizon=HORIZON, lam=0.95, actent=3e-4, slowreg=1.0)
REPL_LOSS_KW = dict(slowtar=False, horizon=HORIZON, lam=0.95, slowreg=1.0)


class WorldModel(nn.Module):
    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6):
        super().__init__()
        self.spec = spec or ObsSpec()
        self.encoder = Encoder(self.spec)
        self.rssm = RSSMv3(self.encoder.out_dim, act_space, **(rssm_kw or SIZE12M))
        feat_dim = self.rssm.deter + self.rssm.stoch * self.rssm.classes
        self.feat_dim = feat_dim
        self.decoder = Decoder(feat_dim, self.spec)
        self.reward_head = RewardHead(feat_dim)
        self.partner_head = PartnerHead(feat_dim, partner_actions)
        self.likelihood = ObsLikelihood(self.spec)

    def encode(self, obs_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.spec.normalize(obs_raw))


def partner_ce_mask(is_last: torch.Tensor, act_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Steps whose partner action enters the CE: not is_last (the terminal step's actions are not executed; after the
    replay annotation this also covers the last step of an abandoned episode) and, if given, act_valid."""
    m = ~is_last.bool()
    return m if act_valid is None else m & act_valid.bool()


def partner_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Per-step partner cross-entropy (B, T) (-Categorical.logp, no unimix) with masked steps set to exactly 0 (their
    targets are never read: the 0 stored for a non-executed action is not a label), and the number of counted steps.
    wm_loss reduces it as sum / max(1, count): the valid-step mean (module docstring)."""
    mask = mask.bool()
    tgt = torch.where(mask, target.long(), torch.zeros_like(target.long()))
    ce = categorical_nll(logits, tgt, -1)
    return torch.where(mask, ce, torch.zeros_like(ce)), mask.to(ce.dtype).sum()


def wm_loss(wm: WorldModel, carry: Dict[str, torch.Tensor], obs: torch.Tensor, prevact: Dict[str, torch.Tensor],
            is_first: torch.Tensor, reward: torch.Tensor, partner_action: torch.Tensor, partner_mask: torch.Tensor,
            scales: Optional[Dict[str, float]] = None, index: Optional[torch.Tensor] = None, generator=None):
    """World-model loss on one batch of replay windows (positions after the replay-context step).

    obs (B, T, 26, H, W) raw; prevact {ego, partner}: (B, T) actions that led into each step; is_first (B, T);
    reward (B, T) incoming reward (already composed: sparse + coef * shaped); partner_action (B, T) the partner action
    taken at each step; partner_mask (B, T) bool, False where that action was not executed (partner_ce_mask).
    Returns (total, losses {(B, T)}, outs) with outs: carry, entries, feat, prior, tokens, terms (the reduced terms:
    the mean over (B, T), except partner = the valid-step mean) and partner_count (the number of valid steps)."""
    scales = dict(WM_LOSS_SCALES, **(scales or {}))
    tokens = wm.encode(obs)                                            # (B, T, 384), before the scan
    carry, entries, kl, feat, mets, prior = wm.rssm.loss(carry, tokens, prevact, is_first, index, generator)
    x = wm.rssm.feat2tensor(feat)                                      # heads after the scan
    if hasattr(wm, "rec_nll"):                 # HAWM-Coupled-Separated (hawmmodsep: two decoders, entry-masked targets)
        rec = wm.rec_nll(x, obs)
    else:                                        # every other model: unchanged
        rec = wm.likelihood.nll(wm.decoder(x), obs)
    rew = wm.reward_head(x).loss(reward)
    if wm.partner_head is None:                  # WM (wmdv3, world_models/wm.py): no teammate model, no partner term
        n_partner = None
        losses = {"dyn": kl["dyn"], "rep": kl["rep"], "rec": rec, "rew": rew}
        terms = {k: v.mean() for k, v in losses.items()}
    else:                                        # every model with a teammate head (wm, HAWM)
        pce, n_partner = partner_ce(wm.partner_head(x).logits, partner_action, partner_mask)
        losses = {"dyn": kl["dyn"], "rep": kl["rep"], "rec": rec, "rew": rew, "partner": pce}
        terms = {k: v.mean() for k, v in losses.items() if k != "partner"}
        terms["partner"] = pce.sum() / n_partner.clamp(min=1.0)
    total = sum(scales[k] * terms[k] for k in terms)
    outs = {"carry": carry, "entries": entries, "feat": feat, "prior": prior, "tokens": tokens, "terms": terms,
            "partner_count": n_partner, "metrics": mets}
    return total, losses, outs


# ======================================================================================================== actor-critic
def lambda_return(last, term, rew, val, boot, disc, lam):
    """agent.py:482-490. rets[t] = rew[t+1] + live[t] * ((1 - cont[t]) * boot[t+1] + cont[t] * rets[t+1]),
    live = (1 - term[t+1]) * disc, cont = (1 - last[t+1]) * lam, rets[T-1] = boot[T-1]. Returns (B, T - 1)."""
    if not (last.shape == term.shape == rew.shape == val.shape == boot.shape):
        raise ValueError((last.shape, term.shape, rew.shape, val.shape, boot.shape))
    rets = [boot[:, -1]]
    live = (1 - term.to(rew.dtype))[:, 1:] * disc        # DV3: f32(term); rew's dtype (float32 in training) so that
    cont = (1 - last.to(rew.dtype))[:, 1:] * lam         # a float64 reference evaluation stays float64
    interm = rew[:, 1:] + (1 - cont) * live * boot[:, 1:]
    for t in reversed(range(live.shape[1])):
        rets.append(interm[:, t] + live[:, t] * cont[:, t] * rets[-1])
    return torch.stack(list(reversed(rets))[:-1], 1)


def imag_weight(con: torch.Tensor, contdisc: bool = CONTDISC, horizon: int = HORIZON) -> torch.Tensor:
    """agent.py:400-402: weight = cumprod(disc * con) / disc, disc = 1 with contdisc."""
    disc = 1 if contdisc else 1 - 1 / horizon
    return torch.cumprod(disc * con, 1) / disc


def _std(x: torch.Tensor) -> torch.Tensor:
    return ((x - x.mean()) ** 2).mean().sqrt()                 # jnp.std: population standard deviation


def imag_loss(act, rew, con, policy, value, slowvalue, retnorm, valnorm, advnorm, update, contdisc=True, slowtar=True,
              horizon=333, lam=0.95, actent=3e-4, slowreg=1.0):
    """agent.py:382-446 (defaults as DV3's function; the configuration is IMAG_LOSS_KW). act {key: (N, H+1)} for the
    keys of policy; rew, con (N, H+1); policy {key: CategoricalDist}; value / slowvalue: TwoHotDist; the normalisers
    are world_models.core.normalize.Normalize. Returns losses {policy, value} (N, H), outs {ret (N, H), weight (N, H+1)}, metrics."""
    losses, metrics = {}, {}
    voffset, vscale = valnorm.stats()
    val = value.pred() * vscale + voffset
    slowval = slowvalue.pred() * vscale + voffset
    tarval = slowval if slowtar else val
    disc = 1 if contdisc else 1 - 1 / horizon
    weight = imag_weight(con, contdisc, horizon)
    last = torch.zeros_like(con)
    term = 1 - con
    ret = lambda_return(last, term, rew, tarval, tarval, disc, lam)

    roffset, rscale = retnorm(ret, update)
    adv = (ret - tarval[:, :-1]) / rscale
    aoffset, ascale = advnorm(adv, update)
    adv_normed = (adv - aoffset) / ascale
    logpi = sum(v.logp(act[k].detach())[:, :-1] for k, v in policy.items())
    ents = {k: v.entropy()[:, :-1] for k, v in policy.items()}
    losses["policy"] = weight[:, :-1].detach() * -(logpi * adv_normed.detach() + actent * sum(ents.values()))

    voffset, vscale = valnorm(ret, update)
    tar_normed = (ret - voffset) / vscale
    tar_padded = torch.cat([tar_normed, 0 * tar_normed[:, -1:]], 1)
    losses["value"] = weight[:, :-1].detach() * (
        value.loss(tar_padded.detach()) + slowreg * value.loss(slowvalue.pred().detach()))[:, :-1]

    ret_normed = (ret - roffset) / rscale
    metrics["adv"] = adv.mean()
    metrics["adv_std"] = _std(adv)
    metrics["adv_mag"] = adv.abs().mean()
    metrics["rew"] = rew.mean()
    metrics["con"] = con.mean()
    metrics["ret"] = ret_normed.mean()
    metrics["val"] = val.mean()
    metrics["tar"] = tar_normed.mean()
    metrics["weight"] = weight.mean()
    metrics["slowval"] = slowval.mean()
    metrics["ret_min"] = ret_normed.min()
    metrics["ret_max"] = ret_normed.max()
    metrics["ret_rate"] = (ret_normed.abs() >= 1.0).float().mean()
    for k in act:
        metrics[f"ent/{k}"] = ents[k].mean()
        metrics[f"rand/{k}"] = ents[k].mean() / math.log(policy[k].classes)    # categorical: minent 0, maxent log K
    return losses, {"ret": ret, "weight": weight}, metrics


def repl_loss(last, term, rew, boot, value, slowvalue, valnorm, update=True, slowreg=1.0, slowtar=True, horizon=333,
              lam=0.95):
    """agent.py:449-479 (defaults as DV3's function; the configuration is REPL_LOSS_KW). last / term bool (B, K);
    rew, boot (B, K). Returns losses {repval} (B, K - 1), outs {ret (B, K - 1)}, metrics {}."""
    losses = {}
    voffset, vscale = valnorm.stats()
    val = value.pred() * vscale + voffset
    slowval = slowvalue.pred() * vscale + voffset
    tarval = slowval if slowtar else val
    disc = 1 - 1 / horizon
    weight = (~last.bool()).float()
    ret = lambda_return(last, term, rew, tarval, boot, disc, lam)

    voffset, vscale = valnorm(ret, update)
    ret_normed = (ret - voffset) / vscale
    ret_padded = torch.cat([ret_normed, 0 * ret_normed[:, -1:]], 1)
    losses["repval"] = weight[:, :-1] * (
        value.loss(ret_padded.detach()) + slowreg * value.loss(slowvalue.pred().detach()))[:, :-1]
    return losses, {"ret": ret}, {}


def ac_losses(wm: WorldModel, actor, critic, slow_critic, retnorm, valnorm, advnorm, feat, entries, reward, is_last,
              is_terminal, update: bool = True, horizon: int = None, generator=None, scales: Optional[Dict] = None,
              index=None, actions=None):
    """agent.py:188-235: imagination and replay parts of Agent.loss for one batch (B, T), after wm_loss.

    feat / entries: from wm_loss (outs['feat'], outs['entries']); reward (B, T) incoming; is_last / is_terminal (B, T).
    index / actions: optional teacher forcing of the imagined latents and actions (tests).
    The imagined joint action is {ego (actor sample), partner (partner-head sample)}; imag_loss receives the ego
    action only, since the policy is the actor alone (the partner sample has no log-probability or entropy term).
    Returns (total, losses {policy, value: (B, T); repval: (B, T - 1)}, outs)."""
    from .imagination import IMAG_HORIZON, imagine
    scales = dict(AC_LOSS_SCALES, **(scales or {}))
    img = imagine(wm.rssm, actor, wm.partner_head, wm.reward_head, entries, feat, horizon or IMAG_HORIZON, 0,
                  generator, actions, index)
    B, K = img["shape"]
    inp = img["tensor"]                                   # no gradient (ac_grads False)
    con = torch.full_like(img["reward"], 1 - 1 / HORIZON)  # no continue head
    los, iout, imets = imag_loss({k: img["action"][k] for k in ("ego",)}, img["reward"], con, actor(inp), critic(inp),
                                 slow_critic(inp), retnorm, valnorm, advnorm, update, **IMAG_LOSS_KW)
    losses = {k: v.mean(1).reshape(B, K) for k, v in los.items()}
    x = wm.rssm.feat2tensor(feat)                          # repval_grad True: no stop-gradient
    boot = iout["ret"][:, 0].reshape(B, K)
    fk = lambda v: v[:, -K:]
    rl, rout, _ = repl_loss(fk(is_last), fk(is_terminal), fk(reward), boot, critic(fk(x)), slow_critic(fk(x)), valnorm,
                            update, **REPL_LOSS_KW)
    losses.update(rl)
    total = sum(scales[k] * v.mean() for k, v in losses.items())
    outs = {"imagination": img, "imag_ret": iout["ret"], "weight": iout["weight"], "repl_ret": rout["ret"],
            "metrics": imets}
    return total, losses, outs
