"""Train BC_train and H_proxy candidates with Carroll's RELEASED recipe.

    python -m human_proxy.train_bc_carroll --layout cramped_room            # all 10 candidates
    python -m human_proxy.train_bc_carroll --layout cramped_room --datasets bc_train --seeds 5415

Recipe "carroll_release_v1" (Carroll's code: experiments/bc_experiments.py:29-38, 95-99;
imitation/behavioural_cloning.py:47-74; stable-baselines gail/dataset/dataset.py:32-101 and
common/base_class.py:170-285):
  data       the frozen paper split (human_proxy/data, identical game membership to Carroll's
             clean_{train,test}_trials.pkl); both players of every game, every timestep, pooled
  features   the corrected 64-d featurization (Carroll's code emitted 62 dims because of defects
             D1-D3 in human_proxy.features; the paper describes 64)
  split      per seed, a random permutation over the pooled samples; the first int(0.85 n) train,
             the rest "validation" (timestep level, so it shares games with the training part). As in
             Carroll's code the validation part is only logged: it never selects an epoch or a model
  network    64 -> 64 -> 6, tanh, orthogonal init (sqrt 2 hidden, 0.01 logits), zero biases (human_proxy.bc)
  optimizer  Adam lr 1e-3, eps 1e-8, betas 0.9 / 0.999 with tf.train.AdamOptimizer semantics (eps added to
             the uncorrected sqrt(v), as in Carroll's TF code), batch 64 with the partial last minibatch,
             reshuffled every epoch, unweighted cross-entropy
  epochs     fixed per layout (carroll.layouts.BC_EPOCHS = Table 1: 100 / 120 / 120 / 90 / 110); the
             FINAL epoch is kept, as in Carroll's code
  seeds      5415, 2652, 6440, 1965, 6647 (Carroll's numbers). Random streams (--rng-scheme):
             "seed_group_v2" (this script's default): initialization, split and
               shuffling each from SeedSequence([seed, group, k]) with group 1 = BC_train, 2 = H_proxy and
               k = 1, 2, 3, so every model is reproducible on its own and BC_train / H_proxy of the same
               seed never share a stream;
             "seed_only_v1" (the scheme of the candidates shipped in bc_models/; kept to reproduce them):
               initialization default_rng(seed), split SeedSequence([seed, 85]), shuffling
               SeedSequence([seed, 64]) -- the same for both groups, so same-seed BC_train / H_proxy share
               their initial weights (a documented deviation from Carroll; all 25 pairs stay eligible).
             Carroll seeded one global stream per seed and trained H_proxy after BC_train from its
             continuation; that order dependence is deliberately not reproduced (docs/DETAILS.md)

Diagnostics recorded in each model's metadata and never used for any choice: per-epoch train loss and
(leaky) validation NLL / accuracy; final fit on the other group's games ("other_group_fit"), a
held-out-game measure.

Outputs (bc_models/carroll_recipe_<layout>/; a model file, once written, is never retrained):
  {bc_train,h_proxy}_seed{k}.npz   weights + metadata (everything needed to verify the recipe)
  models_manifest.json             sha256 and recipe summary of every model in the directory
This script never writes to bc_models/carroll_paper_split_<layout>/ (paths.model_dir).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

from . import paths
from .bc import MLP, HIDDEN, evaluate_split
from .features import CarrollFeaturizer, FEATURE_DIM, featurize_frozen, make_mdp
from .freeze_split import check_layout

# Carroll's five BC seeds (bc_experiments.py); also used by the review tools.
SEEDS = [5415, 2652, 6440, 1965, 6647]


def build_xy(df, feats, split):
    """Stack both players' (features, action) for the games of one split."""
    m = (df.split == split).values
    x = np.concatenate([feats[m, 0], feats[m, 1]])
    y = np.concatenate([df.a0.values[m], df.a1.values[m]]).astype(np.int64)
    g = np.concatenate([df.session.values[m], df.session.values[m]])
    return x, y, g


def _features(out_dir, mode, layout="cramped_room"):
    """Featurize the frozen data once and cache it (keyed by the frozen-data hash)."""
    df, man = check_layout(layout)
    cache = os.path.join(out_dir, f"features_{mode}.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        if str(c["sha"]) == man["frozen_data_sha256"]:
            return df, man, c["feats"]
    feat = CarrollFeaturizer(make_mdp(layout), mode)
    t0 = time.time()
    feats = featurize_frozen(df, feat)
    np.savez_compressed(cache, feats=feats, sha=man["frozen_data_sha256"])
    print(f"[train] featurized {len(df)} joint states ({feat.dim}-d, mode={mode}) in {time.time() - t0:.0f}s")
    return df, man, feats


RECIPE = "carroll_release_v1"
TRAIN_FRACTION = 0.85
BATCH = 64
LR = 1e-3
ADAM = {"eps": 1e-8, "beta1": 0.9, "beta2": 0.999, "semantics": "tf.train.AdamOptimizer"}
SPLIT_STREAM = 85              # seed_only_v1 stream tags
SHUFFLE_STREAM = 64
GROUP_ID = {"bc_train": 1, "h_proxy": 2}
RNG_SCHEME = "seed_group_v2"   # default scheme
LEGACY_RNG_SCHEME = "seed_only_v1"
RNG_SCHEMES = (RNG_SCHEME, LEGACY_RNG_SCHEME)
FEATURE_MODE = "corrected"
OTHER = {"bc_train": "h_proxy", "h_proxy": "bc_train"}


class TFAdamNP:
    """tf.train.AdamOptimizer update on numpy arrays:
    lr_t = lr * sqrt(1 - b2^t) / (1 - b1^t);  p -= lr_t * m / (sqrt(v) + eps)."""

    def __init__(self, params, lr=LR, eps=ADAM["eps"], beta1=ADAM["beta1"], beta2=ADAM["beta2"]):
        self.p, self.lr, self.eps, self.b1, self.b2 = params, lr, eps, beta1, beta2
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        lr_t = self.lr * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= lr_t * m / (np.sqrt(v) + self.eps)


def rng_streams(seed: int, dataset: str, scheme: str = RNG_SCHEME):
    """Seeds of the (initialization, split, shuffling) streams of one model, and their description."""
    if scheme == RNG_SCHEME:
        g = GROUP_ID[dataset]
        ss = tuple(np.random.SeedSequence([seed, g, k]) for k in (1, 2, 3))
        desc = {"scheme": scheme, "init": f"SeedSequence([{seed}, {g}, 1])", "split": f"SeedSequence([{seed}, {g}, 2])",
                "shuffle": f"SeedSequence([{seed}, {g}, 3])", "group_id": g}
    elif scheme == LEGACY_RNG_SCHEME:
        ss = (seed, np.random.SeedSequence([seed, SPLIT_STREAM]), np.random.SeedSequence([seed, SHUFFLE_STREAM]))
        desc = {"scheme": scheme, "init": f"default_rng({seed})", "split": f"SeedSequence([{seed}, {SPLIT_STREAM}])",
                "shuffle": f"SeedSequence([{seed}, {SHUFFLE_STREAM}])", "group_id": None}
    else:
        raise ValueError(f"rng scheme must be one of {RNG_SCHEMES}")
    return ss, desc


def rng_scheme_of(meta: dict) -> str:
    """The RNG scheme a saved model was trained with (models without the record use seed_only_v1)."""
    return (meta.get("rng") or {}).get("scheme", LEGACY_RNG_SCHEME)


def split_indices(n: int, split_seed):
    """Carroll's ExpertDataset split: a random permutation, first int(0.85 n) for training."""
    perm = np.random.default_rng(split_seed).permutation(n)
    k = int(TRAIN_FRACTION * n)
    return perm[:k], perm[k:]


def train_carroll(x: np.ndarray, y: np.ndarray, seed: int, epochs: int, log_every: int = 0,
                  dataset: str = "bc_train", scheme: str = RNG_SCHEME):
    """Train one candidate. Returns (model, info); info records what was actually done."""
    (init_ss, split_ss, shuffle_ss), rng_desc = rng_streams(seed, dataset, scheme)
    tr, va = split_indices(len(y), split_ss)
    model = MLP(x.shape[1], init_ss)
    opt = TFAdamNP(model.params())
    rng = np.random.default_rng(shuffle_ss)
    steps, batch_sizes, curve = 0, set(), []
    for ep in range(1, epochs + 1):
        order = tr[rng.permutation(len(tr))]
        losses = []
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            loss, gW, gb = model.loss_and_grads(x[idx], y[idx])
            opt.step(gW + gb)
            steps += 1
            batch_sizes.add(len(idx))
            losses.append(loss)
        v = evaluate_split(model, x[va], y[va])
        curve.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_nll": v["nll"], "val_acc": v["acc"]})
        if log_every and ep % log_every == 0:
            print(f"    epoch {ep}: train {curve[-1]['train_loss']:.4f}  val (leaky) {v['nll']:.4f}")
    expected = epochs * math.ceil(len(tr) / BATCH)
    if steps != expected or opt.t != steps:
        raise RuntimeError(f"gradient steps {steps} (optimiser {opt.t}) != epochs x ceil(n_train / batch) = {expected}")
    info = {"n_samples": int(len(y)), "n_train": int(len(tr)), "n_val": int(len(va)),
            "val_indices_sha256": hashlib.sha256(np.sort(va).astype(np.int64).tobytes()).hexdigest(),
            "epochs_run": epochs, "n_gradient_steps": steps, "minibatches_per_epoch": math.ceil(len(tr) / BATCH),
            "batch_sizes_seen": sorted(batch_sizes), "adam_steps": opt.t, "curve": curve,
            "final_train_fit": evaluate_split(model, x[tr], y[tr]),
            "final_val_fit_timestep_leaky": evaluate_split(model, x[va], y[va]), "rng": rng_desc}
    return model, info


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _features_reusing_cache(out_dir, layout):
    """Featurize the frozen data (cached in out_dir). An identical cache (same frozen-data hash) in the
    paths.model_dir() directory, if present, is copied, read-only, to save time."""
    mine = os.path.join(out_dir, f"features_{FEATURE_MODE}.npz")
    old = os.path.join(paths.model_dir(layout), f"features_{FEATURE_MODE}.npz")
    if not os.path.exists(mine) and os.path.exists(old):
        shutil.copyfile(old, mine)
    return _features(out_dir, FEATURE_MODE, layout)


def write_manifest(out_dir):
    models = []
    for name in sorted(os.listdir(out_dir)):
        if name.endswith(".npz") and "_seed" in name:
            _, meta = MLP.load(os.path.join(out_dir, name))
            models.append({"file": name, "sha256": _sha256(os.path.join(out_dir, name)),
                           **{k: meta.get(k) for k in ("recipe", "layout", "dataset", "seed", "epochs",
                                                         "feature_mode", "n_gradient_steps")},
                           "rng_scheme": rng_scheme_of(meta),
                           "split": meta.get("split")})
    with open(os.path.join(out_dir, "models_manifest.json"), "w") as f:
        json.dump({"recipe": RECIPE, "updated": datetime.datetime.now().isoformat(timespec="seconds"),
                   "models": models}, f, indent=1)
    return models


def main(argv=None):
    sys.path.insert(0, paths.REPO_ROOT)
    from carroll.layouts import BC_EPOCHS, get_layout
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="cramped_room", help="modern layout id (carroll.layouts)")
    p.add_argument("--out-dir", default=None, help="default: bc_models/carroll_recipe_<layout>/")
    p.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    p.add_argument("--datasets", nargs="*", default=["bc_train", "h_proxy"])
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--rng-scheme", choices=RNG_SCHEMES, default=RNG_SCHEME,
                   help=f"default {RNG_SCHEME}; {LEGACY_RNG_SCHEME} only to reproduce the candidates of 20 Oct 2026")
    args = p.parse_args(argv)
    layout = get_layout(args.layout).modern
    out_dir = os.path.abspath(args.out_dir or paths.carroll_recipe_dir(layout))
    if os.path.abspath(paths.model_dir(layout)) == out_dir or "carroll_paper_split" in os.path.basename(out_dir):
        raise SystemExit(f"{out_dir} holds the CV-recipe models; this recipe never writes there")
    os.makedirs(out_dir, exist_ok=True)
    epochs = BC_EPOCHS[layout]
    todo = [(ds, s) for ds in args.datasets for s in args.seeds
            if not os.path.exists(os.path.join(out_dir, f"{ds}_seed{s}.npz"))]
    existing = {rng_scheme_of(MLP.load(os.path.join(out_dir, n))[1]) for n in sorted(os.listdir(out_dir))
                if n.endswith(".npz") and "_seed" in n}
    if todo and existing and existing != {args.rng_scheme}:
        raise SystemExit(f"{out_dir} holds models trained with RNG scheme {sorted(existing)}; training new ones with "
                         f"{args.rng_scheme} would mix schemes in one candidate set. Use a new --out-dir.")
    df, man, feats = _features_reusing_cache(out_dir, layout)
    for ds in args.datasets:
        x, y, g = build_xy(df, feats, ds)
        xo, yo, go = build_xy(df, feats, OTHER[ds])
        for s in args.seeds:
            path = os.path.join(out_dir, f"{ds}_seed{s}.npz")
            if os.path.exists(path):
                print(f"[carroll-bc] {path} exists (frozen), not retrained")
                continue
            t0 = time.time()
            model, info = train_carroll(x, y, s, epochs, args.log_every, dataset=ds, scheme=args.rng_scheme)
            meta = {"recipe": RECIPE, "dataset": ds, "seed": s, "layout": layout,
                    "epochs": epochs, "final_epoch_kept": True,
                    "feature_mode": FEATURE_MODE, "feature_dim": FEATURE_DIM[FEATURE_MODE],
                    "hidden": list(HIDDEN), "activation": "tanh",
                    "init": f"orthogonal: gain sqrt(2) hidden, 0.01 logits; zero biases; {info['rng']['init']}",
                    "rng": info["rng"],
                    "lr": LR, "batch": BATCH, "partial_last_minibatch": True, "adam": ADAM,
                    "loss": "softmax cross-entropy, unweighted",
                    "split": {"method": "random permutation over the pooled samples of both players "
                                        "(timestep level), redrawn per seed; validation part logged only",
                              "train_fraction": TRAIN_FRACTION, "n_train": info["n_train"], "n_val": info["n_val"],
                              "stream": info["rng"]["split"],
                              "val_indices_sha256": info["val_indices_sha256"]},
                    "shuffle": f"every epoch, {info['rng']['shuffle']}",
                    "n_samples": info["n_samples"], "n_gradient_steps": info["n_gradient_steps"],
                    "minibatches_per_epoch": info["minibatches_per_epoch"],
                    "games": sorted(int(v) for v in set(g)),
                    "dataset_content_sha256": man["content_sha256"], "frozen_data_sha256": man["frozen_data_sha256"],
                    "curve": info["curve"], "final_train_fit": info["final_train_fit"],
                    "final_val_fit_timestep_leaky": info["final_val_fit_timestep_leaky"],
                    "other_group_fit": {"dataset": OTHER[ds], "games": sorted(int(v) for v in set(go)),
                                        "note": "held-out games; diagnostic only, never used for a choice",
                                        **evaluate_split(model, xo, yo)},
                    "source": "Carroll 2019 released code: bc_experiments.py:29-38, 95-99; "
                              "behavioural_cloning.py:47-74; stable-baselines ExpertDataset / pretrain",
                    "created": datetime.datetime.now().isoformat(timespec="seconds")}
            tmp = os.path.join(out_dir, f"_tmp_{ds}_{s}.npz")       # atomic: an interrupted run leaves no model file
            model.save(tmp, meta)
            os.replace(tmp, path)
            print(f"[carroll-bc] {layout} {ds} seed {s}: {epochs} epochs, {info['n_gradient_steps']} steps, "
                  f"n_train {info['n_train']} / n_val {info['n_val']}; train NLL {info['final_train_fit']['nll']:.4f}, "
                  f"val (leaky) {info['final_val_fit_timestep_leaky']['nll']:.4f}, other group "
                  f"{meta['other_group_fit']['nll']:.4f}  [{time.time() - t0:.0f}s]")
    write_manifest(out_dir)


if __name__ == "__main__":
    main()
