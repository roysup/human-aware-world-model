"""ReplayV3: DreamerV3's replay semantics for per-environment streams.

Reference: embodied/core/replay.py and dreamerv3/agent.py:312-340 of DreamerV3 at e3f02248693a79dc8b0ebd62c93683888ddaccfe.

What is the same as DreamerV3
  * One stream per environment (DV3: per driver worker). Steps are appended in time order. Every start s whose window
    s .. s+L-1 is complete and still stored is an item. L = batch_length + replay_context (64 + 1 = 65). Windows may
    cross episode boundaries.
  * Uniform selection over all items of all streams (selectors.Uniform).
  * Online queue (replay.online = True): when step k of a stream is added and k % L == 0 (k counted from 0, k >= L - 1),
    the start s = k - L + 1 is queued, so the queued starts are s = 1, L + 1, 2L + 1, ... One queue entry per L steps
    per stream (replay.py:88-92: `self.lengths[worker] % self.length == 0`). Training batches take queued starts first,
    in queue order; a queued start whose data has been evicted is dropped (DV3: KeyError -> retry).
  * Batch annotation (_annotate_batch): is_first[:, 0] = True, and is_last |= next step's is_first (abandoned
    episodes), with the last position left unchanged.
  * Latent write-back (agent.py:144-150, replay.update): the entries of the T positions 1..T of a sampled window are
    overwritten with the training posterior; entries whose step has been evicted meanwhile are skipped.
  * len(replay) = number of items (DV3 starts training when len(replay) >= batch_size * batch_length).

Adaptations (deviations from DreamerV3's replay)
  * Capacity counts stored steps: each stream is a ring of capacity // num_envs steps. DV3 counts items (starts) and
    evicts globally in insertion order; with lock-step environments the retained data differ by at most L - 1 steps
    per stream. A window never spans overwritten data (a start is valid only while all L steps are stored).
  * Storage: observations uint8 (exact for the integer-valued encodings; checked on every add), the latent cache deter
    as float16 (DV3 caches bfloat16, rssm.py:91; float16 has a smaller error for |x| <= 1) and stoch as int8 class
    indices (exact for one-hot samples).
  * Save/load stream each array (np.lib.format, uncompressed zip) and load in place into the preallocated arrays, so
    host RAM does not double during resume (test T-RES-3). state_dict() returns references, not copies.

NumPy only: no torch, no JAX, no file access except save()/load() at the path the caller gives.
"""
from __future__ import annotations

import json
import os
import zipfile
from collections import deque
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

REPLAY_V3_VERSION = "2026-11-05.1"
LATENT_FIELDS = ("deter", "stoch")
_CHUNK = 16 << 20                       # bytes per read/write chunk in save()/load()


def default_fields(obs_shape: Sequence[int], deter: int, stoch: int) -> Dict[str, Tuple[Tuple[int, ...], str]]:
    """Per-step record of CollectorV3: name -> (shape, dtype).

    obs            ego-centric observation of the step (uint8)
    sparse/shaped  INCOMING reward of the step: the reward of the transition that led to obs (0 at is_first). The trainer
                   composes reward = sparse + coef * shaped (shaping schedule)
    is_first/is_last/is_terminal   DV3 flags (is_terminal is always False in Overcooked: episodes end by time limit)
    ego_action/partner_action      actions taken AFTER observing obs (DV3 convention); 0 when act_valid is False
    act_valid      False at is_last: the actions of the terminal step are not executed (DV3 driver masks them)
    ego_seat, ep_id, ep_step       bookkeeping
    deter, stoch   latent cache entry: posterior after observing obs (policy at collection, training write-back)
    """
    return {
        "obs": (tuple(int(x) for x in obs_shape), "uint8"),
        "sparse": ((), "float32"), "shaped": ((), "float32"),
        "is_first": ((), "bool"), "is_last": ((), "bool"), "is_terminal": ((), "bool"),
        "ego_action": ((), "int8"), "partner_action": ((), "int8"), "act_valid": ((), "bool"),
        "ego_seat": ((), "int8"), "ep_id": ((), "int32"), "ep_step": ((), "int16"),
        "deter": ((int(deter),), "float16"), "stoch": ((int(stoch),), "int8"),
    }


def bytes_per_step(fields: Dict[str, Tuple[Tuple[int, ...], str]]) -> int:
    return int(sum(int(np.prod(s, dtype=np.int64)) * np.dtype(d).itemsize for s, d in fields.values()))


def _to_storage(name: str, value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Convert to the storage dtype; refuse any conversion that would change a value beyond the documented ones."""
    v = np.asarray(value)
    if np.issubdtype(dtype, np.integer):
        if name == "stoch" and (v.dtype == np.bool_ or not np.issubdtype(v.dtype, np.integer)):
            raise TypeError("stoch must be given as integer class indices (update_entries also accepts one-hot)")
        if v.dtype == np.bool_:
            v = v.astype(np.int64)
        if np.issubdtype(v.dtype, np.floating) and v.size and not np.all(np.isfinite(v)):
            raise ValueError(f"{name}: non-finite values")
        info = np.iinfo(dtype)
        lo = 0 if name == "stoch" else info.min
        if v.size and (v.min() < lo or v.max() > info.max):
            raise ValueError(f"{name}: values outside [{lo}, {info.max}]")
        out = v.astype(dtype)
        if not np.array_equal(out, v):
            raise ValueError(f"{name}: values are not integers; {dtype} storage would change them")
        return out
    if dtype == np.float16:
        if v.size and not np.all(np.isfinite(v)):
            raise ValueError(f"{name}: non-finite values")
        if v.size and np.abs(v).max() > 65504.0:
            raise ValueError(f"{name}: values beyond the float16 range")
        return v.astype(np.float16)
    if dtype == np.bool_:
        if v.dtype != np.bool_ and v.size and not np.isin(v, (0, 1)).all():
            raise ValueError(f"{name}: flags must be 0/1")
        return v.astype(np.bool_)
    if np.issubdtype(dtype, np.floating):
        if v.size and not np.all(np.isfinite(v)):
            raise ValueError(f"{name}: non-finite values")
        return v.astype(dtype)
    return v.astype(dtype)


def annotate_batch(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """DV3 Replay._annotate_batch(data, is_online, is_first=True) for one consecutive chunk (consec_train = 1)."""
    data = dict(data)
    if "is_first" in data:
        data["is_first"] = data["is_first"].copy()
        data["is_first"][:, 0] = True
        if "is_last" in data:
            next_is_first = np.roll(data["is_first"], shift=-1, axis=1)
            next_is_first[:, -1] = False
            data["is_last"] = data["is_last"] | next_is_first
    return data


class ReplayV3:
    """Per-environment ring streams with DreamerV3's item, online-queue and write-back semantics (module docstring)."""

    def __init__(self, num_envs: int, capacity: int, length: int,
                 fields: Dict[str, Tuple[Tuple[int, ...], str]], *, online: bool = True, seed: int = 0):
        if num_envs < 1 or length < 1:
            raise ValueError("num_envs and length must be positive")
        cap = int(capacity) // int(num_envs)
        if cap < length:
            raise ValueError(f"capacity {capacity} gives {cap} steps per stream, fewer than one window of {length}")
        self.num_envs, self.cap, self.length = int(num_envs), cap, int(length)
        self.capacity = cap * self.num_envs
        self.online = bool(online)
        self.fields = {k: (tuple(s), str(np.dtype(d))) for k, (s, d) in fields.items()}
        # np.zeros: pages are committed when first written (host RAM grows with the fill, not at construction).
        self.data = {k: np.zeros((self.num_envs, cap) + s, dtype=np.dtype(d)) for k, (s, d) in self.fields.items()}
        self.added = np.zeros(self.num_envs, dtype=np.int64)        # steps ever added per stream
        self.queue: deque = deque()                                  # (env, start) of online windows
        self.rng = np.random.default_rng(seed)
        self.metrics = {"inserts": 0, "samples": 0, "online_samples": 0, "queue_dropped": 0, "updates": 0,
                        "update_skipped": 0}

    # ---- sizes ---------------------------------------------------------------------------------------------------
    def oldest(self) -> np.ndarray:
        """First retained step of every stream."""
        return np.maximum(0, self.added - self.cap)

    def num_starts(self) -> np.ndarray:
        """Items (valid window starts) per stream."""
        return np.maximum(0, self.added - self.oldest() - self.length + 1)

    def __len__(self) -> int:
        return int(self.num_starts().sum())

    @property
    def bytes_per_step(self) -> int:
        return bytes_per_step(self.fields)

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in self.data.values()))

    # ---- insertion -----------------------------------------------------------------------------------------------
    def add(self, step: Dict[str, np.ndarray], env_idx: Iterable[int]) -> None:
        """Append one step to each listed stream, in the listed order (the order defines the online-queue order).

        step: every field, with a leading dimension len(env_idx) (a value of the field's own shape is broadcast)."""
        env_idx = np.asarray(list(env_idx) if not isinstance(env_idx, np.ndarray) else env_idx, dtype=np.int64)
        n = len(env_idx)
        if set(step) != set(self.fields):
            raise KeyError(f"step fields {sorted(step)} != replay fields {sorted(self.fields)}")
        if n == 0:
            return
        if env_idx.min() < 0 or env_idx.max() >= self.num_envs or len(set(env_idx.tolist())) != n:
            raise ValueError("env_idx must list distinct streams")
        vals = {}
        for k, (shape, dt) in self.fields.items():
            v = np.asarray(step[k])
            if v.shape == shape:
                v = np.broadcast_to(v, (n,) + shape)
            if v.shape != (n,) + shape:
                raise ValueError(f"{k}: shape {v.shape}, expected {(n,) + shape}")
            vals[k] = _to_storage(k, v, np.dtype(dt))
        L = self.length
        for j, e in enumerate(env_idx.tolist()):
            k = int(self.added[e])
            slot = k % self.cap
            for name, arr in self.data.items():
                arr[e, slot] = vals[name][j]
            if k >= L - 1:
                self.metrics["inserts"] += 1
                if self.online and k % L == 0:
                    self.queue.append((e, k - L + 1))
            self.added[e] = k + 1

    # ---- sampling ------------------------------------------------------------------------------------------------
    def sample_starts_uniform(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """n starts drawn uniformly over all items of all streams: (env, start)."""
        counts = self.num_starts()
        total = int(counts.sum())
        if total == 0:
            raise RuntimeError("replay holds no complete window")
        u = self.rng.integers(0, total, size=int(n))
        cum = np.cumsum(counts)
        env = np.searchsorted(cum, u, side="right")
        before = cum[env] - counts[env]
        return env.astype(np.int64), (self.oldest()[env] + (u - before)).astype(np.int64)

    def _pop_online(self) -> Optional[Tuple[int, int]]:
        old = self.oldest()
        while self.queue:
            e, s = self.queue.popleft()
            if s >= old[e]:
                return e, s
            self.metrics["queue_dropped"] += 1
        return None

    def sample(self, batch: int, mode: str = "train") -> Dict[str, np.ndarray]:
        """DV3 Replay.sample: B windows of L steps, online-queue windows first (train mode only), then uniform.

        Returns every field as (B, L, ...) (annotated), plus env (B,), stepid (B, L) (absolute step index within the
        stream) and is_online (B,)."""
        if mode not in ("train", "report", "eval"):
            raise ValueError(mode)
        if len(self) == 0:
            raise RuntimeError("replay holds no complete window")
        envs, starts, online = [], [], []
        if self.online and mode == "train":
            while len(envs) < batch:
                item = self._pop_online()
                if item is None:
                    break
                envs.append(item[0]); starts.append(item[1]); online.append(True)
        m = batch - len(envs)
        if m:
            e_u, s_u = self.sample_starts_uniform(m)
            envs += e_u.tolist(); starts += s_u.tolist(); online += [False] * m
        if mode == "train":
            self.metrics["samples"] += batch
            self.metrics["online_samples"] += int(sum(online))
        env = np.asarray(envs, dtype=np.int64)
        stepid = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(self.length, dtype=np.int64)[None]
        out = self.gather(env, stepid)
        out = annotate_batch(out)
        out["env"] = env
        out["stepid"] = stepid
        out["is_online"] = np.asarray(online, dtype=bool)
        return out

    def gather(self, env: np.ndarray, stepid: np.ndarray) -> Dict[str, np.ndarray]:
        """Stored fields at (env[b], stepid[b, t]); every step must still be stored."""
        old, add = self.oldest()[env][:, None], self.added[env][:, None]
        if np.any(stepid < old) or np.any(stepid >= add):
            raise KeyError("requested steps are not stored (evicted or not yet added)")
        slots = stepid % self.cap
        return {k: a[env[:, None], slots] for k, a in self.data.items()}

    # ---- latent write-back -------------------------------------------------------------------------------------------
    def update_entries(self, env: np.ndarray, stepid: np.ndarray, deter: np.ndarray, stoch: np.ndarray) -> int:
        """Write the training posterior of positions 1..T of sampled windows (DV3 replay.update of outs['replay']).

        env (B,), stepid (B, T); deter (B, T, D) float; stoch (B, T, S) class indices or (B, T, S, K) one-hot.
        Entries whose step is no longer stored are skipped (DV3: KeyError -> pass). Returns the number written."""
        env = np.asarray(env, dtype=np.int64)
        stepid = np.asarray(stepid, dtype=np.int64)
        if stepid.ndim != 2 or env.shape != stepid.shape[:1]:
            raise ValueError("env must be (B,) and stepid (B, T)")
        st = np.asarray(stoch)
        if st.ndim == stepid.ndim + 2:                     # one-hot -> indices; must be exactly one-hot
            if not (np.isin(st, (0, 1)).all() and np.all(st.sum(-1) == 1)):
                raise ValueError("stoch: one-hot input is not exactly one-hot")
            st = st.argmax(-1)
        dshape, sshape = self.fields["deter"][0], self.fields["stoch"][0]
        if np.shape(deter) != stepid.shape + dshape or st.shape != stepid.shape + sshape:
            raise ValueError(f"deter {np.shape(deter)} / stoch {st.shape} do not match stepid {stepid.shape}")
        d16 = _to_storage("deter", deter, np.dtype("float16"))
        s8 = _to_storage("stoch", st, np.dtype("int8"))
        keep = (stepid >= self.oldest()[env][:, None]) & (stepid < self.added[env][:, None])
        # One sequence after the other, as DV3 (replay.update loops over the batch): where windows of one batch
        # overlap, the later sequence's entry is the one kept.
        for b in range(len(env)):
            kb = keep[b]
            slots = stepid[b, kb] % self.cap
            self.data["deter"][env[b], slots] = d16[b, kb]
            self.data["stoch"][env[b], slots] = s8[b, kb]
        n = int(keep.sum())
        self.metrics["updates"] += n
        self.metrics["update_skipped"] += int(keep.size - n)
        return n

    # ---- state ---------------------------------------------------------------------------------------------------------
    def _meta(self) -> Dict:
        return {"version": REPLAY_V3_VERSION, "num_envs": self.num_envs, "cap": self.cap, "length": self.length,
                "online": self.online, "fields": {k: [list(s), d] for k, (s, d) in self.fields.items()}}

    def state_dict(self) -> Dict:
        """References to the stored arrays (no copy) and the counters, queue and sampler state."""
        return {"meta": self._meta(), "added": self.added.copy(),
                "queue": np.asarray(list(self.queue), dtype=np.int64).reshape(-1, 2),
                "rng": self.rng.bit_generator.state, "metrics": dict(self.metrics), "data": self.data}

    def load_state_dict(self, d: Dict) -> None:
        """Copy into the preallocated arrays in place (the source may be a memory map)."""
        if d["meta"] != self._meta():
            raise ValueError(f"replay state does not match this replay: {d['meta']} != {self._meta()}")
        for k, a in self.data.items():
            np.copyto(a, d["data"][k], casting="no")
        self._load_counters(d)

    def _load_counters(self, d: Dict) -> None:
        added = np.asarray(d["added"], dtype=np.int64)
        if added.shape != (self.num_envs,) or added.min() < 0:
            raise ValueError("replay state: bad step counters")
        self.added = added.copy()
        self.queue = deque((int(e), int(s)) for e, s in np.asarray(d["queue"], dtype=np.int64).reshape(-1, 2))
        self.rng.bit_generator.state = d["rng"]
        self.metrics = dict(d["metrics"])

    def save(self, path: str) -> int:
        """Stream every array to an uncompressed .npz-style zip (.npy v1.0 entries written straight from the arrays'
        memory in 16 MiB slices; np.load can read the file). Atomic (temporary file, then rename). Returns the size."""
        tmp = path + ".tmp"
        st = self.state_dict()
        header = {"meta": st["meta"], "rng": st["rng"], "metrics": st["metrics"]}
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            zf.writestr("header.json", json.dumps(header))
            for name, arr in (("added", st["added"]), ("queue", st["queue"])) + tuple(
                    ("data." + k, a) for k, a in st["data"].items()):
                arr = np.ascontiguousarray(arr)
                with zf.open(name + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array_header_1_0(f, np.lib.format.header_data_from_array_1_0(arr))
                    buf = memoryview(arr.reshape(-1).view(np.uint8))       # the array's own memory: no copy
                    for i in range(0, buf.nbytes, _CHUNK):
                        f.write(buf[i:i + _CHUNK])
        os.replace(tmp, path)
        return os.path.getsize(path)

    def load(self, path: str) -> None:
        """Read a file written by save() INTO the existing arrays (no second copy of the replay in host RAM)."""
        with zipfile.ZipFile(path, "r") as zf:
            header = json.loads(zf.read("header.json"))
            if header["meta"] != self._meta():
                raise ValueError(f"replay file does not match this replay: {header['meta']} != {self._meta()}")
            small = {n: _read_small(zf, n + ".npy") for n in ("added", "queue")}
            for k, a in self.data.items():
                _read_into(zf, "data." + k + ".npy", a)
        self._load_counters({"added": small["added"], "queue": small["queue"], "rng": header["rng"],
                             "metrics": header["metrics"]})


def _read_header(f):
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(f)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(f)
    raise ValueError(f"unsupported .npy version {version}")


def _read_small(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    with zf.open(name) as f:
        shape, fortran, dtype = _read_header(f)
        if dtype.hasobject or fortran:
            raise ValueError(f"{name}: unexpected array layout")
        out = np.empty(shape, dtype)
        _fill(f, out, name)
        return out


def _read_into(zf: zipfile.ZipFile, name: str, target: np.ndarray) -> None:
    with zf.open(name) as f:
        shape, fortran, dtype = _read_header(f)
        if tuple(shape) != target.shape or dtype != target.dtype or fortran or dtype.hasobject:
            raise ValueError(f"{name}: stored {shape} {dtype}, replay {target.shape} {target.dtype}")
        _fill(f, target, name)


def _fill(f, target: np.ndarray, name: str) -> None:
    if not target.flags.c_contiguous:
        raise ValueError("target must be C-contiguous")
    buf = memoryview(target.reshape(-1).view(np.uint8))
    pos, total = 0, buf.nbytes
    while pos < total:
        got = f.readinto(buf[pos:min(total, pos + _CHUNK)])
        if not got:
            raise ValueError(f"{name}: file ends early")
        pos += got
    if f.read(1):                                    # reaching EOF also makes zipfile verify the CRC
        raise ValueError(f"{name}: file longer than the array")
