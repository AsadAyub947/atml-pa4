"""Shared utilities for PA4: seeding, paths, environment records, timing, memory, bootstrap, result caching."""
from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

SEED = 6304

# ----------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PA4_DATA", REPO_ROOT / "atml-pa4-datasets"))
RESULTS_ROOT = Path(os.environ.get("PA4_RESULTS", REPO_ROOT / "results"))
CACHE_ROOT = Path(os.environ.get("PA4_CACHE", REPO_ROOT / "data_cache"))
for _p in (RESULTS_ROOT, CACHE_ROOT):
    _p.mkdir(parents=True, exist_ok=True)


def rdir(*parts) -> Path:
    p = RESULTS_ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- seeding
def set_seed(seed: int = SEED, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- json io
def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def save_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=_default) + "\n")


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


class ResultStore:
    """Tiny key->json cache so long notebooks can be resumed after a disconnect."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = load_json(self.path, {}) or {}

    def has(self, key):
        return key in self.data

    def get(self, key, default=None):
        return self.data.get(key, default)

    def put(self, key, value):
        self.data[key] = value
        save_json(self.data, self.path)

    def keys(self):
        return list(self.data.keys())


# ----------------------------------------------------------------------------- environment
def env_record(extra: dict | None = None) -> dict:
    import transformers

    rec = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
    }
    try:
        import huggingface_hub

        rec["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        rec["cuda_device"] = torch.cuda.get_device_name(0)
        rec["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        rec["cuda_version"] = torch.version.cuda
        rec["cudnn"] = torch.backends.cudnn.version()
        rec["gpu_total_mem_GB"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    if extra:
        rec.update(extra)
    return rec


def model_revision(model) -> str | None:
    return getattr(model.config, "_commit_hash", None)


# ----------------------------------------------------------------------------- timing
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_fn(fn, reps: int = 5, warmup: int = 2) -> dict:
    """Warm up, then time `fn` `reps` times with CUDA synchronisation. Returns ms statistics."""
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts = np.array(ts)
    return {"unit": "ms", "reps": reps, "warmup": warmup, "mean": float(ts.mean()), "std": float(ts.std(ddof=1) if reps > 1 else 0.0),
            "median": float(np.median(ts)), "min": float(ts.min()), "all": ts.tolist()}


class Timer:
    """Accumulating synchronized timer: with T('draft'): ..."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.tot = {}
        self.cnt = {}

    @contextlib.contextmanager
    def __call__(self, name):
        if not self.enabled:
            yield
            return
        sync()
        t0 = time.perf_counter()
        yield
        sync()
        dt = time.perf_counter() - t0
        self.tot[name] = self.tot.get(name, 0.0) + dt
        self.cnt[name] = self.cnt.get(name, 0) + 1

    def as_dict(self):
        return {k: {"sec": v, "count": self.cnt[k]} for k, v in self.tot.items()}


# ----------------------------------------------------------------------------- memory
def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mem() -> dict:
    if not torch.cuda.is_available():
        return {"peak_allocated_MB": None, "peak_reserved_MB": None}
    return {"peak_allocated_MB": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_MB": torch.cuda.max_memory_reserved() / 2**20}


def free_cuda():
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- bootstrap
def paired_bootstrap(a, b, n: int = 2000, seed: int = SEED, stat=np.mean) -> dict:
    """CI for stat(b) - stat(a) resampling paired examples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = np.array([stat(b[i]) - stat(a[i]) for i in idx])
    return {"diff": float(stat(b) - stat(a)), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "n": int(len(a)), "resamples": n}


def paired_bootstrap_ppl(nll_a, ntok_a, nll_b, ntok_b, n: int = 2000, seed: int = SEED) -> dict:
    """Window-level paired bootstrap of PPL(b) - PPL(a); nll_* are per-window summed NLL, ntok_* scored tokens."""
    nll_a, nll_b = np.asarray(nll_a, float), np.asarray(nll_b, float)
    ntok_a, ntok_b = np.asarray(ntok_a, float), np.asarray(ntok_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll_a), size=(n, len(nll_a)))
    pa = np.exp(nll_a[idx].sum(1) / ntok_a[idx].sum(1))
    pb = np.exp(nll_b[idx].sum(1) / ntok_b[idx].sum(1))
    d = pb - pa
    full = math.exp(nll_b.sum() / ntok_b.sum()) - math.exp(nll_a.sum() / ntok_a.sum())
    return {"diff": full, "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "n_windows": int(len(nll_a)), "resamples": n}


def bootstrap_mean_ci(x, n=2000, seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return {"mean": float(x.mean()), "ci_low": float(np.percentile(m, 2.5)), "ci_high": float(np.percentile(m, 97.5))}


# ----------------------------------------------------------------------------- misc
def human_bytes(n):
    for u in ["B", "KB", "MB", "GB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {u}"
        n /= 1024
    return f"{n:.2f} TB"


def banner(msg):
    print("=" * 80 + f"\n{msg}\n" + "=" * 80, flush=True)
