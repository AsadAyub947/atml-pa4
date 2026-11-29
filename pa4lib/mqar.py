"""Task 2B: MQAR generator (with invariant checks), small decoder-only Transformers with swappable attention, training/eval."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_DEFAULT = 256
KEY_LO, KEY_HI = 64, 127
VAL_LO, VAL_HI = 128, 191
FIL_LO, FIL_HI = 2, 63
NEAR_MAX = 63          # source-query distance < 64
FAR_LO, FAR_HI = 128, 250


# ============================================================================ generator
def gen_example(rng: np.random.Generator, K: int, regime: str, T: int = T_DEFAULT, max_tries=100):
    """Pairs k1 v1 ... kK vK at positions 0..2K-1; K queries (key tokens) at disjoint later slots; label = paired value at
    the query position. Source position = key position of the queried pair; distance = query_pos - source_pos."""
    for _ in range(max_tries):
        keys = rng.choice(np.arange(KEY_LO, KEY_HI + 1), K, replace=False)
        vals = rng.choice(np.arange(VAL_LO, VAL_HI + 1), K, replace=False)
        seq = rng.integers(FIL_LO, FIL_HI + 1, size=T)
        seq[0:2 * K:2] = keys
        seq[1:2 * K:2] = vals
        kpos = np.arange(0, 2 * K, 2)
        first = 2 * K
        lo_hi = []
        for i in range(K):
            if regime == "near":
                lo, hi = max(first, kpos[i] + 1), min(T - 1, kpos[i] + NEAR_MAX)
            elif regime == "far":
                lo, hi = max(first, kpos[i] + FAR_LO), min(T - 1, kpos[i] + FAR_HI)
            elif regime == "mixed":
                lo, hi = first, T - 1
            else:
                raise ValueError(regime)
            lo_hi.append((lo, hi))
        used, qpos = set(), np.zeros(K, dtype=np.int64)
        ok = True
        for i in sorted(range(K), key=lambda i: (lo_hi[i][1] - lo_hi[i][0], rng.random())):  # tightest range first
            lo, hi = lo_hi[i]
            free = [p for p in range(lo, hi + 1) if p not in used]
            if not free:
                ok = False
                break
            p = int(rng.choice(free))
            used.add(p)
            qpos[i] = p
        if not ok:
            continue
        labels = np.full(T, -100, dtype=np.int64)
        seq[qpos] = keys
        labels[qpos] = vals
        return {"tokens": seq, "labels": labels, "qpos": qpos, "src": kpos, "vpos": kpos + 1, "answer": vals,
                "dist": qpos - kpos, "K": K, "regime": regime}
    raise RuntimeError("could not place queries")


def check_example(ex, T=T_DEFAULT):
    K, seq = ex["K"], ex["tokens"]
    keys, vals = seq[0:2 * K:2], seq[1:2 * K:2]
    assert len(set(keys)) == K and len(set(vals)) == K
    assert ((keys >= KEY_LO) & (keys <= KEY_HI)).all() and ((vals >= VAL_LO) & (vals <= VAL_HI)).all()
    q = ex["qpos"]
    assert len(set(q.tolist())) == K and (q >= 2 * K).all() and (q < T).all()
    others = np.setdiff1d(np.arange(2 * K, T), q)
    assert ((seq[others] >= FIL_LO) & (seq[others] <= FIL_HI)).all(), "filler outside 2-63"
    assert not np.isin(seq[others], vals).any(), "answer value in filler"
    src = np.asarray(ex["src"])
    assert (seq[q] == seq[src]).all() and (ex["labels"][q] == seq[src + 1]).all()   # query = key of its pair, label = paired value
    assert (ex["labels"] != -100).sum() == K
    d = ex["dist"]
    assert (d == q - ex["src"]).all() and (d > 0).all()
    if ex["regime"] == "near":
        assert (d <= NEAR_MAX).all()
    if ex["regime"] == "far":
        assert ((d >= FAR_LO) & (d <= FAR_HI)).all()
    return True


def gen_batch(rng, n, K, regime, T=T_DEFAULT, check=False):
    exs = [gen_example(rng, K, regime, T) for _ in range(n)]
    if check:
        for e in exs:
            check_example(e, T)
    return {"tokens": torch.tensor(np.stack([e["tokens"] for e in exs])), "labels": torch.tensor(np.stack([e["labels"] for e in exs])),
            "qpos": np.stack([e["qpos"] for e in exs]), "src": np.stack([e["src"] for e in exs]), "dist": np.stack([e["dist"] for e in exs]),
            "answer": np.stack([e["answer"] for e in exs]), "K": K, "regime": regime}


def records_to_batch(recs, T=T_DEFAULT):
    """Staff MQAR records (tokens, query_positions, answer_ids, source_positions, distances) -> batch dict."""
    K = recs[0]["K"]
    toks = torch.tensor([r["tokens"] for r in recs])
    labels = torch.full((len(recs), T), -100, dtype=torch.long)
    for i, r in enumerate(recs):
        labels[i, r["query_positions"]] = torch.tensor(r["answer_ids"])
    return {"tokens": toks, "labels": labels, "qpos": np.array([r["query_positions"] for r in recs]),
            "src": np.array([r["source_positions"] for r in recs]), "dist": np.array([r["distances"] for r in recs]),
            "answer": np.array([r["answer_ids"] for r in recs]), "K": K, "regime": recs[0]["regime"], "ids": [r.get("id") for r in recs]}


def staff_data_fn(make_example, K, batch=32):
    """Training stream from the course generator: example index = step * batch + b (same stream for every seed;
    seeds change initialisation only)."""
    def fn(step, n, regime):
        key = (K, regime, step, n)
        if key not in _STREAM_CACHE:   # the 3 seeds reuse the same stream: generate once, keep compactly in RAM
            recs = [make_example("train", K, regime, step * batch + b) for b in range(n)]
            bt = records_to_batch(recs)
            _STREAM_CACHE[key] = (bt["tokens"].to(torch.uint8), bt["labels"].to(torch.int16))
        t, l = _STREAM_CACHE[key]
        return t.long(), l.long()
    return fn


_STREAM_CACHE = {}


STREAM_SEEDS = {"train": 10_000, "dev": 20_000, "test": 30_000}


def stream_rng(stream, K, regime, run_seed=0):
    rid = {"near": 1, "far": 2, "mixed": 3}[regime]
    return np.random.default_rng([STREAM_SEEDS[stream], run_seed, K, rid])


# ============================================================================ model
def sinusoidal(T, d):
    pos = torch.arange(T).float()[:, None]
    i = torch.arange(0, d, 2).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


DILATED_OFFSETS = list(range(0, 256, 4))  # {0,4,...,252}: 64 positions


def head_mask(kind: str, T: int, device, W: int = 64, topk=None):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    causal = j <= i
    if kind == "dense":
        return causal
    if kind == "window":
        return causal & (j > i - W)
    if kind == "dilated":
        off = i - j
        return causal & (off % 4 == 0) & (off <= DILATED_OFFSETS[-1])
    raise ValueError(kind)


def elu1(x):
    return F.elu(x) + 1


class Attention(nn.Module):
    """Per-head attention types: 'dense' | 'window' | 'dilated' (softmax with boolean masks) | 'linear' (ELU+1) | 'hedgehog'
    (learned softmax feature map, same feature dim as ELU+1 -> identical recurrent state size)."""

    def __init__(self, d=128, H=4, head_types=("dense",) * 4, W=64, eps=1e-6):
        super().__init__()
        self.H, self.dh, self.W, self.eps = H, d // H, W, eps
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.head_types = list(head_types)
        self.test_override = None  # e.g. ('window', 64) or ('topk', 64) applied to softmax heads at eval only
        if "hedgehog" in self.head_types:
            n = sum(t == "hedgehog" for t in self.head_types)
            self.fmap = nn.Parameter(torch.eye(self.dh).repeat(n, 1, 1) + 0.01 * torch.randn(n, self.dh, self.dh))
            self.fmap_b = nn.Parameter(torch.zeros(n, self.dh))
        self.linear_impl = "cumsum"  # or 'chunked' (no prefix tensor)

    def _softmax_heads(self, q, k, v, kinds):
        T = q.shape[-2]
        if self.test_override is not None and self.test_override[0] == "topk":
            kk = self.test_override[1]
            s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
            s = s.masked_fill(~causal, float("-inf"))
            thr = s.topk(min(kk, T), dim=-1).values[..., -1:]
            s = s.masked_fill(s < thr, float("-inf"))
            return torch.softmax(s, -1) @ v
        masks = []
        for kind in kinds:
            if self.test_override is not None and self.test_override[0] == "window":
                kind = "window"
            masks.append(head_mask(kind, T, q.device, self.W if self.test_override is None else self.test_override[1]))
        m = torch.stack(masks)[None]  # [1, h, T, T] boolean, True = attend (explicit dense mask: correctness implementation)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    def _phi(self, x, kind, hh_index=None):
        if kind == "linear":
            return elu1(x)
        W = self.fmap[hh_index]
        b = self.fmap_b[hh_index]
        return torch.softmax(x @ W + b, dim=-1)

    def _linear(self, fq, fk, v):
        if self.linear_impl == "cumsum":
            S = torch.cumsum(fk.unsqueeze(-1) * v.unsqueeze(-2), dim=-3)  # [B,h,T,f,dv] prefix tensor (materialised)
            z = torch.cumsum(fk, dim=-2)
            num = (fq.unsqueeze(-2) @ S).squeeze(-2)
            den = (fq * z).sum(-1, keepdim=True) + self.eps
            return num / den
        # chunked recurrent form: state carried between chunks, quadratic only inside a chunk
        B, h, T, f = fq.shape
        C = 64
        S = torch.zeros(B, h, f, v.shape[-1], device=v.device, dtype=v.dtype)
        z = torch.zeros(B, h, f, device=v.device, dtype=v.dtype)
        outs = []
        tri = torch.tril(torch.ones(C, C, device=v.device, dtype=v.dtype))
        for s0 in range(0, T, C):
            q_, k_, v_ = fq[:, :, s0:s0 + C], fk[:, :, s0:s0 + C], v[:, :, s0:s0 + C]
            c = q_.shape[2]
            A = (q_ @ k_.transpose(-1, -2)) * tri[:c, :c]
            num = q_ @ S + A @ v_
            den = (q_ @ z.unsqueeze(-1)).squeeze(-1) + A.sum(-1) + self.eps
            outs.append(num / den.unsqueeze(-1))
            S = S + k_.transpose(-1, -2) @ v_
            z = z + k_.sum(2)
        return torch.cat(outs, 2)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        out = torch.empty_like(q)
        sm = [i for i, t in enumerate(self.head_types) if t in ("dense", "window", "dilated")]
        if sm:
            out[:, sm] = self._softmax_heads(q[:, sm], k[:, sm], v[:, sm], [self.head_types[i] for i in sm])
        hh = 0
        for i, t in enumerate(self.head_types):
            if t in ("linear", "hedgehog"):
                fq = self._phi(q[:, i:i + 1], t, hh)
                fk = self._phi(k[:, i:i + 1], t, hh)
                out[:, i:i + 1] = self._linear(fq.float(), fk.float(), v[:, i:i + 1].float()).to(q.dtype)
                hh += t == "hedgehog"
        return self.o(out.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, d, H, head_types, W):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, H, head_types, W)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


ARCH = {
    "dense": ("dense",) * 4,
    "window": ("window",) * 4,
    "linear": ("linear",) * 4,
    "local_dilated": ("window", "window", "dilated", "dilated"),
    "hedgehog": ("hedgehog",) * 4,
    "hybrid_window_linear": ("window", "window", "linear", "linear"),
}


class TinyLM(nn.Module):
    def __init__(self, arch="dense", vocab=256, d=128, H=4, layers=2, T=T_DEFAULT, W=64):
        super().__init__()
        self.arch = arch
        self.emb = nn.Embedding(vocab, d)
        self.register_buffer("pe", sinusoidal(8192, d), persistent=False)
        self.blocks = nn.ModuleList([Block(d, H, ARCH[arch], W) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def set_test_override(self, ov):
        for b in self.blocks:
            b.attn.test_override = ov

    def set_linear_impl(self, impl):
        for b in self.blocks:
            b.attn.linear_impl = impl

    def forward(self, tokens):
        T = tokens.shape[1]
        x = self.emb(tokens) + self.pe[:T]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ============================================================================ training / evaluation
TRAIN_CFG = dict(lr=8e-4, wd=0.01, batch=32, updates=4500, warmup=200, final_frac=0.15, clip=1.0,
                 checkpoints=(500, 1000, 1500, 2000, 3000, 4500))


def lr_at(step, cfg=TRAIN_CFG):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    frac = (step - cfg["warmup"]) / max(1, cfg["updates"] - cfg["warmup"])
    return cfg["lr"] * (1 - (1 - cfg["final_frac"]) * frac)


def loss_fn(logits, labels):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100)


@torch.no_grad()
def evaluate(model, batch, device, bs=256):
    model.eval()
    toks, labels = batch["tokens"], batch["labels"]
    preds, losses = [], []
    for i in range(0, len(toks), bs):
        lg = model(toks[i:i + bs].to(device))
        lab = labels[i:i + bs].to(device)
        losses.append(loss_fn(lg, lab).item() * (lab != -100).sum().item())
        q = torch.tensor(batch["qpos"][i:i + bs], device=device)
        p = lg.gather(1, q[:, :, None].expand(-1, -1, lg.shape[-1])).argmax(-1)
        preds.append(p.cpu())
    pred = torch.cat(preds).numpy()
    correct = (pred == batch["answer"])
    dist = batch["dist"]
    bins = {"[0,32)": (0, 32), "[32,64)": (32, 64), "[64,128)": (64, 128), "[128,256)": (128, 256)}
    by_bin = {b: (float(correct[(dist >= lo) & (dist < hi)].mean()) if ((dist >= lo) & (dist < hi)).any() else None, int(((dist >= lo) & (dist < hi)).sum()))
              for b, (lo, hi) in bins.items()}
    model.train()
    return {"acc": float(correct.mean()), "loss": float(np.sum(losses) / correct.size), "n_queries": int(correct.size),
            "by_bin": by_bin, "correct": correct.astype(np.int8)}


def train_run(arch, K, regime, seed, device, dev_sets, cfg=TRAIN_CFG, curriculum=None, log_every=100, log=print, updates=None, data_fn=None):
    """curriculum: None or dict(near_until=int, ramp_until=int) -> fraction of mixed batches ramps linearly from 0 to 1."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    rng = stream_rng("train", K, regime, seed)
    rng_near = stream_rng("train", K, "near", seed)
    U = updates or cfg["updates"]
    curve, evals = [], {}
    t0 = time.time()
    for step in range(U):
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(step, cfg)
        if curriculum is not None:
            a, b = curriculum["near_until"], curriculum["ramp_until"]
            p_mixed = 0.0 if step < a else min(1.0, (step - a) / max(1, b - a))
            nm = int(round(p_mixed * cfg["batch"]))
            parts = []
            if data_fn is not None:
                if nm:
                    parts.append(data_fn(step, nm, regime))
                if cfg["batch"] - nm:
                    parts.append(data_fn(step, cfg["batch"] - nm, "near"))
                toks = torch.cat([p[0] for p in parts])
                labels = torch.cat([p[1] for p in parts])
            else:
                if nm:
                    parts.append(gen_batch(rng, nm, K, regime))
                if cfg["batch"] - nm:
                    parts.append(gen_batch(rng_near, cfg["batch"] - nm, K, "near"))
                toks = torch.cat([p["tokens"] for p in parts])
                labels = torch.cat([p["labels"] for p in parts])
        elif data_fn is not None:
            toks, labels = data_fn(step, cfg["batch"], regime)
        else:
            bt = gen_batch(rng, cfg["batch"], K, regime)
            toks, labels = bt["tokens"], bt["labels"]
        logits = model(toks.to(device))
        loss = loss_fn(logits, labels.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
        if step % log_every == 0 or step == U - 1:
            curve.append({"step": step, "loss": loss.item(), "lr": lr_at(step, cfg), "grad_norm": float(gn)})
        if (step + 1) in cfg["checkpoints"] or step == U - 1:
            evals[step + 1] = {name: {k: v for k, v in evaluate(model, ds, device).items() if k != "correct"} for name, ds in dev_sets.items()}
            log(f"    [{arch} K={K} {regime} seed={seed}] step {step + 1}: loss {loss.item():.3f} " +
                " ".join(f"{n}={e['acc']:.3f}" for n, e in evals[step + 1].items()) + f"  ({time.time() - t0:.0f}s)")
    return model, {"curve": curve, "dev_evals": evals, "train_sec": time.time() - t0, "params": n_params(model)}


# ============================================================================ resources
def theoretical_costs(arch, T=256, W=64, d_head=32, H=4, layers=2, bytes_per=2):
    i = np.arange(T)
    pairs = {"dense": (i + 1).sum(), "window": np.minimum(i + 1, W).sum(),
             "dilated": sum(min(len(DILATED_OFFSETS), i_ // 4 + 1) for i_ in i)}
    per_head = []
    state = []
    for t in ARCH[arch]:
        if t in pairs:
            per_head.append(int(pairs[t]))
            kv = {"dense": T, "window": W, "dilated": len(DILATED_OFFSETS)}[t]
            state.append(2 * kv * d_head)  # K and V cached positions needed at decode
        else:
            per_head.append(0)
            state.append(d_head * d_head + d_head)  # S (f x dv) + z (f)
    return {"attended_pairs_per_layer": int(sum(per_head)), "attended_pairs_total": int(sum(per_head) * layers),
            "positions_accessible_per_query_final": [min(T, {"dense": T, "window": W, "dilated": 64}.get(t, T)) for t in ARCH[arch]],
            "decode_state_elems_per_layer": int(sum(state)), "decode_state_bytes_per_layer_fp16": int(sum(state) * bytes_per),
            "linear_heads_state_elems": int(sum(s for s, t in zip(state, ARCH[arch]) if t in ("linear", "hedgehog")))}
