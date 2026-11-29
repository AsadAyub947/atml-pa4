"""Task 3: exact speculative sampling (Leviathan et al. 2023) with cache rollback, toy Markov validation, HF adapters,
batched ancestral sampling, and distribution-alignment metrics."""
from __future__ import annotations

import itertools
import math
import re
import time

import numpy as np
import torch
from transformers import DynamicCache

from .common import Timer, sync


# ============================================================================ adapters
class MarkovAdapter:
    """Toy model: next-token distribution depends only on the last token. Same interface as HFAdapter."""

    def __init__(self, P: torch.Tensor):
        self.P = P.double()
        self.seq, self.len, self.calls = [], 0, 0

    def reset(self, prompt):
        self.seq = list(prompt)
        self.len = len(prompt) - 1  # cache covers prompt[:-1]

    def feed(self, toks):
        """Process `toks` (appended after the cached prefix); return [len(toks), V] next-token distributions."""
        self.calls += 1
        self.seq = self.seq[:self.len] + list(toks)
        self.len += len(toks)
        return torch.stack([self.P[t] for t in toks])

    def crop(self, n):
        self.len = n
        self.seq = self.seq[:n]


class HFAdapter:
    """Causal LM with a DynamicCache. Probabilities at temperature T (top-p = 1: full softmax)."""

    def __init__(self, model, temperature=1.0):
        self.model, self.T = model, temperature
        self.dev = next(model.parameters()).device
        self.cache, self.len, self.calls = None, 0, 0

    @torch.no_grad()
    def reset(self, prompt):
        self.cache = DynamicCache()
        self.len = 0
        self.calls = 0
        if len(prompt) > 1:
            self._forward(list(prompt[:-1]), keep=1)

    @torch.no_grad()
    def _forward(self, toks, keep=0):
        ids = torch.tensor([toks], device=self.dev)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True, logits_to_keep=keep,
                         cache_position=torch.arange(self.len, self.len + len(toks), device=self.dev))
        self.cache = out.past_key_values
        self.len += len(toks)
        self.calls += 1
        return out.logits[0]

    @torch.no_grad()
    def feed(self, toks):
        lg = self._forward(list(toks)).float()
        return torch.softmax(lg / self.T, -1)

    def crop(self, n):
        self.cache.crop(n)
        self.len = n


# ============================================================================ exact speculative sampling
def _sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen).item())


def speculative_generate(target, draft, prompt, gamma, max_new, gen, eos_ids=(), residual="correct", timer: Timer | None = None,
                         ignore_eos=False):
    """Exact speculative sampling with a single target verification per round, positive-residual resampling on rejection,
    a bonus target token on full acceptance, and cache rollback/advancement for both models.
    Invariant at the start of each round: both caches cover a prefix of seq[:-1] (target exactly seq[:-1]).
    residual='p' is the deliberately incorrect variant (negative control) that resamples from p instead of (p-q)+."""
    T = timer or Timer(enabled=False)
    seq = list(prompt)
    with T("prefill"):
        target.reset(seq)
        draft.reset(seq)
    n0 = len(seq)
    st = {"rounds": 0, "proposed": 0, "examined": 0, "accepted": 0, "bonus": 0, "draft_calls": 0, "target_calls": 0,
          "accept_lengths": [], "eos": False, "truncated": False}
    dc0, tc0 = draft.calls, target.calls
    while len(seq) - n0 < max_new:
        remaining = max_new - (len(seq) - n0)
        g = min(gamma, remaining - 1) if remaining > 1 else 0  # proposals beyond the cap would be discarded anyway
        drafts, qs = [], []
        with T("draft"):
            pending = seq[draft.len:]
            for i in range(g):
                q = draft.feed(pending if i == 0 else [drafts[-1]])[-1]
                x = _sample(q, gen)
                drafts.append(x)
                qs.append(q)
        with T("target"):
            ps = target.feed(seq[target.len:] + drafts)[-(g + 1):]  # p_1 .. p_{g+1}
        with T("accept"):
            emitted, n_acc, rejected = [], 0, False
            for i in range(g):
                x = drafts[i]
                px, qx = ps[i][x].item(), qs[i][x].item()
                st["examined"] += 1
                if torch.rand(1, generator=gen, device=gen.device).item() < min(1.0, px / qx):
                    emitted.append(x)
                    n_acc += 1
                    if (x in eos_ids) and not ignore_eos:
                        break
                else:
                    if residual == "correct":
                        r = torch.clamp(ps[i] - qs[i], min=0)
                        r = r / r.sum() if r.sum() > 0 else ps[i]
                    else:
                        r = ps[i]
                    emitted.append(_sample(r, gen))
                    rejected = True
                    break
            stopped_on_eos = bool(emitted) and emitted[-1] in eos_ids and not ignore_eos
            if not rejected and not stopped_on_eos:
                emitted.append(_sample(ps[g], gen))  # bonus token (also the g=0 target-only step)
                st["bonus"] += 1
        with T("rollback"):
            base = len(seq)
            seq.extend(emitted)
            # target cache now covers base + g positions; it must cover seq[:-1]
            target.crop(min(target.len, len(seq) - 1))
            draft.crop(min(draft.len, len(seq) - 1))
        st["rounds"] += 1
        st["proposed"] += g
        st["accepted"] += n_acc
        st["accept_lengths"].append(n_acc)
        if not ignore_eos and any(t in eos_ids for t in emitted):
            cut = next(i for i, t in enumerate(seq[base:]) if t in eos_ids)
            del seq[base + cut + 1:]
            st["eos"] = True
            break
    if len(seq) - n0 > max_new:
        del seq[n0 + max_new:]
    st["truncated"] = (not st["eos"]) and len(seq) - n0 >= max_new
    st["draft_calls"] = draft.calls - dc0
    st["target_calls"] = target.calls - tc0
    st["new_tokens"] = len(seq) - n0
    return seq[n0:], st


def target_only_generate(target, prompt, max_new, gen, eos_ids=(), timer: Timer | None = None, ignore_eos=False):
    T = timer or Timer(enabled=False)
    seq = list(prompt)
    with T("prefill"):
        target.reset(seq)
    n0 = len(seq)
    tc0 = target.calls
    eos = False
    while len(seq) - n0 < max_new:
        with T("target"):
            p = target.feed(seq[target.len:])[-1]
        with T("accept"):
            x = _sample(p, gen)
        seq.append(x)
        if x in eos_ids and not ignore_eos:
            eos = True
            break
    return seq[n0:], {"new_tokens": len(seq) - n0, "target_calls": target.calls - tc0, "eos": eos, "truncated": (not eos) and len(seq) - n0 >= max_new}


# ============================================================================ toy validation
def markov_joint(P_T, start, L=3):
    """Exact joint distribution over length-L continuations of a first-order Markov target."""
    V = P_T.shape[0]
    probs = {}
    for xs in itertools.product(range(V), repeat=L):
        p, prev = 1.0, start
        for x in xs:
            p *= float(P_T[prev, x])
            prev = x
        probs[xs] = p
    return probs


def chi2_markov_test(P_T, P_D, gamma, n=100_000, seed=6304, residual="correct", start=0, L=3):
    from scipy.stats import chisquare

    gen = torch.Generator().manual_seed(seed)
    tgt, drf = MarkovAdapter(P_T), MarkovAdapter(P_D)
    counts = {}
    stats = {"accepted": 0, "examined": 0, "rounds": 0, "bonus": 0}
    for _ in range(n):
        out, st = speculative_generate(tgt, drf, [start], gamma, L, gen, residual=residual)
        counts[tuple(out)] = counts.get(tuple(out), 0) + 1
        for k in stats:
            stats[k] += st[k]
    joint = markov_joint(P_T, start, L)
    keys = sorted(joint)
    obs = np.array([counts.get(k, 0) for k in keys], float)
    exp = np.array([joint[k] for k in keys]); exp = exp / exp.sum() * n
    chi = chisquare(obs, exp)
    return {"gamma": gamma, "residual": residual, "n": n, "chi2": float(chi.statistic), "p_value": float(chi.pvalue), "dof": len(keys) - 1,
            "min_expected": float(exp.min()), "reject_at_0.01": bool(chi.pvalue < 0.01),
            "table": [{"seq": "".join(map(str, k)), "target_prob": joint[k], "empirical": counts.get(k, 0) / n} for k in keys], **stats}


# ============================================================================ batched ancestral sampling (rollouts, banks)
@torch.no_grad()
def sample_batch(model, prompts: list[list[int]], max_new: int, gen, eos_ids=(), pad_id=0, temperature=1.0):
    """Plain temperature sampling (top-p=1, no top-k, no repetition penalty) with left padding and a KV cache."""
    dev = next(model.parameters()).device
    B = len(prompts)
    Lmax = max(len(p) for p in prompts)
    ids = torch.full((B, Lmax), pad_id, dtype=torch.long)
    att = torch.zeros(B, Lmax, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, Lmax - len(p):] = torch.tensor(p)
        att[i, Lmax - len(p):] = 1
    ids, att = ids.to(dev), att.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    logits = out.logits[:, -1].float()
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    res = [[] for _ in range(B)]
    stop = torch.tensor(sorted(eos_ids), device=dev) if eos_ids else None
    for t in range(max_new):
        p = torch.softmax(logits / temperature, -1)
        x = torch.multinomial(p, 1, generator=gen).squeeze(-1)
        for i in range(B):
            if not done[i]:
                res[i].append(int(x[i]))
        if stop is not None:
            done |= torch.isin(x, stop)
        if bool(done.all()) or t == max_new - 1:
            break
        att = torch.cat([att, torch.ones(B, 1, dtype=att.dtype, device=dev)], 1)
        pos = pos[:, -1:] + 1
        out = model(input_ids=x[:, None], attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1].float()
    return res


# ============================================================================ prompts / answers
# Same user-message format as the staff prefix-bank script (raw question / instruction, default chat template), so that
# training prompts, evaluation prompts and the frozen prefix banks share one prompt format.
MATH_SUFFIX = ""


def chat_ids(tok, prompt, domain):
    content = prompt + (MATH_SUFFIX if domain == "math" else "")
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)


def extract_math(text):
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    s = m[-1] if m else None
    if s is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        s = nums[-1] if nums else None
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return str(float(s)).rstrip("0").rstrip(".")
    except ValueError:
        return s


def norm_num(s):
    try:
        return str(float(str(s).replace(",", ""))).rstrip("0").rstrip(".")
    except ValueError:
        return str(s).strip()


def short_correct(text, answer):
    t = text.strip().strip(".").strip()
    return t == answer.strip() or t.lower() == answer.strip().lower() or (t.split() and t.split()[0].strip(".,") == answer.strip())


# ============================================================================ distribution metrics on fixed prefixes
@torch.no_grad()
def seq_dists(model, ids, positions, temperature=1.0):
    """Next-token distributions at the given absolute positions (predicting token at `pos` from ids[:pos])."""
    dev = next(model.parameters()).device
    lg = model(torch.tensor([ids], device=dev)).logits[0].float()
    idx = torch.tensor(positions, device=dev) - 1
    return torch.log_softmax(lg[idx] / temperature, -1)


def align_metrics(lp, lq):
    """lp, lq: log-probs [n, V] of target p and draft q. Per-position forward KL(p||q), reverse KL(q||p), TV, greedy agreement."""
    p, q = lp.exp(), lq.exp()
    fkl = (p * (lp - lq)).sum(-1)
    rkl = (q * (lq - lp)).sum(-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    agree = (lp.argmax(-1) == lq.argmax(-1)).float()
    return {"fkl": fkl.cpu().numpy(), "rkl": rkl.cpu().numpy(), "tv": tv.cpu().numpy(), "exp_accept": (1 - tv).cpu().numpy(), "greedy_agree": agree.cpu().numpy()}


def select_positions(resp_len, lo, hi, k, rng):
    avail = [t for t in range(lo, min(hi, resp_len) + 1)]
    if len(avail) <= k:
        return avail
    return sorted(rng.choice(avail, k, replace=False).tolist())


# ============================================================================ cost model
def speedup_model(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma, c, v, tol=1e-6):
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


@torch.no_grad()
def isolated_step_costs(model, prompt_lens=(128, 512, 1024), n_tokens=(1, 3, 5), reps=10, vocab_hi=20000):
    """Latency of one cached forward of n tokens after a prompt of length L (n=1: single decode step; n=g+1: verification)."""
    from .common import time_fn

    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(6304)
    out = {}
    for L in prompt_lens:
        x = torch.randint(100, min(vocab_hi, model.config.vocab_size), (1, L), generator=g).to(dev)
        cache = model(x, use_cache=True, logits_to_keep=1).past_key_values
        for n in n_tokens:
            y = torch.randint(100, min(vocab_hi, model.config.vocab_size), (1, n), generator=g).to(dev)

            def step():
                model(y, past_key_values=cache, use_cache=True, cache_position=torch.arange(L, L + n, device=dev))
                cache.crop(L)

            out[f"L{L}_n{n}"] = time_fn(step, reps=reps, warmup=3)["mean"]
    return out
