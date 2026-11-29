"""Task 2C: KV-cache compression for Qwen2.5-1.5B-Instruct: FP16 eviction (sink+recent, question-aware), INT4 quantisation
(token-wise K/V vs channel-wise-K/token-wise-V), hybrid FP16-selection + INT2, exact byte accounting, packing benchmarks."""
from __future__ import annotations

import copy
import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .common import peak_mem, reset_peak, sync, time_fn

G = 64          # quantisation group size (elements)
META = 4        # FP16 scale + FP16 offset per group
SINKS, RECENT = 8, 64
IDX_BYTES = 2   # int16 position index (L <= 32767)


# ============================================================================ cache helpers (transformers 4.57 DynamicCache)
def n_layers(cache):
    return len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)


def get_kv(cache, l):
    if hasattr(cache, "layers"):
        return cache.layers[l].keys, cache.layers[l].values
    return cache.key_cache[l], cache.value_cache[l]


def set_kv(cache, l, k, v):
    if hasattr(cache, "layers"):
        cache.layers[l].keys, cache.layers[l].values = k, v
    else:
        cache.key_cache[l], cache.value_cache[l] = k, v


def clone_cache(cache):
    new = DynamicCache()
    for l in range(n_layers(cache)):
        k, v = get_kv(cache, l)
        new.update(k.clone(), v.clone(), l)
    return new


def cache_from_kv(kvs):
    c = DynamicCache()
    for l, (k, v) in enumerate(kvs):
        c.update(k, v, l)
    return c


def phys_len(cache):
    return get_kv(cache, 0)[0].shape[-2]


# ============================================================================ prompt construction
def build_ids(tok, rec):
    """Return (ctx_ids, suffix_ids, evidence_token_positions). The context part ends just before the explicit question;
    the suffix = question + chat-template assistant header. Every method sees exactly these token IDs."""
    msgs = [{"role": "user", "content": "<<SPLIT>>"}]
    templ = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre, post = templ.split("<<SPLIT>>")
    if rec.get("exact_split"):   # staff user_text split right before QUESTION_BEGIN: the user message is reproduced exactly
        ctx_text = pre + rec["context"]
        suf_text = rec["question"] + post
    else:
        ctx_text = pre + rec["context"].rstrip() + "\n\n"
        suf_text = rec["question"].strip() + post
    enc = tok(ctx_text, add_special_tokens=False, return_offsets_mapping=True)
    ctx_ids = enc["input_ids"]
    suf_ids = tok(suf_text, add_special_tokens=False)["input_ids"]
    ev_pos = []
    if rec.get("evidence") is not None:
        s, e = rec["evidence"]
        s, e = s + len(pre), e + len(pre)
        ev_pos = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > s and a < e]
    return torch.tensor(ctx_ids), torch.tensor(suf_ids), ev_pos


def extract_code(text):
    m = re.search(r"(?<!\d)(\d{5})(?!\d)", text)
    return m.group(1) if m else None


# ============================================================================ byte accounting
def geometry(model):
    c = model.config
    return {"n_layers": c.num_hidden_layers, "Hkv": c.num_key_value_heads, "dh": c.hidden_size // c.num_attention_heads}


def bytes_fp16_tokens(n, g):
    return 4 * g["n_layers"] * g["Hkv"] * g["dh"] * n


def bytes_quant(L, bits, g):
    """Spec formula M_b(L): only complete 64-token groups compressed, trailing L mod 64 tokens FP16 for K and V."""
    ch = 2 * g["n_layers"] * g["Hkv"] * g["dh"]
    return ch * ((L // G) * (G * bits // 8 + META) + 2 * (L % G))


def bytes_eviction(n, g, indexed: bool):
    idx = (max(0, n - SINKS - RECENT) * IDX_BYTES * g["n_layers"] * g["Hkv"]) if indexed else 0
    return bytes_fp16_tokens(n, g) + idx


def n_evict_budget(L, budget, g, indexed):
    n = min(L, budget // bytes_fp16_tokens(1, g))
    while n > 0 and bytes_eviction(n, g, indexed) > budget:
        n -= 1
    return n


def bytes_hybrid(L, m_low, g, bits=2):
    """m_low low-bit positions (multiple of 64) in CW-K/TW-V groups + (L-m_low) FP16 positions + int16 indices of the
    question-selected FP16 positions per (layer, kv-head)."""
    ch = 2 * g["n_layers"] * g["Hkv"] * g["dh"]
    n16 = L - m_low
    low = ch * (m_low // G) * (G * bits // 8 + META)
    idx = max(0, n16 - SINKS - RECENT) * IDX_BYTES * g["n_layers"] * g["Hkv"]
    return low + bytes_fp16_tokens(n16, g) + idx


def hybrid_budget(L, budget, g, bits=2):
    """Smallest multiple-of-64 low-bit count (=> most FP16 positions) that fits the budget; >= 72 FP16 safeguards."""
    best = None
    for m in range(0, L - SINKS - RECENT + 1, G):
        if bytes_hybrid(L, m, g, bits) <= budget:
            best = m
            break
    return best


# ============================================================================ quantisers (fake-quant for model use)
def _q_lastdim(x, bits):
    """Asymmetric quantisation along the last dim (groups already laid out): scale/offset FP16."""
    qmax = 2 ** bits - 1
    xf = x.float()
    mn = xf.amin(-1, keepdim=True)
    mx = xf.amax(-1, keepdim=True)
    s = ((mx - mn).clamp(min=1e-6) / qmax).half().float()
    mn = mn.half().float()
    q = torch.clamp(torch.round((xf - mn) / s), 0, qmax)
    return (q * s + mn).to(x.dtype), q.to(torch.uint8), s.half(), mn.half()


def quant_tokenwise(x, bits):
    """x [B,H,T,d]: groups of 64 consecutive features for each token."""
    B, H, T, d = x.shape
    xr = x.reshape(B, H, T, d // G, G)
    xh = _q_lastdim(xr, bits)[0]
    return xh.reshape(B, H, T, d)


def quant_channelwise(x, bits):
    """x [B,H,T,d] with T % 64 == 0: groups of 64 consecutive tokens for each channel."""
    B, H, T, d = x.shape
    xr = x.reshape(B, H, T // G, G, d).transpose(-1, -2)  # [B,H,T/64,d,64]
    xh = _q_lastdim(xr, bits)[0]
    return xh.transpose(-1, -2).reshape(B, H, T, d)


def quantize_prefix(k, v, bits, layout, start=0):
    """Quantise complete 64-token groups in positions [start, floor(T/64)*64); trailing tokens stay FP16."""
    T = k.shape[-2]
    end = (T // G) * G
    if end <= start:
        return k, v
    ks, vs = k[..., start:end, :], v[..., start:end, :]
    kq = quant_channelwise(ks, bits) if layout == "cwk" else quant_tokenwise(ks, bits)
    vq = quant_tokenwise(vs, bits)
    k = torch.cat([k[..., :start, :], kq, k[..., end:, :]], dim=-2)
    v = torch.cat([v[..., :start, :], vq, v[..., end:, :]], dim=-2)
    return k, v


# ============================================================================ question-aware scoring
class QueryCapture:
    """Hooks q_proj of every layer to capture the (pre-RoPE) query projections of the question suffix."""

    def __init__(self, model):
        self.model, self.q, self.hooks = model, {}, []
        for l, layer in enumerate(model.model.layers):
            self.hooks.append(layer.self_attn.q_proj.register_forward_hook(lambda m, i, o, l=l: self.q.__setitem__(l, o.detach())))

    def remove(self):
        for h in self.hooks:
            h.remove()


@torch.no_grad()
def question_scores(model, qcap: dict, cache_full, Lctx, suffix_pos, pool=7):
    """For each layer and KV head: sum over question tokens and the query heads of its GQA group of the masked FP32 softmax
    attention to the existing rotary-positioned cached context keys (softmax over context + causal suffix keys).
    Returns [n_layers, Hkv, Lctx] scores, max-pooled with kernel `pool` (SnapKV-style smoothing)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    cfg = model.config
    H, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    dh = cfg.hidden_size // H
    grp = H // Hkv
    pos = suffix_pos[None].to(next(model.parameters()).device)
    cos, sin = model.model.rotary_emb(qcap[0].float(), pos)
    out = []
    for l in range(cfg.num_hidden_layers):
        q = qcap[l]
        Ls = q.shape[1]
        q = q.view(1, Ls, H, dh).transpose(1, 2).float()
        q, _ = apply_rotary_pos_emb(q, q, cos.float(), sin.float())
        k, _ = get_kv(cache_full, l)                       # [1,Hkv,Ltot,dh] post-RoPE
        k = k[:, :, :Lctx + Ls].float()
        k = k.repeat_interleave(grp, dim=1)                # [1,H,Ltot,dh]
        s = (q @ k.transpose(-1, -2)) / math.sqrt(dh)      # [1,H,Ls,Lctx+Ls]
        causal = torch.ones(Ls, Lctx + Ls, dtype=torch.bool, device=s.device)
        causal[:, Lctx:] = torch.tril(torch.ones(Ls, Ls, dtype=torch.bool, device=s.device))
        p = torch.softmax(s.masked_fill(~causal, float("-inf")), -1)[..., :Lctx]
        sc = p.sum(2).view(1, Hkv, grp, Lctx).sum(2)[0]    # [Hkv, Lctx]
        if pool and pool > 1:
            sc = F.max_pool1d(sc[None], pool, stride=1, padding=pool // 2)[0]
        out.append(sc)
    return torch.stack(out)


@torch.no_grad()
def validate_scoring(model, qcap: dict, ocap: dict, cache_full, Lctx, suffix_pos):
    """Recompute every layer's suffix attention output from the captured queries (+RoPE) and the cached keys/values, and
    compare with the actual SDPA attention output (o_proj input) of the working model. Returns max relative error."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    cfg = model.config
    H, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    dh = cfg.hidden_size // H
    cos, sin = model.model.rotary_emb(qcap[0].float(), suffix_pos[None].to(qcap[0].device))
    errs = []
    for l in range(cfg.num_hidden_layers):
        q = qcap[l]
        Ls = q.shape[1]
        q = q.view(1, Ls, H, dh).transpose(1, 2).float()
        q, _ = apply_rotary_pos_emb(q, q, cos.float(), sin.float())
        k, v = get_kv(cache_full, l)
        k = k[:, :, :Lctx + Ls].float().repeat_interleave(H // Hkv, 1)
        v = v[:, :, :Lctx + Ls].float().repeat_interleave(H // Hkv, 1)
        s = q @ k.transpose(-1, -2) / math.sqrt(dh)
        causal = torch.ones(Ls, Lctx + Ls, dtype=torch.bool, device=s.device)
        causal[:, Lctx:] = torch.tril(torch.ones(Ls, Ls, dtype=torch.bool, device=s.device))
        o = (torch.softmax(s.masked_fill(~causal, float("-inf")), -1) @ v).transpose(1, 2).reshape(1, Ls, H * dh)
        ref = ocap[l].float()
        errs.append(((o - ref).norm() / ref.norm()).item())
    return {"max_rel_err": max(errs), "mean_rel_err": float(np.mean(errs))}


class InputCapture:
    def __init__(self, model, attr="o_proj"):
        self.x, self.hooks = {}, []
        for l, layer in enumerate(model.model.layers):
            self.hooks.append(getattr(layer.self_attn, attr).register_forward_hook(lambda m, i, o, l=l: self.x.__setitem__(l, i[0].detach())))

    def remove(self):
        for h in self.hooks:
            h.remove()


# ============================================================================ policies -> compressed cache
def select_sink_recent(L, n):
    keep = torch.cat([torch.arange(0, SINKS), torch.arange(L - (n - SINKS), L)])
    return torch.unique(keep)


def select_question(scores_lh, L, n):
    """scores_lh [Lctx] for one (layer, head): sinks + 64 recent always; fill remaining with top scores."""
    must = torch.cat([torch.arange(0, SINKS), torch.arange(L - RECENT, L)]).to(scores_lh.device)
    s = scores_lh.clone()
    s[must] = float("inf")
    return torch.sort(torch.topk(s, n).indices).values


def apply_policy(cache_full, Lctx, method, budget, g, scores=None, n_override=None):
    """Build the compressed context cache. Returns (cache, info) where info holds realised bytes, selections, timing."""
    t0 = time.perf_counter()
    nl = n_layers(cache_full)
    info = {"method": method, "Lctx": Lctx, "budget_bytes": budget}
    kvs, sel = [], None
    if method == "fp16":
        kvs = [tuple(x[:, :, :Lctx].clone() for x in get_kv(cache_full, l)) for l in range(nl)]
        info["bytes"] = bytes_fp16_tokens(Lctx, g)
    elif method == "evict_sink_recent":
        n = n_override or n_evict_budget(Lctx, budget, g, indexed=False)
        keep = select_sink_recent(Lctx, n).to(get_kv(cache_full, 0)[0].device)
        kvs = [tuple(x[:, :, keep].clone() for x in get_kv(cache_full, l)) for l in range(nl)]
        sel = keep.cpu()[None, None].expand(nl, g["Hkv"], -1)
        info.update(n_kept=n, bytes=bytes_eviction(n, g, False))
    elif method == "evict_question":
        n = n_override or n_evict_budget(Lctx, budget, g, indexed=True)
        sel = torch.zeros(nl, g["Hkv"], n, dtype=torch.long)
        for l in range(nl):
            k, v = get_kv(cache_full, l)
            idx = torch.stack([select_question(scores[l, h], Lctx, n) for h in range(g["Hkv"])])  # [Hkv, n]
            sel[l] = idx.cpu()
            gi = idx[None, :, :, None].expand(1, -1, -1, k.shape[-1]).to(k.device)
            kvs.append((torch.gather(k[:, :, :Lctx], 2, gi), torch.gather(v[:, :, :Lctx], 2, gi)))
        info.update(n_kept=n, bytes=bytes_eviction(n, g, True))
    elif method in ("int4_tokenwise", "int4_cwk"):
        layout = "cwk" if method == "int4_cwk" else "tok"
        for l in range(nl):
            k, v = get_kv(cache_full, l)
            kvs.append(quantize_prefix(k[:, :, :Lctx].clone(), v[:, :, :Lctx].clone(), 4, layout))
        info.update(bytes=bytes_quant(Lctx, 4, g), quant_end=(Lctx // G) * G)
    elif method == "hybrid_q_int2":
        m = hybrid_budget(Lctx, budget, g, 2)
        if m is None:
            raise RuntimeError("hybrid does not fit the budget")
        n16 = Lctx - m
        sel = torch.zeros(nl, g["Hkv"], n16, dtype=torch.long)
        for l in range(nl):
            k, v = get_kv(cache_full, l)
            k, v = k[:, :, :Lctx].clone(), v[:, :, :Lctx].clone()
            for h in range(g["Hkv"]):
                keep = select_question(scores[l, h], Lctx, n16)
                sel[l, h] = keep.cpu()
                low = torch.ones(Lctx, dtype=torch.bool, device=k.device)
                low[keep.to(k.device)] = False
                li = torch.nonzero(low).squeeze(-1)                  # m positions, in order -> m/64 complete groups
                assert len(li) % G == 0
                kq = quant_channelwise(k[:, h:h + 1, li], 2)
                vq = quant_tokenwise(v[:, h:h + 1, li], 2)
                k[:, h:h + 1, li] = kq
                v[:, h:h + 1, li] = vq
            kvs.append((k, v))
        info.update(n_fp16=n16, n_low=m, bytes=bytes_hybrid(Lctx, m, g, 2))
    else:
        raise ValueError(method)
    sync()
    info["select_build_sec"] = time.perf_counter() - t0
    info["fraction_of_fp16_bytes"] = info["bytes"] / bytes_fp16_tokens(Lctx, g)
    info["within_budget"] = info["bytes"] <= budget if method != "fp16" else None
    return cache_from_kv(kvs), info, sel


# ============================================================================ running a compressed cache
@torch.no_grad()
def forward_with_cache(model, ids, cache, abs_start):
    """Append `ids` (1D) to `cache`: RoPE uses original absolute positions; mask/cache use physical positions."""
    dev = next(model.parameters()).device
    P = phys_len(cache)
    T = len(ids)
    out = model(input_ids=ids[None].to(dev), past_key_values=cache, use_cache=True,
                position_ids=torch.arange(abs_start, abs_start + T, device=dev)[None],
                cache_position=torch.arange(P, P + T, device=dev))
    return out.logits[0].float(), out.past_key_values


def requantize_tail(cache, method, qstate):
    """For INT4 layouts: quantise any newly completed 64-token group of appended tokens (consistent with the prompt rule)."""
    if method not in ("int4_tokenwise", "int4_cwk"):
        return
    P = phys_len(cache)
    done = qstate.get("quant_end", 0)
    if (P // G) * G > done:
        layout = "cwk" if method == "int4_cwk" else "tok"
        for l in range(n_layers(cache)):
            k, v = get_kv(cache, l)
            k, v = quantize_prefix(k, v, 4, layout, start=done)
            set_kv(cache, l, k, v)
        qstate["quant_end"] = (P // G) * G


@torch.no_grad()
def run_method(model, tok, cache, suffix_ids, Lctx, answer_ids, ref_suffix_logits, method, qstate, max_new=16, stop_ids=()):
    """Question suffix + greedy decode + teacher-forced reference-answer NLL + logit KL vs FP16 reference."""
    dev = next(model.parameters()).device
    reset_peak()
    t0 = time.perf_counter()
    logits_s, cache = forward_with_cache(model, suffix_ids, cache, Lctx)
    requantize_tail(cache, method, qstate)
    sync()
    t_suffix = time.perf_counter() - t0
    res = {"suffix_prefill_sec": t_suffix}
    if ref_suffix_logits is not None:
        lp_r = torch.log_softmax(ref_suffix_logits, -1)
        lp_c = torch.log_softmax(logits_s, -1)
        kl = (lp_r.exp() * (lp_r - lp_c)).sum(-1)
        res["kl_last"] = kl[-1].item()
        res["kl_mean_suffix"] = kl.mean().item()
        res["top1_agree_last"] = bool(lp_r[-1].argmax() == lp_c[-1].argmax())
    res["finite"] = bool(torch.isfinite(logits_s).all())
    # teacher-forced NLL of the reference answer (on a copy so greedy decoding starts from the same state)
    tf_cache = clone_cache(cache)
    abs_pos = Lctx + len(suffix_ids)
    nll = -torch.log_softmax(logits_s[-1], -1)[answer_ids[0]].item()
    if len(answer_ids) > 1:
        lg, tf_cache = forward_with_cache(model, answer_ids[:-1], tf_cache, abs_pos)
        nll += -torch.log_softmax(lg, -1).gather(-1, answer_ids[1:, None].to(lg.device)).sum().item()
    res["ref_answer_nll"] = nll
    res["ref_answer_ntok"] = len(answer_ids)
    del tf_cache
    # greedy decode
    gen = []
    nxt = int(logits_s[-1].argmax())
    sync()
    t1 = time.perf_counter()
    for i in range(max_new):
        gen.append(nxt)
        if nxt in stop_ids:
            break
        lg, cache = forward_with_cache(model, torch.tensor([nxt]), cache, abs_pos + i)
        requantize_tail(cache, method, qstate)
        nxt = int(lg[-1].argmax())
    sync()
    res["decode_sec"] = time.perf_counter() - t1
    res["decode_tokens"] = len(gen)
    res["gen_ids"] = gen
    res["gen_text"] = tok.decode(gen, skip_special_tokens=True)
    res.update(peak_mem())
    res["final_phys_len"] = phys_len(cache)
    res["decode_component_bytes_fp16"] = None
    return res


# ============================================================================ real packing (C5 systems benchmark)
def pack_codes(q, bits):
    """uint8 codes (< 2^bits) along the last dim -> packed uint8 (8/bits codes per byte)."""
    per = 8 // bits
    sh = q.shape
    q = q.reshape(*sh[:-1], sh[-1] // per, per).to(torch.int32)
    w = (1 << (bits * torch.arange(per, device=q.device, dtype=torch.int32)))
    return (q * w).sum(-1).to(torch.uint8)


def unpack_codes(p, bits):
    per = 8 // bits
    x = p.to(torch.int32).unsqueeze(-1) >> (bits * torch.arange(per, device=p.device, dtype=torch.int32))
    return (x & (2 ** bits - 1)).reshape(*p.shape[:-1], p.shape[-1] * per).to(torch.uint8)


def pack_layer(k, v, bits):
    """CW-K/TW-V packing of complete groups; trailing L mod 64 tokens kept FP16. Returns dict of tensors (serialised form)."""
    B, H, T, d = k.shape
    end = (T // G) * G
    kr = k[:, :, :end].reshape(B, H, end // G, G, d).transpose(-1, -2)    # [B,H,T/64,d,64]
    _, kq, ks, km = _q_lastdim(kr, bits)
    vr = v[:, :, :end].reshape(B, H, end, d // G, G)
    _, vq, vs, vm = _q_lastdim(vr, bits)
    return {"kp": pack_codes(kq, bits), "ks": ks, "km": km, "vp": pack_codes(vq, bits), "vs": vs, "vm": vm,
            "k_tail": k[:, :, end:].half().contiguous(), "v_tail": v[:, :, end:].half().contiguous(), "shape": (B, H, T, d)}


def unpack_layer(p, bits):
    B, H, T, d = p["shape"]
    end = (T // G) * G
    kq = unpack_codes(p["kp"], bits).float()
    k = (kq * p["ks"].float() + p["km"].float()).transpose(-1, -2).reshape(B, H, end, d)
    vq = unpack_codes(p["vp"], bits).float()
    v = (vq * p["vs"].float() + p["vm"].float()).reshape(B, H, end, d)
    k = torch.cat([k.half(), p["k_tail"].half()], 2)
    v = torch.cat([v.half(), p["v_tail"]], 2)
    return k, v


def packed_nbytes(p):
    return sum(t.numel() * t.element_size() for kk, t in p.items() if isinstance(t, torch.Tensor))


@torch.no_grad()
def pack_benchmark(model, B, L, bits=4, reps=10, seed=6304):
    dev = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randint(100, min(20000, model.config.vocab_size), (B, L), generator=g).to(dev)
    out = model(x, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    del out
    nl = n_layers(cache)
    kvs = [get_kv(cache, l) for l in range(nl)]
    res = {"B": B, "L": L, "bits": bits, "reps": reps}
    res["pack"] = time_fn(lambda: [pack_layer(k, v, bits) for k, v in kvs], reps=reps, warmup=2)
    packed = [pack_layer(k, v, bits) for k, v in kvs]
    res["unpack"] = time_fn(lambda: [unpack_layer(p, bits) for p in packed], reps=reps, warmup=2)
    res["serialized_bytes"] = sum(packed_nbytes(p) for p in packed)
    res["formula_bytes"] = B * bytes_quant(L, bits, geometry(model))
    res["fp16_bytes"] = sum(k.numel() * 2 + v.numel() * 2 for k, v in kvs)
    # roundtrip check
    k0, v0 = unpack_layer(packed[0], bits)
    res["roundtrip_ok_vs_fakequant"] = float((k0[:, :, :(L // G) * G].float() - quantize_prefix(kvs[0][0], kvs[0][1], bits, "cwk")[0][:, :, :(L // G) * G].float()).abs().max())
    nxt = torch.randint(100, min(1000, model.config.vocab_size), (B, 1), generator=g).to(dev)
    pos = torch.full((B, 1), L, device=dev)
    cp = torch.tensor([L], device=dev)

    c16 = cache_from_kv([(k.clone(), v.clone()) for k, v in kvs])
    cq = cache_from_kv([(k.clone(), v.clone()) for k, v in kvs])

    def step_fp16():
        model(nxt, past_key_values=c16, position_ids=pos, cache_position=cp, use_cache=True)
        c16.crop(L)

    def step_packed():
        for l, p in enumerate(packed):  # dequantise the whole cache into FP16, then the ordinary SDPA decode step
            set_kv(cq, l, *unpack_layer(p, bits))
        model(nxt, past_key_values=cq, position_ids=pos, cache_position=cp, use_cache=True)

    reset_peak()
    res["decode_step_fp16"] = time_fn(step_fp16, reps=reps, warmup=2)
    res["decode_step_fp16"].update(peak_mem())
    reset_peak()
    res["decode_step_unpack"] = time_fn(step_packed, reps=reps, warmup=2)
    res["decode_step_unpack"].update(peak_mem())
    del cache, kvs, packed, c16, cq
    return res
