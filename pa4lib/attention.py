"""Task 2A: exact causal attention implementations (dense, tiled online-softmax, PyTorch SDPA) + benchmarking helpers."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import peak_mem, reset_peak, sync, time_fn


def dense_attention(q, k, v, causal=True, mask=None):
    """Explicit S = QK^T/sqrt(d) (materialises B x H x L x L), causal/boolean mask, max-subtracted softmax, P V.
    Rows with no admissible key return 0 (safe softmax)."""
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    L, S = q.shape[-2], k.shape[-2]
    allow = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        allow = torch.tril(allow, diagonal=S - L)
    if mask is not None:
        allow = allow & mask
    s = s.masked_fill(~allow, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = p / torch.where(den > 0, den, torch.ones_like(den))
    return p @ v


def tiled_attention(q, k, v, tile_q=128, tile_k=128, causal=True, mask=None):
    """Exact blockwise forward with online softmax (FlashAttention recurrence) in FP32 accumulators.
    Never materialises the L x L score matrix in the forward pass (only tile_q x tile_k per step).
    NOTE: the backward uses autograd through the Python loop and therefore stores every tile's intermediates
    (O(L^2) total) - this is a correctness reference, not an IO-aware fused kernel."""
    B, H, L, d = q.shape
    S = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    out = []
    offs = S - L
    for i0 in range(0, L, tile_q):
        i1 = min(L, i0 + tile_q)
        qi = q[:, :, i0:i1].float() * scale
        m = torch.full((B, H, i1 - i0, 1), float("-inf"), device=q.device)
        l = torch.zeros((B, H, i1 - i0, 1), device=q.device)
        o = torch.zeros((B, H, i1 - i0, v.shape[-1]), device=q.device)
        j_end = min(S, i1 + offs) if causal else S
        for j0 in range(0, j_end, tile_k):
            j1 = min(j_end, j0 + tile_k)
            s = qi @ k[:, :, j0:j1].float().transpose(-1, -2)
            allow = None
            if causal and j1 - 1 > i0 + offs:  # tile crosses the diagonal
                ii = torch.arange(i0, i1, device=q.device)[:, None] + offs
                jj = torch.arange(j0, j1, device=q.device)[None, :]
                allow = jj <= ii
            if mask is not None:
                mm = mask[i0:i1, j0:j1]
                allow = mm if allow is None else (allow & mm)
            if allow is not None:
                s = s.masked_fill(~allow, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(torch.where(torch.isfinite(m), m - m_safe, torch.full_like(m, float("-inf"))))
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, j0:j1].float()
            m = m_new
        out.append(o / torch.where(l > 0, l, torch.ones_like(l)))
    return torch.cat(out, dim=2).to(q.dtype)


SDPA_BACKENDS = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]


def sdpa(q, k, v, backend: str | None = None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([getattr(SDPBackend, backend)]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def detect_sdpa_backend(q, k, v) -> dict:
    """Profile the default SDPA call and report kernel names (the dispatched backend is read from the kernels run)."""
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    with profile(activities=acts) as prof:
        sdpa(q, k, v)
        sync()
    names = sorted({e.name for e in prof.events()})
    hit = [n for n in names if any(t in n.lower() for t in ("flash", "efficient", "fmha", "cudnn", "mem_eff", "_scaled_dot_product"))]
    if any("flash" in n.lower() for n in hit):
        b = "FLASH_ATTENTION"
    elif any(("efficient" in n.lower() or "mem_eff" in n.lower() or "fmha" in n.lower()) for n in hit):
        b = "EFFICIENT_ATTENTION"
    elif any("cudnn" in n.lower() for n in hit):
        b = "CUDNN_ATTENTION"
    else:
        b = "MATH"
    return {"dispatched": b, "kernel_names": hit[:20]}


def make_qkv(B, H, L, d, dtype, device, seed=6304, requires_grad=False, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    t = [(torch.randn(B, H, L, d, generator=g) * scale).to(device=device, dtype=dtype) for _ in range(3)]
    if requires_grad:
        for x in t:
            x.requires_grad_(True)
    return t


def run_impl(name, q, k, v, tile=128):
    if name == "dense":
        return dense_attention(q, k, v)
    if name == "tiled":
        return tiled_attention(q, k, v, tile, tile)
    if name == "sdpa":
        return sdpa(q, k, v)
    if name.startswith("sdpa_"):
        return sdpa(q, k, v, name[5:])
    raise ValueError(name)


def bench(name, B, H, L, d, dtype, device, reps=10, tile=128):
    """Forward-only and forward+backward latency, peak memory. Returns dict or {'error': ...}."""
    res = {"impl": name, "L": L, "dtype": str(dtype).replace("torch.", ""), "reps": reps}
    try:
        q, k, v = make_qkv(B, H, L, d, dtype, device, requires_grad=True)
        g = torch.randn(B, H, L, d, device=device, dtype=dtype)
        with torch.no_grad():
            reset_peak()
            res["fwd"] = time_fn(lambda: run_impl(name, q, k, v, tile), reps=reps, warmup=2)
            res["fwd_mem"] = peak_mem()

        def fb():
            for x in (q, k, v):
                x.grad = None
            run_impl(name, q, k, v, tile).backward(g)

        reset_peak()
        res["fwd_bwd"] = time_fn(fb, reps=reps, warmup=2)
        res["fwd_bwd_mem"] = peak_mem()
    except torch.cuda.OutOfMemoryError as e:
        res["error"] = "OOM"
    except RuntimeError as e:
        res["error"] = ("OOM" if "out of memory" in str(e).lower() else "unsupported: " + str(e)[:200])
    finally:
        q = k = v = g = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def accuracy(name, B, H, L, d, dtype, device, tile=128, ref_cache=None):
    """Output / gradient max-abs and relative errors vs the dense FP32 reference on identical tensors."""
    q, k, v = make_qkv(B, H, L, d, torch.float32, device, requires_grad=True)
    g = torch.randn(B, H, L, d, generator=torch.Generator(device="cpu").manual_seed(99)).to(device)
    if ref_cache is not None and L in ref_cache:
        o_ref, gq, gk, gv = ref_cache[L]
    else:
        o_ref = dense_attention(q, k, v)
        o_ref.backward(g)
        gq, gk, gv = q.grad.clone(), k.grad.clone(), v.grad.clone()
        o_ref = o_ref.detach()
        if ref_cache is not None:
            ref_cache[L] = (o_ref, gq, gk, gv)
    qq, kk, vv = [x.detach().to(dtype).requires_grad_(True) for x in (q, k, v)]
    try:
        o = run_impl(name, qq, kk, vv, tile)
        o.backward(g.to(dtype))
    except RuntimeError as e:
        return {"impl": name, "L": L, "dtype": str(dtype).replace("torch.", ""), "error": str(e)[:200]}

    def err(a, b):
        a, b = a.float(), b.float()
        return {"max_abs": (a - b).abs().max().item(), "rel_fro": ((a - b).norm() / b.norm()).item()}

    return {"impl": name, "L": L, "dtype": str(dtype).replace("torch.", ""), "out": err(o.detach(), o_ref),
            "dq": err(qq.grad, gq), "dk": err(kk.grad, gk), "dv": err(vv.grad, gv),
            "finite": bool(torch.isfinite(o).all().item())}


def causality_test(fn, B=1, H=2, L=256, d=64, device="cpu", dtype=torch.float32):
    q, k, v = make_qkv(B, H, L, d, dtype, device)
    o1 = fn(q, k, v)
    t = L // 2
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t + 1:] = torch.randn_like(k2[:, :, t + 1:]) * 10
    v2[:, :, t + 1:] = torch.randn_like(v2[:, :, t + 1:]) * 10
    o2 = fn(q, k2, v2)
    return {"max_change_at_or_before_t": (o1[:, :, :t + 1] - o2[:, :, :t + 1]).abs().max().item(),
            "max_change_after_t": (o1[:, :, t + 1:] - o2[:, :, t + 1:]).abs().max().item()}


def edge_cases(device="cpu"):
    """Extreme-score stability and an all-masked row, dense vs tiled vs naive softmax."""
    out = {}
    q, k, v = make_qkv(1, 2, 128, 64, torch.float32, device, scale=30.0)  # scores ~ O(1e2..1e3)
    naive = torch.softmax((q @ k.transpose(-1, -2) / 8.0).masked_fill(~torch.tril(torch.ones(128, 128, dtype=torch.bool, device=device)), -1e30), -1) @ v
    d_ = dense_attention(q, k, v)
    t_ = tiled_attention(q, k, v, 32, 32)
    out["extreme_scores"] = {"dense_finite": bool(torch.isfinite(d_).all()), "tiled_finite": bool(torch.isfinite(t_).all()),
                             "dense_vs_tiled_max_abs": (d_ - t_).abs().max().item(),
                             "naive_exp_overflow_fp32": bool(not torch.isfinite(torch.exp(q @ k.transpose(-1, -2) / 8.0)).all())}
    for dt in (torch.float16,):
        qh, kh, vh = q.to(dt), k.to(dt), v.to(dt)
        if device != "cpu":
            out["extreme_scores"][f"{dt}_dense_finite"] = bool(torch.isfinite(dense_attention(qh, kh, vh)).all())
    mask = torch.ones(128, 128, dtype=torch.bool, device=device)
    mask[5, :] = False  # row 5 has no admissible key
    q, k, v = make_qkv(1, 2, 128, 64, torch.float32, device)
    d_ = dense_attention(q, k, v, mask=mask)
    t_ = tiled_attention(q, k, v, 32, 32, mask=mask)
    out["all_masked_row"] = {"dense_row_norm": d_[:, :, 5].abs().max().item(), "tiled_row_norm": t_[:, :, 5].abs().max().item(),
                             "dense_vs_tiled_max_abs": (d_ - t_).abs().max().item(), "finite": bool(torch.isfinite(d_).all() and torch.isfinite(t_).all())}
    return out


def tiled_intermediate_elements(B, H, L, tile_q, tile_k):
    return {"dense_scores_elems": B * H * L * L, "tiled_live_scores_elems": B * H * tile_q * tile_k,
            "tiled_running_stats_elems": B * H * L * 2}
