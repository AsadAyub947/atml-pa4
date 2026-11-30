"""Task 1: pruning (magnitude / Wanda / nonuniform / 2:4) and weight-only PTQ (RTN / AWQ-style / mixed precision)
for Qwen2.5 decoder blocks, plus storage accounting, evaluation and latency measurement."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import free_cuda, peak_mem, reset_peak, sync, time_fn

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GROUP = 128  # quantisation group size along input columns


# ============================================================================ enumeration / storage
def blocks(model):
    return model.model.layers


def get_proj(layer, name):
    return getattr(layer.self_attn if name in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, name)


def eligible(model):
    """[(layer_idx, proj_name, nn.Linear)] in a fixed order."""
    out = []
    for li, layer in enumerate(blocks(model)):
        for n in PROJ:
            out.append((li, n, get_proj(layer, n)))
    return out


def check_enumeration(model) -> dict:
    el = eligible(model)
    elig_ids = {id(m.weight) for _, _, m in el}
    assert len(elig_ids) == len(el) == 7 * len(blocks(model)), "eligible matrices not unique"
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    seen, n_other, n_elig, n_bias = set(), 0, 0, 0
    for name, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if id(p) in elig_ids:
            n_elig += p.numel()
        else:
            n_other += p.numel()
            n_bias += p.numel() if name.endswith(".bias") else 0
    return {"n_eligible_matrices": len(el), "eligible_params": n_elig, "other_params_counted_once": n_other,
            "bias_params": n_bias, "tied_embeddings": bool(tied), "total_params": n_elig + n_other}


def other_bytes_fp16(model) -> int:
    return 2 * check_enumeration(model)["other_params_counted_once"]


def sparse_bytes(W: torch.Tensor) -> int:
    """Specified unstructured 16-bit sparse format: 1 mask bit per weight (byte aligned) + 16 bits per nonzero."""
    return math.ceil(W.numel() / 8) + 2 * int((W != 0).sum())


def quant_matrix_bytes(d_out, d_in, bits, group=GROUP, scale_bytes=2, zero_bytes=1):
    """Packed row-major bitstream (each row byte aligned) + per-group FP16 scale + uint8 zero-point."""
    d_in_pad = math.ceil(d_in / group) * group
    payload = d_out * math.ceil(d_in_pad * bits / 8)
    n_groups = d_out * (d_in_pad // group)
    return payload + n_groups * (scale_bytes + zero_bytes)


# ============================================================================ calibration capture
class _Catch(Exception):
    pass


@torch.no_grad()
def capture_layer0_inputs(model, input_ids: torch.Tensor, chunk: int = 8):
    """Returns list of (hidden_states, kwargs) per chunk at the input of block 0."""
    dev = next(model.parameters()).device
    store = []
    layer0 = blocks(model)[0]

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", "full_attention")

        def forward(self, hs, *args, **kw):
            store.append((hs, {k: v for k, v in kw.items() if k not in ("past_key_value", "past_key_values")}))
            raise _Catch

    blocks(model)[0] = Catcher(layer0)
    try:
        for i in range(0, len(input_ids), chunk):
            try:
                model(input_ids[i:i + chunk].to(dev), use_cache=False)
            except _Catch:
                pass
    finally:
        blocks(model)[0] = layer0
    return store


def _layer_out(layer, hs, kw):
    o = layer(hs, **kw)
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def collect_block_inputs(layer, inps, kws):
    """Run one block on all chunks, capturing the inputs of q (=k,v), o, gate (=up) and down. Returns (X dict, outputs)."""
    caps = {"attn": [], "o": [], "mlp": [], "down": []}
    hooks = []
    for key, mod in (("attn", layer.self_attn.q_proj), ("o", layer.self_attn.o_proj), ("mlp", layer.mlp.gate_proj), ("down", layer.mlp.down_proj)):
        hooks.append(mod.register_forward_hook(lambda m, i, o, key=key: caps[key].append(i[0].reshape(-1, i[0].shape[-1]))))
    outs = []
    try:
        for hs, kw in zip(inps, kws):
            outs.append(_layer_out(layer, hs, kw))
    finally:
        for h in hooks:
            h.remove()
    return {k: torch.cat(v) for k, v in caps.items()}, outs


INPUT_KEY = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "down"}


# ============================================================================ pruning
def prune_mask_rows(score: torch.Tensor, n_zero: int) -> torch.Tensor:
    """Boolean keep-mask zeroing exactly n_zero entries, per output row: base k=n_zero//d_out (first n_zero%d_out rows get k+1)."""
    d_out, d_in = score.shape
    k, r = divmod(int(n_zero), d_out)
    order = torch.argsort(score, dim=1)  # ascending: smallest first
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(d_in, device=score.device).expand(d_out, d_in))
    kk = torch.full((d_out, 1), k, device=score.device)
    kk[:r] += 1
    return ranks >= kk


def mask_2of4(score: torch.Tensor) -> torch.Tensor:
    d_out, d_in = score.shape
    assert d_in % 4 == 0
    s = score.reshape(d_out, d_in // 4, 4)
    top = s.topk(2, dim=-1).indices
    m = torch.zeros_like(s, dtype=torch.bool)
    m.scatter_(-1, top, True)
    return m.reshape(d_out, d_in)


def wanda_score(W, xnorm):
    return W.float().abs() * xnorm.float()[None, :]


# ============================================================================ quantisation
def quantize_groupwise(W: torch.Tensor, bits: int, group: int = GROUP, return_int=False):
    """Asymmetric uniform group-wise RTN along input columns.
    s = (max-min)/(2^b-1) stored FP16 ; z = clamp(round(-min/s),0,2^b-1) stored uint8 ;
    q = clamp(round(w/s)+z, 0, 2^b-1) (round-half-to-even) ; w_hat = s*(q-z). Zero padding to a multiple of `group`."""
    d_out, d_in = W.shape
    pad = (-d_in) % group
    Wf = W.float()
    if pad:
        Wf = F.pad(Wf, (0, pad))
    g = Wf.reshape(d_out, -1, group)
    wmin = g.amin(-1, keepdim=True)
    wmax = g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin).clamp(min=1e-5) / qmax).half().float()
    z = torch.clamp(torch.round(-wmin / s), 0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    wq = ((q - z) * s).reshape(d_out, -1)[:, :d_in]
    if return_int:
        return wq.to(W.dtype), q.to(torch.uint8).reshape(d_out, -1), s.half().squeeze(-1), z.to(torch.uint8).squeeze(-1)
    return wq.to(W.dtype)


def pack_rows(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 codes [rows, cols] (< 2^bits) into a byte-aligned little-endian bitstream per row -> uint8 [rows, ceil(cols*bits/8)]."""
    rows, cols = q.shape
    shifts = torch.arange(bits, device=q.device, dtype=torch.uint8)
    b = ((q.unsqueeze(-1) >> shifts) & 1).reshape(rows, cols * bits)
    padb = (-b.shape[1]) % 8
    if padb:
        b = F.pad(b, (0, padb))
    b = b.reshape(rows, -1, 8).to(torch.int32)
    w = (1 << torch.arange(8, device=q.device, dtype=torch.int32))
    return (b * w).sum(-1).to(torch.uint8)


def unpack_rows(p: torch.Tensor, bits: int, cols: int) -> torch.Tensor:
    rows = p.shape[0]
    bitsarr = ((p.unsqueeze(-1).to(torch.int32) >> torch.arange(8, device=p.device)) & 1).reshape(rows, -1)[:, :cols * bits]
    bitsarr = bitsarr.reshape(rows, cols, bits)
    return (bitsarr * (1 << torch.arange(bits, device=p.device))).sum(-1).to(torch.uint8)


def packed_bytes_actual(W: torch.Tensor, bits: int, group: int = GROUP, chunk_rows: int = 1024) -> int:
    """Really quantise + pack a matrix and count bytes of payload + FP16 scales + uint8 zero-points."""
    tot = 0
    for i in range(0, W.shape[0], chunk_rows):
        _, q, s, z = quantize_groupwise(W[i:i + chunk_rows], bits, group, return_int=True)
        p = pack_rows(q, bits)
        tot += p.numel() * p.element_size() + s.numel() * 2 + z.numel() * 1
    return tot


# ---------------------------------------------------------------------------- AWQ-style scaling
AWQ_GROUPS = {  # name -> (linears scaled on input side, previous op that absorbs 1/s)
    "attn": (["q_proj", "k_proj", "v_proj"], "input_layernorm"),
    "o": (["o_proj"], "v_proj"),  # foldable only if v_proj.out == o_proj.in (not true with GQA) -> serialized FP16 scales
    "mlp": (["gate_proj", "up_proj"], "post_attention_layernorm"),
    "down": (["down_proj"], "up_proj"),
}


def awq_search(X: torch.Tensor, Ws: list[torch.Tensor], bits: int, n_grid: int = 20, max_tokens: int = 16384, seed: int = 6304):
    """AWQ scale search (Lin et al. 2024, Alg. 'auto_scale'): s = mean|x|^alpha normalised; alpha on a grid of n_grid points in [0,1);
    objective = sum over the group's linears of ||X W^T - (X/s) Q(W s)^T||^2 on calibration tokens.
    Simplification (documented): loss on the group's linear outputs, not on the full attention/MLP block output; no clipping search."""
    if X.shape[0] > max_tokens:
        g = torch.Generator(device="cpu").manual_seed(seed)
        X = X[torch.randperm(X.shape[0], generator=g)[:max_tokens].to(X.device)]
    x_mean = X.abs().float().mean(0)
    Y = [X @ W.T for W in Ws]
    best = (float("inf"), None, None)
    hist = []
    for gi in range(n_grid):
        a = gi / n_grid
        s = x_mean.pow(a).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        Xs = (X.float() / s).to(X.dtype)
        loss = 0.0
        for W, y in zip(Ws, Y):
            Wq = quantize_groupwise((W.float() * s).to(W.dtype), bits)
            loss += (y.float() - (Xs @ Wq.T).float()).pow(2).mean().item()
        hist.append((a, loss))
        if loss < best[0]:
            best = (loss, a, s.clone())
    return {"alpha": best[1], "scale": best[2].half().cpu(), "loss": best[0], "grid": hist}


@torch.no_grad()
def apply_awq_scales(layer, scales: dict):
    """scales: {'attn': s, 'o': s, 'mlp': s, 'down': s}. Folds 1/s into the preceding norm / linear when algebraically valid.
    For o_proj under GQA the compensating FP16 scales are kept in a pre-hook (serialised, counted in storage)."""
    dev = layer.self_attn.q_proj.weight.device
    for key, (lins, prev) in AWQ_GROUPS.items():
        if key not in scales or scales[key] is None:
            continue
        s = scales[key].to(dev).float()
        for n in lins:
            m = get_proj(layer, n)
            m.weight.data = (m.weight.data.float() * s[None, :]).to(m.weight.dtype)
        if key in ("attn", "mlp"):
            ln = getattr(layer, prev)
            ln.weight.data = (ln.weight.data.float() / s).to(ln.weight.dtype)
        elif key == "down":
            up = layer.mlp.up_proj
            up.weight.data = (up.weight.data.float() / s[:, None]).to(up.weight.dtype)
            if up.bias is not None:
                up.bias.data = (up.bias.data.float() / s).to(up.bias.dtype)
        elif key == "o":
            v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
            if v.weight.shape[0] == o.weight.shape[1]:
                v.weight.data = (v.weight.data.float() / s[:, None]).to(v.weight.dtype)
                if v.bias is not None:
                    v.bias.data = (v.bias.data.float() / s).to(v.bias.dtype)
            else:
                inv = (1.0 / s).to(o.weight.dtype)
                if hasattr(o, "_awq_hook"):
                    o._awq_hook.remove()
                o._awq_inv = inv
                o._awq_hook = o.register_forward_pre_hook(lambda m, args: (args[0] * m._awq_inv,))


def awq_serialized_scale_bytes(model) -> int:
    n = 0
    for layer in blocks(model):
        v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
        if v.weight.shape[0] != o.weight.shape[1]:
            n += o.weight.shape[1] * 2
    return n


def remove_awq_hooks(model):
    for layer in blocks(model):
        o = layer.self_attn.o_proj
        if hasattr(o, "_awq_hook"):
            o._awq_hook.remove()
            del o._awq_hook
            del o._awq_inv


# ============================================================================ calibration pass (one sweep, all statistics)
@dataclass
class CalibConfig:
    sparsities: tuple = (0.25, 0.5, 0.75)
    awq_bits: tuple = (8, 4, 3, 2)
    rtn_bits: tuple = (8, 4, 3, 2)
    awq_grid: int = 20
    search_tokens: int = 16384
    err_tokens: int = 16384
    owl_M: float = 5.0
    chunk: int = 8


def _rel_err(X, W, What):
    y = X @ W.T
    yh = X @ What.T
    return ((y.float() - yh.float()).pow(2).sum() / y.float().pow(2).sum().clamp(min=1e-12)).item()


@torch.no_grad()
def calibration_sweep(model, calib_ids: torch.Tensor, cfg: CalibConfig = CalibConfig(), log=print):
    """Layer-by-layer pass on FP16 activations. Returns per-projection Wanda input norms, |W| / Wanda score summaries,
    OWL outlier ratios, AWQ scales for each bit width, and local relative output errors of every uniform condition."""
    t0 = time.time()
    caps = capture_layer0_inputs(model, calib_ids, cfg.chunk)
    inps = [c[0] for c in caps]
    kws = [c[1] for c in caps]
    res = {"xnorm": {}, "awq": {b: {} for b in cfg.awq_bits}, "err": {}, "owl": {}, "score_summary": {}, "time_awq_sec": 0.0}
    g = torch.Generator(device="cpu").manual_seed(6304)
    for li, layer in enumerate(blocks(model)):
        X, outs = collect_block_inputs(layer, inps, kws)
        ntok = X["attn"].shape[0]
        sub = torch.randperm(ntok, generator=g)[:cfg.err_tokens].to(X["attn"].device)
        wanda_all = []
        for n in PROJ:
            m = get_proj(layer, n)
            Xi = X[INPUT_KEY[n]]
            xn = Xi.float().pow(2).sum(0).sqrt()
            res["xnorm"][f"{li}.{n}"] = xn.cpu()
            W = m.weight.data
            S = wanda_score(W, xn)
            wanda_all.append(S.flatten())
            Wabs = W.float().abs()
            # correlation between magnitude rank and Wanda rank (subsample) for RQ1
            idx = torch.randint(0, W.numel(), (200_000,), generator=g).to(W.device)
            a, b = Wabs.flatten()[idx], S.flatten()[idx]
            ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
            spearman = torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()
            res["score_summary"][f"{li}.{n}"] = {
                "wanda_q": torch.quantile(S.flatten()[idx], torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], device=W.device)).tolist(),
                "mag_q": torch.quantile(a, torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], device=W.device)).tolist(),
                "xnorm_q": torch.quantile(xn, torch.tensor([0.01, 0.5, 0.99, 1.0], device=W.device)).tolist(),
                "spearman_mag_vs_wanda": spearman}
            Xs = Xi[sub]
            e = {}
            for s in cfg.sparsities:
                nz = int(round(s * W.numel()))
                e[f"mag_{s}"] = _rel_err(Xs, W, W * prune_mask_rows(Wabs, nz))
                mw = prune_mask_rows(S, nz)
                e[f"wanda_{s}"] = _rel_err(Xs, W, W * mw)
                # overlap of the two masks at this sparsity (RQ1)
                mm = prune_mask_rows(Wabs, nz)
                e[f"mask_overlap_pruned_{s}"] = ((~mw) & (~mm)).sum().item() / max(1, nz)
            e["wanda24_0.5"] = _rel_err(Xs, W, W * mask_2of4(S))
            for bb in cfg.rtn_bits:
                e[f"rtn_{bb}"] = _rel_err(Xs, W, quantize_groupwise(W, bb))
            res["err"][f"{li}.{n}"] = e
        allS = torch.cat(wanda_all)
        res["owl"][li] = (allS > cfg.owl_M * allS.mean()).float().mean().item()
        # AWQ search for each bit width (on unscaled FP weights; scales applied later per condition)
        ta = time.time()
        for bb in cfg.awq_bits:
            for key, (lins, _) in AWQ_GROUPS.items():
                Ws = [get_proj(layer, n).weight.data for n in lins]
                r = awq_search(X[key], Ws, bb, cfg.awq_grid, cfg.search_tokens)
                res["awq"][bb][f"{li}.{key}"] = r
            # local error of AWQ-scaled quantisation per projection
            for key, (lins, _) in AWQ_GROUPS.items():
                s = res["awq"][bb][f"{li}.{key}"]["scale"].to(X[key].device).float()
                Xs = (X[key][sub].float() / s).to(X[key].dtype)
                for n in lins:
                    W = get_proj(layer, n).weight.data
                    Wq = quantize_groupwise((W.float() * s).to(W.dtype), bb)
                    y = X[key][sub] @ W.T
                    res["err"][f"{li}.{n}"][f"awq_{bb}"] = ((y.float() - (Xs @ Wq.T).float()).pow(2).sum() / y.float().pow(2).sum()).item()
        res["time_awq_sec"] += time.time() - ta
        inps = outs
        del X
        free_cuda()
        log(f"  calib layer {li:2d} done  OWL={res['owl'][li]:.4f}  awq alpha(b4)="
            f"{[round(res['awq'][4][f'{li}.{k}']['alpha'], 2) for k in AWQ_GROUPS] if 4 in res['awq'] else ''}  t={time.time() - t0:.0f}s")
    res["time_total_sec"] = time.time() - t0
    return res


# ============================================================================ applying conditions
class WeightBank:
    """CPU copy of the original FP16 eligible weights + norms; restores the unchanged checkpoint between conditions."""

    def __init__(self, model):
        self.w = {f"{li}.{n}": m.weight.data.detach().cpu().clone() for li, n, m in eligible(model)}
        self.b = {f"{li}.{n}": m.bias.data.detach().cpu().clone() for li, n, m in eligible(model) if m.bias is not None}
        self.ln = {}
        for li, layer in enumerate(blocks(model)):
            self.ln[f"{li}.in"] = layer.input_layernorm.weight.data.cpu().clone()
            self.ln[f"{li}.post"] = layer.post_attention_layernorm.weight.data.cpu().clone()

    @torch.no_grad()
    def restore_layer(self, model, li):
        layer = blocks(model)[li]
        o = layer.self_attn.o_proj
        if hasattr(o, "_awq_hook"):
            o._awq_hook.remove()
            del o._awq_hook
            del o._awq_inv
        for n in PROJ:
            m = get_proj(layer, n)
            m.weight.data.copy_(self.w[f"{li}.{n}"].to(m.weight.device))
        layer.input_layernorm.weight.data.copy_(self.ln[f"{li}.in"].to(layer.input_layernorm.weight.device))
        layer.post_attention_layernorm.weight.data.copy_(self.ln[f"{li}.post"].to(layer.input_layernorm.weight.device))

    @torch.no_grad()
    def restore(self, model):
        remove_awq_hooks(model)
        for li, n, m in eligible(model):
            m.weight.data.copy_(self.w[f"{li}.{n}"].to(m.weight.device))
            if m.bias is not None:
                m.bias.data.copy_(self.b[f"{li}.{n}"].to(m.bias.device))
        for li, layer in enumerate(blocks(model)):
            layer.input_layernorm.weight.data.copy_(self.ln[f"{li}.in"].to(layer.input_layernorm.weight.device))
            layer.post_attention_layernorm.weight.data.copy_(self.ln[f"{li}.post"].to(layer.input_layernorm.weight.device))


def per_matrix_zero_targets(model, block_sparsity: dict[int, float] | float) -> dict[str, int]:
    """Exact integer zero counts per matrix. Block totals use largest-remainder rounding so the global total equals
    round(sum_l s_l * N_l) exactly; within a block zeros are split proportional to matrix size (largest remainder)."""
    el = eligible(model)
    L = len(blocks(model))
    if not isinstance(block_sparsity, dict):
        block_sparsity = {l: float(block_sparsity) for l in range(L)}
    sizes = {f"{li}.{n}": m.weight.numel() for li, n, m in el}
    out = {}
    for l in range(L):
        keys = [f"{l}.{n}" for n in PROJ]
        Nl = sum(sizes[k] for k in keys)
        zl = int(round(block_sparsity[l] * Nl))
        raw = {k: zl * sizes[k] / Nl for k in keys}
        base = {k: int(math.floor(v)) for k, v in raw.items()}
        rem = zl - sum(base.values())
        for k in sorted(keys, key=lambda k: raw[k] - base[k], reverse=True)[:rem]:
            base[k] += 1
        out.update(base)
    return out


@torch.no_grad()
def apply_pruning(model, method: str, targets: dict[str, int] | None = None, xnorm=None, structured24=False):
    """method in {'magnitude','wanda'}; targets: per-matrix exact number of zeros. Returns stats."""
    t0 = time.time()
    nz_total, n_total = 0, 0
    for li, n, m in eligible(model):
        k = f"{li}.{n}"
        W = m.weight.data
        S = W.float().abs() if method == "magnitude" else wanda_score(W, xnorm[k].to(W.device))
        mask = mask_2of4(S) if structured24 else prune_mask_rows(S, targets[k])
        W.mul_(mask.to(W.dtype))
        nz_total += int((W != 0).sum())
        n_total += W.numel()
    sync()
    return {"nonzero_fraction": nz_total / n_total, "achieved_sparsity": 1 - nz_total / n_total, "zeros": n_total - nz_total,
            "eligible": n_total, "compress_sec": time.time() - t0}


@torch.no_grad()
def apply_quant(model, bits_map: dict[int, int] | int, awq=None):
    """bits_map: per-block bit width (or one int). awq: calibration_sweep()['awq'] or None (RTN, Q1)."""
    t0 = time.time()
    L = len(blocks(model))
    if not isinstance(bits_map, dict):
        bits_map = {l: int(bits_map) for l in range(L)}
    for li, layer in enumerate(blocks(model)):
        b = bits_map[li]
        if b >= 16:
            continue
        if awq is not None:
            apply_awq_scales(layer, {k: awq[b][f"{li}.{k}"]["scale"] for k in AWQ_GROUPS})
        for n in PROJ:
            m = get_proj(layer, n)
            m.weight.data = quantize_groupwise(m.weight.data, b)
    sync()
    return {"compress_sec": time.time() - t0}


def quant_model_bytes(model, bits_map, awq: bool, measure_actual=False) -> dict:
    L = len(blocks(model))
    if not isinstance(bits_map, dict):
        bits_map = {l: int(bits_map) for l in range(L)}
    tot_q, tot_actual, n_el = 0, 0, 0
    for li, n, m in eligible(model):
        d_out, d_in = m.weight.shape
        tot_q += quant_matrix_bytes(d_out, d_in, bits_map[li])
        n_el += m.weight.numel()
        if measure_actual:
            tot_actual += packed_bytes_actual(m.weight.data, bits_map[li])
    extra = awq_serialized_scale_bytes(model) if awq else 0
    other = other_bytes_fp16(model)
    out = {"eligible_packed_bytes": tot_q, "awq_serialized_scale_bytes": extra, "uncompressed_fp16_bytes": other,
           "total_bytes": tot_q + extra + other, "nominal_bits_per_eligible_weight": sum(
               bits_map[li] * m.weight.numel() for li, _, m in eligible(model)) / n_el,
           "effective_bits_per_eligible_weight_incl_meta": 8 * (tot_q + extra) / n_el}
    if measure_actual:
        out["eligible_packed_bytes_actual"] = tot_actual
    return out


def prune_model_bytes(model) -> dict:
    sp, dense, nnz, n = 0, 0, 0, 0
    for _, _, m in eligible(model):
        sp += sparse_bytes(m.weight.data)
        dense += 2 * m.weight.numel()
        nnz += int((m.weight.data != 0).sum())
        n += m.weight.numel()
    other = other_bytes_fp16(model)
    return {"eligible_dense_fp16_bytes": dense, "eligible_sparse16_bytes": sp, "uncompressed_fp16_bytes": other,
            "total_dense_fp16_bytes": dense + other, "total_sparse16_bytes": sp + other, "nonzeros": nnz, "eligible": n,
            "nominal_bits_per_eligible_weight_sparse16": 8 * sp / n}


# ============================================================================ evaluation
@torch.no_grad()
def eval_ppl(model, windows: list, bs: int = 8):
    """Each window is an independent sequence; the first token is context only. Returns per-window summed NLL and token counts."""
    dev = next(model.parameters()).device
    nll, ntok = np.zeros(len(windows)), np.zeros(len(windows), dtype=np.int64)
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["input_ids"]))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        seqs = [windows[i]["input_ids"] for i in idx]
        T = max(len(x) for x in seqs)
        ids = torch.zeros(len(seqs), T, dtype=torch.long)
        att = torch.zeros(len(seqs), T, dtype=torch.long)
        for j, x in enumerate(seqs):
            ids[j, :len(x)] = x
            att[j, :len(x)] = 1
        ids, att = ids.to(dev), att.to(dev)
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits  # model dtype; upcast one row at a time
        m = att[:, 1:].float()
        for j, i in enumerate(idx):
            lp = torch.log_softmax(logits[j, :-1].float(), -1).gather(-1, ids[j, 1:, None]).squeeze(-1)
            nll[i] = -(lp * m[j]).sum().item()
            ntok[i] = int(m[j].sum().item())
        del logits
    N = int(ntok.sum())
    mean = float(nll.sum() / N)
    return {"ppl": math.exp(mean), "mean_nll": mean, "N": N, "per_window_nll": nll.tolist(), "per_window_ntok": ntok.tolist()}


@torch.no_grad()
def eval_hellaswag(model, tok, items: list, bs: int = 16):
    """Zero-shot conditional log-likelihood of each ending; acc and acc_norm (divide by len(choice) in characters)."""
    dev = next(model.parameters()).device
    reqs = []
    for ei, it in enumerate(items):
        ctx_ids = tok(it["query"]).input_ids
        for ci, ch in enumerate(it["choices"]):
            whole = tok(it["query"] + " " + ch).input_ids
            reqs.append((ei, ci, whole, len(ctx_ids)))
    ll = np.zeros((len(items), 4))
    order = sorted(range(len(reqs)), key=lambda i: -len(reqs[i][2]))
    for s in range(0, len(order), bs):
        batch = [reqs[i] for i in order[s:s + bs]]
        T = max(len(r[2]) for r in batch)
        ids = torch.full((len(batch), T), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros(len(batch), T, dtype=torch.long)
        for j, r in enumerate(batch):
            ids[j, :len(r[2])] = torch.tensor(r[2])
            att[j, :len(r[2])] = 1
        ids, att = ids.to(dev), att.to(dev)
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        for j, r in enumerate(batch):
            ei, ci, whole, nctx = r
            tgt = torch.tensor(whole[nctx:], device=dev)
            lp = torch.log_softmax(logits[j, nctx - 1:len(whole) - 1].float(), -1)
            ll[ei, ci] = lp.gather(-1, tgt[:, None]).sum().item()
        del logits
    lens = np.array([[len(c) for c in it["choices"]] for it in items], float)
    labels = np.array([it["label"] for it in items])
    pred = ll.argmax(1)
    pred_n = (ll / lens).argmax(1)
    return {"acc": float((pred == labels).mean()), "acc_norm": float((pred_n == labels).mean()), "n": len(items),
            "correct": (pred == labels).astype(int).tolist(), "correct_norm": (pred_n == labels).astype(int).tolist(),
            "ll": ll.tolist(), "inds": [it["ind"] for it in items]}


@torch.no_grad()
def dev_nll(model, ids: torch.Tensor, bs: int = 8) -> float:
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    for i in range(0, len(ids), bs):
        x = ids[i:i + bs].to(dev)
        logits = model(x, use_cache=False).logits
        for j in range(len(x)):
            lp = torch.log_softmax(logits[j, :-1].float(), -1).gather(-1, x[j, 1:, None])
            tot += -lp.sum().item()
            n += lp.numel()
        del logits
    return tot / n


@torch.no_grad()
def measure_latency(model, reps: int = 5, prompt_lens=(512, 2048), decode_tokens: int = 64, vocab_hi: int = 1000):
    """Dense FP16 execution latency: prefill (B=1) at each prompt length and a 64-token greedy decode after a 512-token prompt."""
    dev = next(model.parameters()).device
    vocab_hi = min(vocab_hi, model.config.vocab_size)
    g = torch.Generator(device="cpu").manual_seed(6304)
    out = {}
    for L in prompt_lens:
        x = torch.randint(100, vocab_hi, (1, L), generator=g).to(dev)
        reset_peak()
        out[f"prefill_{L}"] = time_fn(lambda: model(x, use_cache=True, logits_to_keep=1), reps=reps, warmup=2)
        out[f"prefill_{L}"].update(peak_mem())
    x = torch.randint(100, vocab_hi, (1, 512), generator=g).to(dev)

    def dec():
        o = model(x, use_cache=True, logits_to_keep=1)
        pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        for _ in range(decode_tokens):
            o = model(nxt, past_key_values=pkv, use_cache=True)
            pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)

    def pre():
        model(x, use_cache=True, logits_to_keep=1)

    reset_peak()
    t_all = time_fn(dec, reps=reps, warmup=1)
    t_pre = time_fn(pre, reps=reps, warmup=1)
    out["decode_64_after_512"] = {"total_ms_mean": t_all["mean"], "prefill_ms_mean": t_pre["mean"],
                                   "decode_only_ms_mean": t_all["mean"] - t_pre["mean"],
                                   "ms_per_token": (t_all["mean"] - t_pre["mean"]) / decode_tokens, "reps": reps, **peak_mem()}
    return out


# ============================================================================ allocation rules
def owl_style_allocation(sens: np.ndarray, target: float, lam: float, lo=0.10, hi=0.85, sizes=None):
    """High sensitivity -> lower sparsity. v = minmax(sens); s_l = target + lam*(1-2v_l); clip to [lo,hi];
    then additive shift c (bisection) so that the size-weighted mean equals `target` with clipping enforced."""
    sens = np.asarray(sens, float)
    sizes = np.ones_like(sens) if sizes is None else np.asarray(sizes, float)
    v = (sens - sens.min()) / max(1e-12, sens.max() - sens.min())
    base = target + lam * (1 - 2 * v)

    def mean_at(c):
        return (np.clip(base + c, lo, hi) * sizes).sum() / sizes.sum()

    a, b = -1.0, 1.0
    for _ in range(200):
        c = (a + b) / 2
        if mean_at(c) < target:
            a = c
        else:
            b = c
    return np.clip(base + (a + b) / 2, lo, hi)


def exact_block_zero_counts(sl: np.ndarray, Nl: np.ndarray, total_zeros: int, lo=0.10, hi=0.85):
    """Integer zeros per block with sum == total_zeros (largest remainder), respecting lo/hi bounds."""
    raw = sl * Nl
    z = np.floor(raw).astype(np.int64)
    rem = total_zeros - z.sum()
    order = np.argsort(-(raw - z))
    i = 0
    while rem != 0:
        j = order[i % len(order)]
        step = 1 if rem > 0 else -1
        nz = z[j] + step
        if lo * Nl[j] - 1 <= nz <= hi * Nl[j] + 1:
            z[j] = nz
            rem -= step
        i += 1
    return z


def mckp_bits(sens: dict[int, dict[int, float]], budget_bits_sum: int, choices=(2, 3, 4, 8)):
    """Multiple-choice knapsack (exact DP). Every block has the same shape, so packed bytes are affine in its bit width:
    bytes_l(b) = b*N_l/8 + metadata(const). The byte budget is therefore sum_l b_l <= budget_bits_sum.
    Minimises sum_l sens[l][b_l] (isolated-probe additivity assumption)."""
    L = len(sens)
    INF = float("inf")
    dp = [dict() for _ in range(L + 1)]
    dp[0][0] = (0.0, [])
    for l in range(L):
        for used, (cost, path) in dp[l].items():
            for b in choices:
                u = used + b
                if u > budget_bits_sum:
                    continue
                c = cost + sens[l][b]
                if c < dp[l + 1].get(u, (INF, None))[0]:
                    dp[l + 1][u] = (c, path + [b])
    best = min(dp[L].values(), key=lambda x: x[0])
    return {l: b for l, b in enumerate(best[1])}, best[0]


# ============================================================================ projection-level mixed precision (Q3, refined unit)
GROUP_OF = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "down"}


@torch.no_grad()
def apply_quant_proj(model, bits: dict, awq):
    """bits: {(layer, proj): b} with b in {2,3,4,8,16}. AWQ scales are shared inside a scaling group (q/k/v share the folded
    RMSNorm scale, gate/up share one), so each group uses the scale searched for the LOWEST bit width among its quantised
    members; members kept at 16 bits are unaffected (the rescaling is function-preserving)."""
    t0 = time.time()
    for li, layer in enumerate(blocks(model)):
        sc = {}
        for key, (lins, _) in AWQ_GROUPS.items():
            bs = [bits.get((li, n), 16) for n in lins]
            q = [b for b in bs if b < 16]
            if q:
                sc[key] = awq[min(q)][f"{li}.{key}"]["scale"]
        if sc:
            apply_awq_scales(layer, sc)
        for n in PROJ:
            b = bits.get((li, n), 16)
            if b < 16:
                m = get_proj(layer, n)
                m.weight.data = quantize_groupwise(m.weight.data, b)
    sync()
    return {"compress_sec": time.time() - t0}


def quant_model_bytes_proj(model, bits: dict, measure_actual=False) -> dict:
    tot, act, n_el, nb = 0, 0, 0, 0
    for li, n, m in eligible(model):
        b = bits[(li, n)]
        d_out, d_in = m.weight.shape
        tot += quant_matrix_bytes(d_out, d_in, b)
        n_el += m.weight.numel()
        nb += b * m.weight.numel()
        if measure_actual:
            act += packed_bytes_actual(m.weight.data, b)
    extra, other = awq_serialized_scale_bytes(model), other_bytes_fp16(model)
    out = {"eligible_packed_bytes": tot, "awq_serialized_scale_bytes": extra, "uncompressed_fp16_bytes": other, "total_bytes": tot + extra + other,
           "nominal_bits_per_eligible_weight": nb / n_el, "effective_bits_per_eligible_weight_incl_meta": 8 * (tot + extra) / n_el}
    if measure_actual:
        out["eligible_packed_bytes_actual"] = act
    return out


def mckp_bytes(items: list, choices=(2, 3, 4, 8), ref_bits=4):
    """Exact multiple-choice knapsack over projections of different sizes. items: [(key, numel, {b: sensitivity})].
    Packed bytes = sum_i b_i * numel_i / 8 + metadata that does not depend on b, so the constraint is
    sum_i b_i * numel_i <= ref_bits * sum_i numel_i. Costs are expressed in units of gcd(numel_i) for an exact integer DP."""
    import math as _m
    from functools import reduce

    g = reduce(_m.gcd, [n for _, n, _ in items])
    units = [n // g for _, n, _ in items]
    budget = ref_bits * sum(units)
    INF = float("inf")
    dp = np.full(budget + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((len(items), budget + 1), dtype=np.int8)
    for i, ((key, n, sens), u) in enumerate(zip(items, units)):
        new = np.full(budget + 1, INF)
        for ci, b in enumerate(choices):
            c = b * u
            if c > budget:
                continue
            cand = np.full(budget + 1, INF)
            cand[c:] = dp[:budget + 1 - c] + sens[b]
            better = cand < new
            new[better] = cand[better]
            choice[i][better] = ci
        dp = new
    used = int(np.argmin(dp))
    obj = float(dp[used])
    out = {}
    for i in range(len(items) - 1, -1, -1):
        b = choices[choice[i][used]]
        out[items[i][0]] = b
        used -= b * units[i]
    assert used == 0
    return out, obj
