# %% [markdown]
# # PA4 – Task 2 Part C: KV-cache compression of Qwen2.5-1.5B-Instruct at a matched INT4 byte budget
# **Runtime:** T4 ≈ 35–50 min (180 prompts × 6 cache configurations + validation + packing benchmark) · L4 ≈ 25 min · A100 ≈ 15 min.
# `SMOKE=True` ≈ 5 min (6 prompts).
#
# Flow per prompt: FP16 prefill of the pre-question context (shared) → FP16 reference: question suffix + greedy answer →
# question-aware scores from the captured question queries (q_proj outputs + RoPE) against the **cached rotary-positioned keys**,
# masked FP32 softmax, summed over question tokens and the query heads of each KV group, max-pooled (kernel 7) →
# five compressed context caches at the case-specific budget = serialized bytes of the uniform INT4 CW-K/TW-V cache →
# identical question suffix (original absolute RoPE positions, physical cache positions for the mask) → greedy decode.
#
# Retention is selected **independently per layer and per KV head** for the question-aware rule and the hybrid (int16 indices counted);
# sink+recent keeps the same positions everywhere (no indices). Quantised values are dequantised to FP16 before ordinary SDPA, so
# packed storage ≠ allocated GPU memory; the packed encode/decode benchmark (C5) measures the real cost of the packed format.
# The question-aware rule is a simplified SnapKV-inspired fixed policy, not the published head-specific algorithm.

# %%
#INCLUDE _setup.py

# %%
import json, time, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, data as D, kvcache as KV
from pa4lib.models import load_model, load_tokenizer
C.set_seed(C.SEED)
OUT = C.rdir("t2c"); FIG = C.rdir("t2c", "figs")
store = C.ResultStore(OUT / "store.json")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
tok = load_tokenizer(MODEL_ID)
model = load_model(MODEL_ID, torch.float16)
g = KV.geometry(model)
STOP = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")} - {None}
env = C.env_record({"model": MODEL_ID, "revision": C.model_revision(model), "attn_implementation": model.config._attn_implementation, **g})
C.save_json(env, OUT / "env.json"); print(env)
prompts = D.t2_retrieval_prompts(out_dir=OUT)
if SMOKE:
    prompts = [p for i, p in enumerate(prompts) if i % 30 == 0][:6]
print(len(prompts), "prompts; example keys:", list(prompts[0].keys()))
METHODS = ["evict_sink_recent", "evict_question", "int4_tokenwise", "int4_cwk", "hybrid_q_int2"]
dev = next(model.parameters()).device

# %%
# ---------------- C1: validate the full-precision cache reference on a few prompts
if not store.has("C1_validation"):
    val = []
    for rec in prompts[:3]:
        ctx, suf, ev = KV.build_ids(tok, rec); Lc = len(ctx)
        with torch.no_grad():
            full = model(torch.cat([ctx, suf])[None].to(dev), logits_to_keep=len(suf)).logits[0].float()
            cache = model(ctx[None].to(dev), use_cache=True, logits_to_keep=1).past_key_values
            qc, oc = KV.QueryCapture(model), KV.InputCapture(model)
            ref_cache = KV.clone_cache(cache)
            lg, ref_cache = KV.forward_with_cache(model, suf, ref_cache, Lc)
            qc.remove(); oc.remove()
            sv = KV.validate_scoring(model, qc.q, oc.x, ref_cache, Lc, torch.arange(Lc, Lc + len(suf)))
            # ordinary HF generation (no cache editing) vs our split path at 100% retention through the gather code
            gen_hf = model.generate(torch.cat([ctx, suf])[None].to(dev), max_new_tokens=16, do_sample=False)[0, Lc + len(suf):].tolist()
            c100, _, _ = KV.apply_policy(cache, Lc, "evict_question", 10**12, g, torch.zeros(g["n_layers"], g["Hkv"], Lc, device=dev), n_override=Lc)
            r100 = KV.run_method(model, tok, c100, suf, Lc, torch.tensor(tok(rec["answer"], add_special_tokens=False).input_ids), lg, "fp16", {}, stop_ids=STOP)
        gen_hf = gen_hf[:len(r100["gen_ids"])]
        val.append({"id": rec["id"], "Lctx": Lc, "split_vs_full_max_abs_logit": (lg - full).abs().max().item(),
                    "all_finite": bool(torch.isfinite(full).all() and torch.isfinite(lg).all()),
                    "retain100_kl_last": r100["kl_last"], "retain100_same_generation_as_hf_generate": gen_hf == r100["gen_ids"],
                    "scoring_path_vs_sdpa_output": sv})
        print(val[-1])
        del cache, ref_cache, c100; C.free_cuda()
    store.put("C1_validation", val)
display(pd.json_normalize(store.get("C1_validation")))

# %%
# ---------------- main loop: 180 prompts x (FP16 reference + 5 compressed caches)
def run_prompt(rec):
    ctx, suf, ev = KV.build_ids(tok, rec); Lc = len(ctx)
    ans = torch.tensor(tok(str(rec["answer"]), add_special_tokens=False).input_ids)
    out = {"id": rec["id"], "Lctx": Lc, "Lsuffix": len(suf), "length": rec.get("length"), "position": rec.get("position"),
           "distractors": rec.get("distractors"), "answer": str(rec["answer"]), "n_evidence_tokens": len(ev)}
    C.reset_peak(); C.sync(); t0 = time.perf_counter()
    with torch.no_grad():
        cache = model(ctx[None].to(dev), use_cache=True, logits_to_keep=1).past_key_values
    C.sync(); out["context_prefill_sec"] = time.perf_counter() - t0; out["context_prefill_peak"] = C.peak_mem()
    budget = KV.bytes_quant(Lc, 4, g)
    out["budget_bytes"] = budget; out["fp16_context_bytes"] = KV.bytes_fp16_tokens(Lc, g)
    # FP16 reference (+ capture question queries for importance scoring)
    ref_cache = KV.clone_cache(cache)
    qc = KV.QueryCapture(model)
    C.sync(); t0 = time.perf_counter()
    ref_logits, _ = KV.forward_with_cache(model, suf, ref_cache, Lc)
    C.sync(); t_ref_suffix = time.perf_counter() - t0
    qc.remove()
    t0 = time.perf_counter()
    scores = KV.question_scores(model, qc.q, ref_cache, Lc, torch.arange(Lc, Lc + len(suf)))
    C.sync(); out["scoring_sec"] = time.perf_counter() - t0 + t_ref_suffix   # scoring needs the question pass over the full cache
    del ref_cache
    c, info, _ = KV.apply_policy(cache, Lc, "fp16", budget, g)
    r = KV.run_method(model, tok, c, suf, Lc, ans, ref_logits, "fp16", {}, stop_ids=STOP)
    r.update(info); r["pred"] = KV.extract_code(r["gen_text"]); r["correct"] = r["pred"] == str(rec["answer"])
    out["fp16"] = r; del c
    for m in METHODS:
        c, info, sel = KV.apply_policy(cache, Lc, m, budget, g, scores)
        qs = {"quant_end": info.get("quant_end", 0)}
        r = KV.run_method(model, tok, c, suf, Lc, ans, ref_logits, m, qs, stop_ids=STOP)
        r.update(info); r["pred"] = KV.extract_code(r["gen_text"]); r["correct"] = r["pred"] == str(rec["answer"])
        decode_bytes = KV.bytes_fp16_tokens(len(suf) + r["decode_tokens"], g)
        r["decode_component_bytes_fp16"] = decode_bytes; r["total_live_cache_bytes"] = info["bytes"] + decode_bytes
        if sel is not None and len(ev):
            evt = torch.tensor(ev)
            r["evidence_retained_frac"] = float(torch.isin(sel, evt).sum(-1).float().mean() / len(ev))
            r["evidence_retained_frac_by_layer"] = (torch.isin(sel, evt).sum(-1).float().mean(-1) / len(ev)).tolist()
        if sel is not None and m in ("evict_question", "hybrid_q_int2"):
            torch.save({"sel": sel.to(torch.int16), "ev": ev, "Lctx": Lc}, C.rdir("t2c", "selections") / f"{rec['id']}_{m}.pt")
        out[m] = r; del c
    del cache, scores; C.free_cuda()
    return out

t_start = time.time()
for i, rec in enumerate(prompts):
    if store.has(f"p|{rec['id']}"): continue
    o = run_prompt(rec); store.put(f"p|{rec['id']}", o)
    if i % 10 == 0:
        print(f"{i:3d}/{len(prompts)} {rec['id']} L={o['Lctx']} " + " ".join(f"{m}={int(o[m]['correct'])}" for m in ["fp16"] + METHODS) + f"  [{time.time() - t_start:.0f}s]")

# %%
# ---------------- C5 tables: matched-budget comparison
P = [store.get(k) for k in store.keys() if k.startswith("p|")]
rows = []
for p in P:
    for m in ["fp16"] + METHODS:
        r = p[m]
        rows.append({"id": p["id"], "length": p["length"], "Lctx": p["Lctx"], "position": p["position"], "distractors": p["distractors"], "method": m,
                     "correct": int(r["correct"]), "ref_correct": int(p["fp16"]["correct"]), "ref_answer_nll": r["ref_answer_nll"],
                     "kl_last": r.get("kl_last"), "kl_mean_suffix": r.get("kl_mean_suffix"), "evidence_retained": r.get("evidence_retained_frac"),
                     "bytes": r["bytes"], "budget": p["budget_bytes"], "frac_fp16_bytes": r["fraction_of_fp16_bytes"], "within_budget": r.get("within_budget"),
                     "select_build_sec": r["select_build_sec"], "scoring_sec": p["scoring_sec"] if m in ("evict_question", "hybrid_q_int2") else 0.0,
                     "context_prefill_sec": p["context_prefill_sec"], "suffix_sec": r["suffix_prefill_sec"], "decode_sec": r["decode_sec"],
                     "decode_tokens": r["decode_tokens"], "peak_alloc_MB": r["peak_allocated_MB"], "total_live_bytes": r.get("total_live_cache_bytes"),
                     "pred": r["pred"], "gen_text": r["gen_text"]})
df = pd.DataFrame(rows); df.to_csv(OUT / "t2c_per_prompt.csv", index=False)
assert df[df.method != "fp16"].within_budget.all(), "a method exceeded the matched INT4 budget"
summary = df.groupby("method").agg(acc=("correct", "mean"), acc_given_ref_correct=("correct", lambda x: x[df.loc[x.index, "ref_correct"] == 1].mean()),
                                   ref_answer_nll=("ref_answer_nll", "mean"), kl_last=("kl_last", "mean"), kl_mean_suffix=("kl_mean_suffix", "mean"),
                                   evidence_retained=("evidence_retained", "mean"), frac_fp16_bytes=("frac_fp16_bytes", "mean"),
                                   bytes_MB=("bytes", lambda x: x.mean() / 2**20), select_build_ms=("select_build_sec", lambda x: 1000 * x.mean()),
                                   scoring_ms=("scoring_sec", lambda x: 1000 * x.mean()), suffix_ms=("suffix_sec", lambda x: 1000 * x.mean()),
                                   decode_ms_per_tok=("decode_sec", lambda x: 1000 * x.sum() / df.loc[x.index, "decode_tokens"].sum()),
                                   peak_alloc_MB=("peak_alloc_MB", "mean"), n=("correct", "size")).reindex(["fp16"] + METHODS)
display(summary.round(4)); summary.to_csv(OUT / "t2c_matched_budget_table.csv")

# %%
# ---------------- paired bootstrap (2,000 resamples over prompts) for the principal differences
piv = df.pivot(index="id", columns="method", values="correct")
pairs = [("fp16", m) for m in METHODS] + [("evict_sink_recent", "evict_question"), ("int4_tokenwise", "int4_cwk"),
                                         ("evict_question", "hybrid_q_int2"), ("int4_cwk", "hybrid_q_int2"), ("evict_question", "int4_cwk")]
ci = []
for a, b in pairs:
    r = C.paired_bootstrap(piv[a].values, piv[b].values, n=2000)
    ci.append({"comparison": f"{b} - {a}", "diff_pp": 100 * r["diff"], "ci_low_pp": 100 * r["ci_low"], "ci_high_pp": 100 * r["ci_high"], "n": r["n"]})
ci = pd.DataFrame(ci); display(ci.round(2)); ci.to_csv(OUT / "t2c_bootstrap.csv", index=False)

# %%
# ---------------- breakdowns (descriptive: 10 prompts per cell)
for fac in ("length", "position", "distractors"):
    t = df.pivot_table(index=fac, columns="method", values="correct", aggfunc="mean")[["fp16"] + METHODS]
    display(t.round(3)); t.to_csv(OUT / f"t2c_by_{fac}.csv")
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
for a, fac in zip(ax, ("length", "position", "distractors")):
    df.pivot_table(index=fac, columns="method", values="correct", aggfunc="mean")[["fp16"] + METHODS].plot.bar(ax=a, legend=fac == "length")
    a.set_ylabel("exact-match accuracy"); a.set_ylim(0, 1.05)
plt.tight_layout(); plt.savefig(FIG / "breakdown.png", dpi=150); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for m in METHODS:
    d = df[df.method == m]
    ax[0].scatter(d.kl_last + 1e-8, d.ref_answer_nll, s=8, label=m)
    if d.evidence_retained.notna().any():
        ax[1].scatter(d.evidence_retained, d.correct + np.random.default_rng(0).uniform(-0.05, 0.05, len(d)), s=8, label=m)
ax[0].set_xscale("log"); ax[0].set_xlabel("post-prefill KL(FP16 || method)"); ax[0].set_ylabel("reference-answer NLL"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("fraction of evidence tokens retained (FP16)"); ax[1].set_ylabel("correct (jittered)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "kl_nll_evidence.png", dpi=150); plt.show()

# %%
# ---------------- C5 systems: packed encode/decode + decode step with unpacking vs FP16 at batch 1 and 8, both context lengths
for B in (1, 8):
    for L in ((2048, 4096) if not SMOKE else (256,)):
        for bits in (4, 2):
            key = f"pack|B{B}|L{L}|b{bits}"
            if store.has(key): continue
            try:
                r = KV.pack_benchmark(model, B, L, bits, reps=10 if not SMOKE else 2)
            except torch.cuda.OutOfMemoryError:
                r = {"B": B, "L": L, "bits": bits, "error": "OOM"}
            store.put(key, r); C.free_cuda()
            print(key, r.get("error") or f"pack {r['pack']['mean']:.2f} ms  unpack {r['unpack']['mean']:.2f} ms  step fp16 {r['decode_step_fp16']['mean']:.2f} ms  step+unpack {r['decode_step_unpack']['mean']:.2f} ms  bytes {r['serialized_bytes']}/{r['formula_bytes']}")
rows = []
for k in store.keys():
    if not k.startswith("pack|"): continue
    r = store.get(k)
    if "error" in r: rows.append(r); continue
    rows.append({"B": r["B"], "L": r["L"], "bits": r["bits"], "pack_ms": r["pack"]["mean"], "unpack_ms": r["unpack"]["mean"],
                 "serialized_MB": r["serialized_bytes"] / 2**20, "formula_MB": r["formula_bytes"] / 2**20, "fp16_MB": r["fp16_bytes"] / 2**20,
                 "decode_step_fp16_ms": r["decode_step_fp16"]["mean"], "decode_step_unpack_ms": r["decode_step_unpack"]["mean"],
                 "peak_alloc_fp16_MB": r["decode_step_fp16"]["peak_allocated_MB"], "peak_alloc_unpack_MB": r["decode_step_unpack"]["peak_allocated_MB"],
                 "roundtrip_max_abs": r["roundtrip_ok_vs_fakequant"]})
pk = pd.DataFrame(rows); display(pk.round(3)); pk.to_csv(OUT / "t2c_packing_benchmark.csv", index=False)

# %%
# ---------------- aligned qualitative generations (fixed rule: first prompt of every length x position cell with 8 distractors)
sel_ids = []
for p in P:
    if p["distractors"] == 8 and not any((q["length"], q["position"]) == (p["length"], p["position"]) for q in sel_ids):
        sel_ids.append(p)
for p in sel_ids[:6]:
    rec = [r for r in prompts if r["id"] == p["id"]][0]
    s, e = rec["evidence"] if rec["evidence"] else (0, 0)
    print(f"\n=== {p['id']} L={p['Lctx']} pos={p['position']} distractors={p['distractors']} gold={p['answer']}\n evidence: {rec['context'][s:e][:160]!r}")
    for m in ["fp16"] + METHODS:
        r = p[m]
        print(f"  {m:18s} -> {r['gen_text'][:40]!r:44s} correct={r['correct']}  KL={r.get('kl_last', 0):.4f}  ev_kept={r.get('evidence_retained_frac')}")
    f = C.RESULTS_ROOT / "t2c" / "selections" / f"{p['id']}_evict_question.pt"
    if f.exists():
        d = torch.load(f); mask = np.zeros((d["sel"].shape[0], d["Lctx"]))
        for l in range(d["sel"].shape[0]):
            mask[l, d["sel"][l, 0].long().numpy()] = 1
        plt.figure(figsize=(12, 2)); plt.imshow(mask, aspect="auto", cmap="Greys", interpolation="nearest")
        for t in d["ev"]: plt.axvline(t, c="r", lw=0.3, alpha=0.5)
        plt.title(f"{p['id']}: question-aware FP16 selection (KV head 0) per layer; red = gold evidence tokens"); plt.xlabel("context position"); plt.ylabel("layer")
        plt.tight_layout(); plt.savefig(FIG / f"selection_{p['id']}.png", dpi=150); plt.show()
