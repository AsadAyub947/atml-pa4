# %% [markdown]
# # PA4 – Task 2 Part A: exact attention operators (dense / tiled online-softmax / PyTorch SDPA)
# **Runtime:** T4 ≈ 15–25 min · L4/A100 ≈ 8–12 min · `SMOKE=True` ≈ 2 min.
# B=2, H=4, d_h=64, L ∈ {256 … 8192}, FP16 and FP32, 10 warmed-up CUDA-synchronised repetitions per condition.
# The Python tiled implementation is an exact correctness reference; its backward runs through autograd and stores all tile
# intermediates — it is **not** an IO-aware fused kernel. On T4 (sm_75) the FlashAttention SDPA backend is usually unavailable,
# which the backend table records rather than assumes.

# %%
#INCLUDE _setup.py

# %%
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, attention as A
C.set_seed(C.SEED)
OUT = C.rdir("t2a"); FIG = C.rdir("t2a", "figs")
store = C.ResultStore(OUT / "store.json")
dev = C.device()
B, H, D = 2, 4, 64
LENS = [256, 512, 1024, 2048, 4096, 8192] if not SMOKE else [256, 512]
DTYPES = [torch.float16, torch.float32] if dev.type == "cuda" else [torch.float32]
REPS = 10 if not SMOKE else 2
TILE = 128
env = C.env_record({"B": B, "H": H, "d": D, "tile": TILE}); C.save_json(env, OUT / "env.json"); print(env)

# %%
# ---------------- A1/A2 correctness: causality, edge cases, tile-size / dtype sweep
if not store.has("causality"):
    store.put("causality", {"dense": A.causality_test(A.dense_attention, device=dev),
                            "tiled": A.causality_test(lambda q, k, v: A.tiled_attention(q, k, v, 64, 64), device=dev),
                            "sdpa": A.causality_test(A.sdpa, device=dev)})
if not store.has("edge_cases"):
    store.put("edge_cases", A.edge_cases(dev))
print(store.get("causality")); print(store.get("edge_cases"))
if not store.has("tile_sweep"):
    rows = []
    for dt in DTYPES:
        q, k, v = A.make_qkv(B, H, 1024 if not SMOKE else 256, D, torch.float32, dev)
        ref = A.dense_attention(q, k, v)
        for t in (32, 64, 128, 256):
            o = A.tiled_attention(q.to(dt), k.to(dt), v.to(dt), t, t)
            rows.append({"dtype": str(dt), "tile": t, "max_abs_vs_fp32_dense": (o.float() - ref).abs().max().item()})
    store.put("tile_sweep", rows)
display(pd.DataFrame(store.get("tile_sweep")))

# %%
# ---------------- output & gradient error vs dense FP32 reference (feasible lengths)
if not store.has("accuracy"):
    rows, cache = [], {}
    for L in LENS:
        for dt in DTYPES:
            for impl in ("dense", "tiled", "sdpa"):
                try:
                    r = A.accuracy(impl, B, H, L, D, dt, dev, TILE, cache)
                except torch.cuda.OutOfMemoryError:
                    r = {"impl": impl, "L": L, "dtype": str(dt), "error": "OOM (reference or impl)"}
                rows.append(r); C.free_cuda()
                print(L, dt, impl, r.get("out", r.get("error")))
        cache.clear(); C.free_cuda()
    store.put("accuracy", rows)
acc = pd.json_normalize(store.get("accuracy")); acc.to_csv(OUT / "accuracy.csv", index=False)
display(acc[[c for c in acc.columns if c in ("impl", "L", "dtype", "out.max_abs", "out.rel_fro", "dq.rel_fro", "dk.rel_fro", "dv.rel_fro", "error")]])

# %%
# ---------------- A3 backends: which SDPA backends run on this GPU / dtype; what default SDPA dispatches to
if not store.has("backends"):
    rows = []
    for dt in DTYPES:
        q, k, v = A.make_qkv(B, H, 1024, D, dt, dev)
        info = A.detect_sdpa_backend(q, k, v)
        row = {"dtype": str(dt), "default_dispatch": info["dispatched"], "kernels": "; ".join(info["kernel_names"][:4])}
        for b in A.SDPA_BACKENDS:
            try:
                A.sdpa(q, k, v, b); C.sync(); row[b] = "ok"
            except Exception as e:
                row[b] = "unsupported: " + str(e).split("\n")[0][:80]
        rows.append(row)
    store.put("backends", rows)
display(pd.DataFrame(store.get("backends")))

# %%
# ---------------- latency & memory benchmark
IMPLS = ["dense", "tiled", "sdpa"] + [f"sdpa_{b}" for b in A.SDPA_BACKENDS]
for L in LENS:
    for dt in DTYPES:
        for impl in IMPLS:
            key = f"bench|{impl}|{L}|{dt}"
            if store.has(key):
                continue
            ok = [r for r in store.get("backends") if r["dtype"] == str(dt)][0]
            if impl.startswith("sdpa_") and ok.get(impl[5:], "").startswith("unsupported"):
                store.put(key, {"impl": impl, "L": L, "dtype": str(dt).replace("torch.", ""), "error": "backend unsupported"}); continue
            r = A.bench(impl, B, H, L, D, dt, dev, REPS, TILE)
            store.put(key, r)
            print(key, r["error"] if "error" in r else f"fwd {r['fwd']['mean']:.2f} ms  fwd+bwd {r['fwd_bwd']['mean']:.2f} ms  peak {r['fwd_bwd_mem']['peak_allocated_MB']}")
rows = []
for k in store.keys():
    if not k.startswith("bench|"):
        continue
    r = store.get(k)
    rows.append({"impl": r["impl"], "L": r["L"], "dtype": r["dtype"], "error": r.get("error"),
                 "fwd_ms": r.get("fwd", {}).get("mean"), "fwd_std": r.get("fwd", {}).get("std"),
                 "fwd_bwd_ms": r.get("fwd_bwd", {}).get("mean"), "fwd_bwd_std": r.get("fwd_bwd", {}).get("std"),
                 "fwd_peak_alloc_MB": r.get("fwd_mem", {}).get("peak_allocated_MB"), "fwd_peak_reserved_MB": r.get("fwd_mem", {}).get("peak_reserved_MB"),
                 "fwdbwd_peak_alloc_MB": r.get("fwd_bwd_mem", {}).get("peak_allocated_MB"), "fwdbwd_peak_reserved_MB": r.get("fwd_bwd_mem", {}).get("peak_reserved_MB")})
bench = pd.DataFrame(rows); bench.to_csv(OUT / "bench.csv", index=False); display(bench)

# %%
fig, ax = plt.subplots(2, 3, figsize=(17, 8))
for row, dt in enumerate(sorted(bench.dtype.unique())):
    if row > 1: break
    for impl in IMPLS:
        d = bench[(bench.impl == impl) & (bench.dtype == dt) & bench.error.isna()].sort_values("L")
        if len(d) == 0: continue
        ax[row, 0].plot(d.L, d.fwd_ms, marker="o", label=impl); ax[row, 1].plot(d.L, d.fwd_bwd_ms, marker="o", label=impl)
        if d.fwdbwd_peak_alloc_MB.notna().any(): ax[row, 2].plot(d.L, d.fwdbwd_peak_alloc_MB, marker="o", label=impl)
    for a, t in zip(ax[row], ("forward (ms)", "forward+backward (ms)", "peak allocated fwd+bwd (MB)")):
        a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(f"{dt}: {t}"); a.set_xlabel("sequence length L"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "latency_memory.png", dpi=150); plt.show()
d = acc[acc["out.rel_fro"].notna()] if "out.rel_fro" in acc else acc
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for (impl, dt), g in d.groupby(["impl", "dtype"]):
    ax[0].plot(g.L, g["out.rel_fro"], marker="o", label=f"{impl} {dt}"); ax[1].plot(g.L, g["dq.rel_fro"], marker="o", label=f"{impl} {dt}")
for a, t in zip(ax, ("output rel. Frobenius error vs FP32 dense", "dQ rel. error vs FP32 dense")):
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(t); a.set_xlabel("L"); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "errors.png", dpi=150); plt.show()
print("theoretical intermediate storage at L=8192:", A.tiled_intermediate_elements(B, H, 8192, TILE, TILE))
