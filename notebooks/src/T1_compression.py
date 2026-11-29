# %% [markdown]
# # PA4 – Task 1: Model compression (pruning + weight-only PTQ) on Qwen2.5-1.5B
#
# **Runtime (single T4 16 GB, full run):** ≈ 2.0–2.5 h  ·  **L4:** ≈ 1.2 h  ·  **A100:** ≈ 40 min  ·  `SMOKE=True`: ≈ 10 min.
# Every condition is cached in `results/t1/store.json`; re-running the notebook after a disconnect skips finished conditions.
#
# Order: baseline → calibration sweep (Wanda norms, OWL outlier ratios, AWQ scale search for 2/3/4/8 bits, local errors)
# → P1 magnitude → P2 Wanda → P3 nonuniform (sensitivity + allocation, chosen on the 32-seq C4 dev set) → Q1 RTN → Q2 AWQ-style
# → Q3 mixed precision (exact knapsack under the Q2 INT4 / INT3 packed-byte budgets) → 2:4 diagnostic → tables, CIs, plots, qualitative cases.
#
# Implementation notes to state in the report: zeros and fake-quantised FP16 weights run through the **dense FP16** kernels, so
# latency/VRAM are measured but not expected to drop; packed sizes are computed (and verified by really bit-packing) separately.
# The AWQ part reproduces activation-aware per-channel scale search (grid of 20 α, s = mean|x|^α) and folding into RMSNorm / up_proj;
# it does **not** reproduce AWQ's weight-clipping search, its block-output loss, or the fused W4A16 inference kernels.

# %%
#INCLUDE _setup.py

# %%
if RUN_DATA_SETUP and Path(DATA_DIR).exists() and (Path(DATA_DIR) / "scripts" / "setup_data.py").exists():
    sh(f"cd {DATA_DIR} && python scripts/setup_data.py --public")

import json, math, time, copy
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from pa4lib import common as C, data as D, compress as K
from pa4lib.models import load_model, load_tokenizer

C.set_seed(C.SEED)
OUT = C.rdir("t1"); FIG = C.rdir("t1", "figs"); SEL = C.rdir("t1", "selections")
store = C.ResultStore(OUT / "store.json")
MODEL_ID = "Qwen/Qwen2.5-1.5B"
tok = load_tokenizer(MODEL_ID)
model = load_model(MODEL_ID, torch.float16)
env = C.env_record({"model": MODEL_ID, "revision": C.model_revision(model), "dtype": str(next(model.parameters()).dtype),
                    "attn_implementation": model.config._attn_implementation, "tokenizer": tok.name_or_path})
C.save_json(env, OUT / "env.json"); print(env)
enum = K.check_enumeration(model); C.save_json(enum, OUT / "enumeration.json"); print(enum)
assert enum["n_eligible_matrices"] == 7 * model.config.num_hidden_layers

# %%
# ---------------- data (fixed manifests; selections saved under results/t1/selections)
calib = D.t1_calibration(tok, "calib", n=128, out_dir=SEL)
dev = D.t1_calibration(tok, "dev", n=32, out_dir=SEL)
wt = D.t1_eval_windows(tok, "wikitext2", out_dir=SEL)
c4v = D.t1_eval_windows(tok, "c4val", out_dir=SEL)
hs = D.t1_hellaswag(2000, out_dir=SEL)
if SMOKE:
    calib["input_ids"] = calib["input_ids"][:16]; dev["input_ids"] = dev["input_ids"][:8]
    wt["windows"] = wt["windows"][:6]; c4v["windows"] = c4v["windows"][:6]; hs = hs[:64]
HS_SUB = hs[:512]
PROBE_IDS = calib["input_ids"][:16]       # calibration sequences used by isolated-block sensitivity probes
print("calib", tuple(calib["input_ids"].shape), "dev", tuple(dev["input_ids"].shape),
      "wikitext scored", sum(len(w["input_ids"]) - 1 for w in wt["windows"]), "c4val scored", sum(len(w["input_ids"]) - 1 for w in c4v["windows"]),
      "hellaswag", len(hs))

# %%
# ---------------- evaluation helper (paired: identical windows / examples for every condition)
bank = K.WeightBank(model)
LAT_REPS = 5 if not SMOKE else 2

def evaluate(name, hs_items, extra=None, latency=True):
    t0 = time.time()
    r = {"name": name, **(extra or {})}
    r["wikitext2"] = K.eval_ppl(model, wt["windows"])
    r["c4val"] = K.eval_ppl(model, c4v["windows"])
    r["hellaswag"] = K.eval_hellaswag(model, tok, hs_items)
    r["hellaswag"]["subset"] = "full2000" if len(hs_items) == len(hs) else "first512"
    if latency:
        r["latency"] = K.measure_latency(model, reps=LAT_REPS, prompt_lens=(512, 2048) if not SMOKE else (64, 128),
                                         decode_tokens=64 if not SMOKE else 8)
    r["eval_sec"] = time.time() - t0
    print(f"{name:28s} wt2 {r['wikitext2']['ppl']:8.3f}  c4 {r['c4val']['ppl']:8.3f}  HS acc {r['hellaswag']['acc']:.4f} "
          f"acc_norm {r['hellaswag']['acc_norm']:.4f} ({r['hellaswag']['subset']})  [{r['eval_sec']:.0f}s]")
    return r

def hs_items_for(full):
    return hs if full else HS_SUB

# %%
# ---------------- Step 1: unchanged FP16 baseline
if not store.has("fp16"):
    r = evaluate("fp16", hs, {"bytes": K.prune_model_bytes(model)})
    r["hellaswag_sub"] = K.eval_hellaswag(model, tok, HS_SUB)
    store.put("fp16", r)
base = store.get("fp16")
print(json.dumps(base["bytes"], indent=1)); print(json.dumps(base["latency"], indent=1)[:1500])

# %%
# ---------------- calibration sweep: one layer-by-layer pass computes every calibration statistic
CAL_PATH = OUT / "calibration_sweep.pt"
ccfg = K.CalibConfig(chunk=8 if torch.cuda.is_available() else 4)
if CAL_PATH.exists():
    cal = torch.load(CAL_PATH, weights_only=False)
else:
    C.reset_peak()
    cal = K.calibration_sweep(model, calib["input_ids"], ccfg)
    cal["peak_mem"] = C.peak_mem(); cal["config"] = ccfg.__dict__
    torch.save(cal, CAL_PATH)
    bank.restore(model)
print(f"calibration sweep {cal['time_total_sec']:.0f}s (AWQ search {cal['time_awq_sec']:.0f}s)", cal.get("peak_mem"))
L = model.config.num_hidden_layers
# AWQ alpha grid record
C.save_json({b: {k: {"alpha": v["alpha"], "loss": v["loss"], "grid": v["grid"]} for k, v in d.items()} for b, d in cal["awq"].items()},
            OUT / "awq_search.json")

def block_err(key):
    """Mean local relative output error over the 7 projections of each block for a condition key in cal['err']."""
    return np.array([np.mean([cal["err"][f"{l}.{n}"][key] for n in K.PROJ]) for l in range(L)])

# %%
# ---------------- P1 magnitude and P2 Wanda (uniform, per-output-row)
SPARS = [0.25, 0.50, 0.75]
for method, tag in (("magnitude", "P1"), ("wanda", "P2")):
    for s in SPARS:
        name = f"{tag}_{method}_{s}"
        if store.has(name):
            continue
        bank.restore(model)
        tg = K.per_matrix_zero_targets(model, s)
        st = K.apply_pruning(model, method, tg, cal["xnorm"])
        st["calib_rel_err_mean"] = float(block_err(("mag_" if method == "magnitude" else "wanda_") + str(s)).mean())
        r = evaluate(name, hs_items_for(s == 0.5), {"prune": st, "bytes": K.prune_model_bytes(model), "sparsity": s, "family": tag})
        store.put(name, r)
bank.restore(model)

# %% [markdown]
# ### P3 – nonuniform Wanda sparsity
# *Allocation unit:* the Transformer block (all 7 projections of a block share s_ℓ; zeros split across projections ∝ size, then per row).
# *Sensitivity candidates* (all from the 128 calibration sequences): (a) **OWL** layer outlier ratio of Wanda scores (M=5, Yin et al. 2024);
# (b) **local error**: mean relative output error of the block's projections under 50% Wanda; (c) **probe ΔNLL**: NLL increase on 16
# calibration sequences when only that block is Wanda-pruned to 75%.
# *Allocation rule (OWL-style):* v = minmax(sensitivity); s_ℓ = s̄ + λ(1−2v_ℓ), clipped to [0.10, 0.85], shifted (bisection) to the exact
# global budget and rounded to integers by largest remainder. (sensitivity, λ ∈ {0.02,0.05,0.08,0.12}) is chosen by **dev-set NLL only**;
# all candidates are saved. The held-out suites are run only for the chosen allocation.

# %%
probe_path = OUT / "p3_probe.json"
probe = C.load_json(probe_path)
if probe is None:
    bank.restore(model)
    base_probe = K.dev_nll(model, PROBE_IDS)
    dn = []
    t0 = time.time()
    for l in range(L):
        bank.restore(model)
        tg = K.per_matrix_zero_targets(model, {i: (0.75 if i == l else 0.0) for i in range(L)})
        for li, n, m in K.eligible(model):
            if li != l:
                continue
            S = K.wanda_score(m.weight.data, cal["xnorm"][f"{li}.{n}"].to(m.weight.device))
            m.weight.data.mul_(K.prune_mask_rows(S, tg[f"{li}.{n}"]).to(m.weight.dtype))
        dn.append(K.dev_nll(model, PROBE_IDS) - base_probe)
    probe = {"base_nll": base_probe, "delta_nll_block_wanda75": dn, "probe_sec": time.time() - t0}
    C.save_json(probe, probe_path); bank.restore(model)
SENS_P = {"owl": np.array([cal["owl"][l] for l in range(L)]),
          "local_err": block_err("wanda_0.5"),
          "probe_dnll": np.array(probe["delta_nll_block_wanda75"])}
fig, ax = plt.subplots(1, 3, figsize=(15, 3))
for a, (k, v) in zip(ax, SENS_P.items()):
    a.bar(range(L), v); a.set_title(f"P3 sensitivity: {k}"); a.set_xlabel("block")
plt.tight_layout(); plt.savefig(FIG / "p3_sensitivity.png", dpi=150); plt.show()
print("Spearman between sensitivity measures:",
      pd.DataFrame(SENS_P).corr(method="spearman").round(3).to_dict())

# %%
block_sizes = np.array([sum(K.get_proj(K.blocks(model)[l], n).weight.numel() for n in K.PROJ) for l in range(L)])
N_ELIG = int(block_sizes.sum())

def p3_alloc(sens, target, lam):
    sl = K.owl_style_allocation(sens, target, lam, 0.10, 0.85, block_sizes)
    total = sum(K.per_matrix_zero_targets(model, target).values())          # exactly the P1/P2 number of zeros
    z = K.exact_block_zero_counts(sl, block_sizes, total)
    return {l: z[l] / block_sizes[l] for l in range(L)}, total

def apply_p3(alloc, total):
    tg = K.per_matrix_zero_targets(model, alloc)
    # per-matrix rounding inside blocks preserves block totals; verify the global total equals P1/P2
    assert sum(tg.values()) == total, (sum(tg.values()), total)
    return K.apply_pruning(model, "wanda", tg, cal["xnorm"])

LAMS = [0.02, 0.05, 0.08, 0.12]
sel_path = OUT / "p3_dev_selection.json"
p3sel = C.load_json(sel_path, {})
for target in (0.5, 0.75):
    key = str(target)
    if key in p3sel:
        continue
    bank.restore(model); K.apply_pruning(model, "wanda", K.per_matrix_zero_targets(model, target), cal["xnorm"])
    cands = [{"sens": "uniform(P2)", "lam": 0.0, "dev_nll": K.dev_nll(model, dev["input_ids"])}]
    for sname, sv in SENS_P.items():
        for lam in LAMS:
            bank.restore(model)
            alloc, total = p3_alloc(sv, target, lam)
            apply_p3(alloc, total)
            cands.append({"sens": sname, "lam": lam, "dev_nll": K.dev_nll(model, dev["input_ids"]), "alloc": alloc})
            print(target, sname, lam, round(cands[-1]["dev_nll"], 4))
    best = min(cands[1:], key=lambda c: c["dev_nll"])
    p3sel[key] = {"candidates": cands, "chosen": best}
    C.save_json(p3sel, sel_path)
bank.restore(model)

for target in (0.5, 0.75):
    name = f"P3_nonuniform_{target}"
    if store.has(name):
        continue
    ch = p3sel[str(target)]["chosen"]
    alloc = {int(k): v for k, v in ch["alloc"].items()}
    total = sum(K.per_matrix_zero_targets(model, target).values())
    bank.restore(model)
    st = apply_p3(alloc, total)
    st["matched_zeros_P1P2"] = total
    st["calib_rel_err_mean"] = None
    r = evaluate(name, hs_items_for(target == 0.5), {"prune": st, "bytes": K.prune_model_bytes(model), "sparsity": target, "family": "P3",
                                                       "allocation": alloc, "sensitivity": ch["sens"], "lambda": ch["lam"]})
    store.put(name, r)
bank.restore(model)
for t in (0.5, 0.75):
    r = store.get(f"P3_nonuniform_{t}"); p2 = store.get(f"P2_wanda_{t}")
    print(f"budget check {t}: P3 zeros {r['prune']['zeros']}  P2 zeros {p2['prune']['zeros']}  equal={r['prune']['zeros'] == p2['prune']['zeros']}")

# %%
# P3 sparsity maps
fig, ax = plt.subplots(figsize=(8, 3))
for t in (0.5, 0.75):
    a = store.get(f"P3_nonuniform_{t}")["allocation"]
    ax.plot(range(L), [a[str(l)] if str(l) in a else a[l] for l in range(L)], marker="o", label=f"P3 target {t}")
    ax.axhline(t, ls="--", c="gray")
ax.set_xlabel("block"); ax.set_ylabel("sparsity s_l"); ax.legend(); plt.tight_layout(); plt.savefig(FIG / "p3_sparsity_map.png", dpi=150); plt.show()

# %% [markdown]
# ### Q1 RTN and Q2 AWQ-style (b ∈ {8,4,3}, group 128, asymmetric, FP16 scale + uint8 zero-point, row-major bit packing)

# %%
# AWQ: verify that the full-precision rescaling alone preserves the function (before rounding)
if not store.has("awq_equivalence"):
    bank.restore(model)
    x = calib["input_ids"][:2].to(next(model.parameters()).device)
    with torch.no_grad():
        ref = model(x).logits.float()
        for l, layer in enumerate(K.blocks(model)):
            K.apply_awq_scales(layer, {k: cal["awq"][4][f"{l}.{k}"]["scale"] for k in K.AWQ_GROUPS})
        new = model(x).logits.float()
    eq = {"max_abs_logit_diff": (ref - new).abs().max().item(), "mean_abs_logit_diff": (ref - new).abs().mean().item(),
          "argmax_agreement": (ref.argmax(-1) == new.argmax(-1)).float().mean().item()}
    store.put("awq_equivalence", eq); bank.restore(model)
print("AWQ FP rescaling equivalence:", store.get("awq_equivalence"))

for bits in (8, 4, 3):
    for tag, use_awq in (("Q1_rtn", False), ("Q2_awq", True)):
        name = f"{tag}_int{bits}"
        if store.has(name):
            continue
        bank.restore(model)
        st = K.apply_quant(model, bits, cal["awq"] if use_awq else None)
        by = K.quant_model_bytes(model, bits, use_awq, measure_actual=True)
        st["calib_rel_err_mean"] = float(block_err(("awq_" if use_awq else "rtn_") + str(bits)).mean())
        r = evaluate(name, hs_items_for(bits in (4, 3)), {"quant": st, "bytes": by, "bits": bits, "family": tag[:2]})
        store.put(name, r)
bank.restore(model)

# %% [markdown]
# ### Q3 – mixed precision (bits ∈ {2,3,4,8}, same AWQ-style quantiser, only bit widths change)
# *Unit:* block. *Sensitivity candidates* (calibration data): (a) **probe ΔNLL** of quantising only block ℓ at b bits (16 calibration sequences),
# (b) **local error** = mean AWQ relative output error of the block's projections at b bits (from the sweep).
# *Allocation rule:* exact multiple-choice knapsack (DP). Because every block has the same shape and metadata does not depend on b,
# packed bytes are affine in Σ_ℓ b_ℓ, so the byte budget of uniform INT4 (INT3) is exactly Σ b_ℓ ≤ 4L (3L). The candidate is chosen by dev NLL.

# %%
qprobe_path = OUT / "q3_probe.json"
qprobe = C.load_json(qprobe_path)
if qprobe is None:
    bank.restore(model)
    base_probe = K.dev_nll(model, PROBE_IDS)
    d = {b: [] for b in (2, 3, 4, 8)}
    t0 = time.time()
    for l in range(L):
        for b in (2, 3, 4, 8):
            bank.restore(model)
            K.apply_quant(model, {i: (b if i == l else 16) for i in range(L)}, cal["awq"])
            d[b].append(K.dev_nll(model, PROBE_IDS) - base_probe)
    qprobe = {"base_nll": base_probe, "delta_nll": {str(b): v for b, v in d.items()}, "probe_sec": time.time() - t0}
    C.save_json(qprobe, qprobe_path); bank.restore(model)
SENS_Q = {"probe_dnll": {l: {b: max(0.0, qprobe["delta_nll"][str(b)][l]) for b in (2, 3, 4, 8)} for l in range(L)},
          "local_err": {l: {b: float(block_err(f"awq_{b}")[l]) for b in (2, 3, 4, 8)} for l in range(L)}}
fig, ax = plt.subplots(1, 2, figsize=(13, 3))
for a, (k, v) in zip(ax, SENS_Q.items()):
    for b in (2, 3, 4):
        a.plot(range(L), [v[l][b] for l in range(L)], marker=".", label=f"{b}-bit")
    a.set_yscale("log"); a.set_title(f"Q3 sensitivity: {k}"); a.set_xlabel("block"); a.legend()
plt.tight_layout(); plt.savefig(FIG / "q3_sensitivity.png", dpi=150); plt.show()

# %%
q3sel_path = OUT / "q3_dev_selection.json"
q3sel = C.load_json(q3sel_path, {})
for ref_bits in (4, 3):
    key = str(ref_bits)
    if key in q3sel:
        continue
    cands = []
    for sname, sv in SENS_Q.items():
        bm, obj = K.mckp_bits(sv, ref_bits * L)
        bank.restore(model); K.apply_quant(model, bm, cal["awq"])
        cands.append({"sens": sname, "bits": bm, "objective": obj, "dev_nll": K.dev_nll(model, dev["input_ids"]),
                      "bytes": K.quant_model_bytes(model, bm, True)["total_bytes"]})
        print(ref_bits, sname, [bm[l] for l in range(L)], round(cands[-1]["dev_nll"], 4))
    bank.restore(model); K.apply_quant(model, ref_bits, cal["awq"])
    cands.append({"sens": f"uniform(Q2 int{ref_bits})", "dev_nll": K.dev_nll(model, dev["input_ids"])})
    q3sel[key] = {"candidates": cands, "chosen": min(cands[:-1], key=lambda c: c["dev_nll"])}
    C.save_json(q3sel, q3sel_path)
bank.restore(model)

for ref_bits in (4, 3):
    name = f"Q3_mixed_le_int{ref_bits}"
    if store.has(name):
        continue
    ch = q3sel[str(ref_bits)]["chosen"]
    bm = {int(k): int(v) for k, v in ch["bits"].items()}
    bank.restore(model)
    st = K.apply_quant(model, bm, cal["awq"])
    by = K.quant_model_bytes(model, bm, True, measure_actual=True)
    budget = store.get(f"Q2_awq_int{ref_bits}")["bytes"]["total_bytes"]
    by["budget_Q2_total_bytes"] = budget; by["within_budget"] = by["total_bytes"] <= budget
    assert by["within_budget"], (by["total_bytes"], budget)
    r = evaluate(name, hs, {"quant": st, "bytes": by, "bits_map": bm, "family": "Q3", "sensitivity": ch["sens"]})
    store.put(name, r)
bank.restore(model)
fig, ax = plt.subplots(figsize=(8, 3))
for rb in (4, 3):
    bm = store.get(f"Q3_mixed_le_int{rb}")["bits_map"]
    ax.step(range(L), [bm[str(l)] if str(l) in bm else bm[l] for l in range(L)], where="mid", label=f"Q3 ≤ INT{rb} bytes")
ax.set_xlabel("block"); ax.set_ylabel("bits"); ax.legend(); plt.tight_layout(); plt.savefig(FIG / "q3_bit_map.png", dpi=150); plt.show()

# %%
# ---------------- structured 2:4 diagnostic (Wanda ranking, 50%)
if not store.has("P2_wanda_2of4_0.5"):
    bank.restore(model)
    st = K.apply_pruning(model, "wanda", None, cal["xnorm"], structured24=True)
    st["calib_rel_err_mean"] = float(block_err("wanda24_0.5").mean())
    r = evaluate("P2_wanda_2of4_0.5", HS_SUB, {"prune": st, "bytes": K.prune_model_bytes(model), "sparsity": 0.5, "family": "2:4"})
    store.put("P2_wanda_2of4_0.5", r)
bank.restore(model)

# %%
# ---------------- summary table with paired changes vs FP16 + bootstrap CIs
COND = [k for k in store.keys() if k not in ("awq_equivalence",)]
rows = []
for k in COND:
    r = store.get(k)
    hsr = r["hellaswag"]
    # paired HellaSwag on the first-512 subset for every condition
    base_sub = base["hellaswag_sub"] if "hellaswag_sub" in base else base["hellaswag"]
    sub_acc = np.mean(hsr["correct"][:len(HS_SUB)]); sub_accn = np.mean(hsr["correct_norm"][:len(HS_SUB)])
    by = r.get("bytes", {})
    rows.append({"condition": k, "family": r.get("family", "base"),
                 "achieved_sparsity": r.get("prune", {}).get("achieved_sparsity", 0.0),
                 "nominal_bits": by.get("nominal_bits_per_eligible_weight", 16),
                 "total_bytes_MB": (by["total_dense_fp16_bytes"] if k == "fp16" else (by.get("total_bytes") or by.get("total_sparse16_bytes"))) / 2**20,
                 "storage_format": "dense FP16" if k == "fp16" else ("packed int + meta" if "total_bytes" in by else "sparse16 (mask+nnz)"),
                 "dense_fp16_MB": base["bytes"]["total_dense_fp16_bytes"] / 2**20,
                 "wt2_ppl": r["wikitext2"]["ppl"], "wt2_nll": r["wikitext2"]["mean_nll"], "wt2_N": r["wikitext2"]["N"],
                 "c4_ppl": r["c4val"]["ppl"], "c4_nll": r["c4val"]["mean_nll"], "c4_N": r["c4val"]["N"],
                 "d_wt2_ppl": r["wikitext2"]["ppl"] - base["wikitext2"]["ppl"], "d_c4_ppl": r["c4val"]["ppl"] - base["c4val"]["ppl"],
                 "hs_subset": hsr["subset"], "hs_acc": hsr["acc"], "hs_acc_norm": hsr["acc_norm"],
                 "hs512_acc": sub_acc, "hs512_acc_norm": sub_accn,
                 "d_hs512_acc_pp": 100 * (sub_acc - np.mean(base_sub["correct"][:len(HS_SUB)])),
                 "calib_rel_err": r.get("prune", r.get("quant", {})).get("calib_rel_err_mean"),
                 "compress_sec": r.get("prune", r.get("quant", {})).get("compress_sec"),
                 "prefill512_ms": r["latency"]["prefill_512" if not SMOKE else "prefill_64"]["mean"],
                 "prefill2048_ms": r["latency"]["prefill_2048" if not SMOKE else "prefill_128"]["mean"],
                 "decode_ms_per_tok": r["latency"]["decode_64_after_512"]["ms_per_token"],
                 "peak_alloc_MB": r["latency"]["decode_64_after_512"]["peak_allocated_MB"]})
df = pd.DataFrame(rows); df.to_csv(OUT / "t1_summary.csv", index=False)
pd.set_option("display.width", 250); display(df.round(4))

# %%
def boot_pair(a, b):
    out = {}
    for suite in ("wikitext2", "c4val"):
        out[suite] = C.paired_bootstrap_ppl(a[suite]["per_window_nll"], a[suite]["per_window_ntok"], b[suite]["per_window_nll"], b[suite]["per_window_ntok"])
    n = min(len(a["hellaswag"]["correct"]), len(b["hellaswag"]["correct"]))
    out["hs_acc"] = C.paired_bootstrap(np.array(a["hellaswag"]["correct"][:n]), np.array(b["hellaswag"]["correct"][:n]))
    out["hs_acc_norm"] = C.paired_bootstrap(np.array(a["hellaswag"]["correct_norm"][:n]), np.array(b["hellaswag"]["correct_norm"][:n]))
    return out
CI = {}
for t in (0.5, 0.75):
    CI[f"P3-P2@{t}"] = boot_pair(store.get(f"P2_wanda_{t}"), store.get(f"P3_nonuniform_{t}"))
for b in (4, 3):
    CI[f"Q3-Q2@int{b}"] = boot_pair(store.get(f"Q2_awq_int{b}"), store.get(f"Q3_mixed_le_int{b}"))
CI["P2-P1@0.5"] = boot_pair(store.get("P1_magnitude_0.5"), store.get("P2_wanda_0.5"))
CI["Q2-Q1@int3"] = boot_pair(store.get("Q1_rtn_int3"), store.get("Q2_awq_int3"))
CI["2of4-unstructured@0.5"] = boot_pair(store.get("P2_wanda_0.5"), store.get("P2_wanda_2of4_0.5"))
C.save_json(CI, OUT / "t1_bootstrap.json")
for k, v in CI.items():
    print(f"{k:24s} ΔPPL wt2 {v['wikitext2']['diff']:+.3f} [{v['wikitext2']['ci_low']:+.3f},{v['wikitext2']['ci_high']:+.3f}]  "
          f"ΔPPL c4 {v['c4val']['diff']:+.3f} [{v['c4val']['ci_low']:+.3f},{v['c4val']['ci_high']:+.3f}]  "
          f"ΔHS acc {100*v['hs_acc']['diff']:+.2f}pp [{100*v['hs_acc']['ci_low']:+.2f},{100*v['hs_acc']['ci_high']:+.2f}] (n={v['hs_acc']['n']})")

# %%
# ---------------- trade-off plots
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for fam, mk in (("P1", "o-"), ("P2", "s-"), ("P3", "^-")):
    d = df[df.family == fam].sort_values("achieved_sparsity")
    ax[0].plot(d.achieved_sparsity, d.wt2_ppl, mk, label=fam); ax[1].plot(d.achieved_sparsity, d.c4_ppl, mk, label=fam)
for a, t in zip(ax[:2], ("WikiText-2 PPL (N=%d)" % base["wikitext2"]["N"], "C4-val PPL (N=%d)" % base["c4val"]["N"])):
    a.axhline(base["wikitext2"]["ppl"] if "Wiki" in t else base["c4val"]["ppl"], c="k", ls=":", label="FP16")
    a.set_yscale("log"); a.set_xlabel("achieved eligible-weight sparsity"); a.set_title(t); a.legend()
for fam, mk in (("Q1", "o"), ("Q2", "s"), ("Q3", "^")):
    d = df[df.family == fam]
    ax[2].scatter(d.total_bytes_MB, d.wt2_ppl, marker=mk, label=fam, s=50)
ax[2].scatter([base["bytes"]["total_dense_fp16_bytes"] / 2**20], [base["wikitext2"]["ppl"]], c="k", marker="*", s=120, label="FP16")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("total packed bytes incl. metadata (MB)"); ax[2].set_ylabel("WikiText-2 PPL")
ax[2].legend(); ax[2].set_title("quantisation: quality vs packed bytes")
plt.tight_layout(); plt.savefig(FIG / "tradeoffs.png", dpi=150); plt.show()

# calibration criterion vs held-out quality
d = df.dropna(subset=["calib_rel_err"])
plt.figure(figsize=(5, 4)); plt.scatter(d.calib_rel_err, d.wt2_ppl)
for _, r in d.iterrows(): plt.annotate(r.condition, (r.calib_rel_err, r.wt2_ppl), fontsize=6)
plt.xscale("log"); plt.yscale("log"); plt.xlabel("mean local relative output error (calibration)"); plt.ylabel("WikiText-2 PPL")
plt.tight_layout(); plt.savefig(FIG / "calib_err_vs_ppl.png", dpi=150); plt.show()
print("Spearman(calib err, wt2 ppl) =", d[["calib_rel_err", "wt2_ppl"]].corr(method="spearman").iloc[0, 1])
# do dev-set improvements carry over? (P3 / Q3 candidates: dev NLL vs held-out is only available for the chosen ones)
for t in ("0.5", "0.75"):
    c = p3sel[t]["candidates"]; print("P3", t, "dev NLL uniform", round(c[0]["dev_nll"], 4), "chosen", round(p3sel[t]["chosen"]["dev_nll"], 4),
                                      "| held-out wt2 P2", round(store.get(f"P2_wanda_{t}")["wikitext2"]["ppl"], 3), "P3", round(store.get(f"P3_nonuniform_{t}")["wikitext2"]["ppl"], 3))

# %%
# ---------------- RQ1: magnitude vs activation-aware scores across components / sparsity
ss = cal["score_summary"]
mo = pd.DataFrame([{"block": int(k.split(".")[0]), "proj": k.split(".")[1], "spearman_mag_vs_wanda": v["spearman_mag_vs_wanda"],
                    **{f"overlap_pruned_{s}": cal["err"][k][f"mask_overlap_pruned_{s}"] for s in SPARS},
                    **{f"err_mag_{s}": cal["err"][k][f"mag_{s}"] for s in SPARS}, **{f"err_wanda_{s}": cal["err"][k][f"wanda_{s}"] for s in SPARS},
                    "xnorm_max_over_median": v["xnorm_q"][3] / max(1e-9, v["xnorm_q"][1])} for k, v in ss.items()])
mo.to_csv(OUT / "rq1_scores_by_projection.csv", index=False)
display(mo.groupby("proj").mean(numeric_only=True).drop(columns="block").round(4))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
for n in K.PROJ:
    d = mo[mo.proj == n].sort_values("block")
    ax[0].plot(d.block, d["overlap_pruned_0.5"], label=n); ax[1].plot(d.block, d["err_mag_0.5"] / d["err_wanda_0.5"], label=n)
ax[0].set_title("fraction of Wanda-pruned weights also magnitude-pruned (50%)"); ax[1].set_title("local error ratio magnitude / Wanda (50%)")
ax[1].set_yscale("log"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "rq1_overlap.png", dpi=150); plt.show()

# %%
# ---------------- resource accounting: theoretical vs measured
res = df[["condition", "achieved_sparsity", "nominal_bits", "total_bytes_MB", "dense_fp16_MB", "compress_sec", "prefill512_ms", "prefill2048_ms",
          "decode_ms_per_tok", "peak_alloc_MB"]].copy()
res["theoretical_size_ratio"] = res.total_bytes_MB / res.dense_fp16_MB
res["measured_prefill2048_ratio"] = res.prefill2048_ms / df.loc[df.condition == "fp16", "prefill2048_ms"].iloc[0]
res["measured_decode_ratio"] = res.decode_ms_per_tok / df.loc[df.condition == "fp16", "decode_ms_per_tok"].iloc[0]
res.to_csv(OUT / "t1_resources.csv", index=False); display(res.round(3))
print("calibration sweep sec:", round(cal["time_total_sec"]), "| P3 probe sec:", round(probe["probe_sec"]), "| Q3 probe sec:", round(qprobe["probe_sec"]))

# %%
# ---------------- qualitative HellaSwag cases (fixed rule: first 6 IDs of the manifest + first 6 prediction flips P2→P3 at 50%)
show = ["fp16", "P1_magnitude_0.5", "P2_wanda_0.5", "P3_nonuniform_0.5", "Q1_rtn_int3", "Q2_awq_int3", "Q3_mixed_le_int3"]
p2c = np.array(store.get("P2_wanda_0.5")["hellaswag"]["correct"]); p3c = np.array(store.get("P3_nonuniform_0.5")["hellaswag"]["correct"])
flips = list(np.where(p2c != p3c)[0][:6])
for i in list(range(6)) + flips:
    it = hs[i]
    print(f"\n#{i} ind={it['ind']} label={it['label']} | {it['query'][:160]}")
    for j, ch in enumerate(it["choices"]): print(f"   [{j}] {ch[:90]}")
    for k in show:
        ll = store.get(k)["hellaswag"]["ll"][i]
        print(f"   {k:22s} ll={np.round(ll, 2)} pred={int(np.argmax(ll))} pred_norm={int(np.argmax(np.array(ll) / np.array([len(c) for c in it['choices']])))}")
C.save_json({"rule": "first 6 manifest IDs + first 6 P2/P3@0.5 prediction flips", "rows": [int(i) for i in list(range(6)) + flips]}, OUT / "qualitative_selection.json")
