# %% [markdown]
# # PA4 – Task 1, Q3 refinement: projection-level mixed precision
# **Runtime:** T4 ≈ 35–45 min (784 single-projection probes ≈ 15–20 min, 4 dev-set candidates, 2 full evaluations with 2,000 HellaSwag).
#
# Why: the block-level Q3 (one bit width per Transformer block, bits ∈ {2,3,4,8}) selected the **uniform** allocation at both budgets.
# Its probes show that moving a block from 4 to 8 bits saves far less NLL than the four 4→3 downgrades needed to pay for it, and
# 2-bit blocks cost an order of magnitude more. With a whole block as the unit there is no profitable trade. That design is
# kept and reported as an unsuccessful allocation unit. Here the unit is the **projection** (196 matrices of very different sizes:
# k/v are 6× smaller than q/o and 35× smaller than the MLP matrices), so cheap high-value upgrades become available.
#
# Same AWQ-style quantiser as Q2 (group 128, asymmetric, FP16 scale + uint8 zero-point); only bit widths change. Inside an AWQ
# scaling group (q/k/v, gate/up) the scale searched for the group's lowest quantised bit width is used.
# Sensitivity candidates: (a) **probe ΔNLL** of quantising one projection alone (16 calibration sequences, b ∈ {2,3,4,8});
# (b) **local error** = AWQ relative output error of that projection on calibration activations (from the T1 sweep).
# Allocation rule: exact multiple-choice knapsack (DP) under the packed-byte budget of uniform Q2 INT4 / INT3. The candidate is chosen
# on the 32-sequence C4 **dev** set only. Requires the T1 results (restored run, or `prior_results/t1` committed in this repo).

# %%
#INCLUDE _setup.py

# %%
if RUN_DATA_SETUP and Path(DATA_DIR).exists() and (Path(DATA_DIR) / "scripts" / "setup_data.py").exists():
    sh(f"cd {DATA_DIR} && python scripts/setup_data.py --public")
import json, math, time, shutil, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, data as D, compress as K
from pa4lib.models import load_model, load_tokenizer
C.set_seed(C.SEED)
OUT = C.rdir("t1"); FIG = C.rdir("t1", "figs"); SEL = C.rdir("t1", "selections")
PRIOR = Path(REPO_DIR) / "prior_results" / "t1"
for f in ("calibration_sweep.pt", "store.json", "q3_probe.json", "q3_dev_selection.json"):
    if not (OUT / f).exists() and (PRIOR / f).exists():
        shutil.copy(PRIOR / f, OUT / f); print("restored", f, "from prior_results")
assert (OUT / "calibration_sweep.pt").exists() and (OUT / "store.json").exists(), "T1 results not found (run T1 first or commit prior_results/t1)"
store = C.ResultStore(OUT / "store.json")              # same store as T1 -> one summary for all conditions
qstore = C.ResultStore(OUT / "store_q3proj.json")
MODEL_ID = "Qwen/Qwen2.5-1.5B"
tok = load_tokenizer(MODEL_ID)
model = load_model(MODEL_ID, torch.float16)
cal = torch.load(OUT / "calibration_sweep.pt", weights_only=False)
calib = D.t1_calibration(tok, "calib", n=128, out_dir=SEL)
dev = D.t1_calibration(tok, "dev", n=32, out_dir=SEL)
wt = D.t1_eval_windows(tok, "wikitext2", out_dir=SEL)
c4v = D.t1_eval_windows(tok, "c4val", out_dir=SEL)
hs = D.t1_hellaswag(2000, out_dir=SEL)
if SMOKE:
    dev["input_ids"] = dev["input_ids"][:8]; wt["windows"] = wt["windows"][:6]; c4v["windows"] = c4v["windows"][:6]; hs = hs[:64]
PROBE_IDS = calib["input_ids"][:16]
L = model.config.num_hidden_layers
bank = K.WeightBank(model)
BITS = (2, 3, 4, 8)
dev_dev = next(model.parameters()).device

# %%
# ---------------- single-projection probes: quantise ONE projection (others FP16), NLL increase on 16 calibration sequences
if not qstore.has("probe"):
    bank.restore(model)
    base = K.dev_nll(model, PROBE_IDS)
    res = {}
    t0 = time.time()
    for l in range(L):
        for n in K.PROJ:
            for b in BITS:
                bank.restore_layer(model, l)
                K.apply_quant_proj(model, {(l, n): b}, cal["awq"])
                res[f"{l}.{n}.{b}"] = K.dev_nll(model, PROBE_IDS) - base
        bank.restore_layer(model, l)
        print(f"  layer {l}: " + " ".join(f"{n[:-5]}:{res[f'{l}.{n}.3']:.4f}/{res[f'{l}.{n}.4']:.4f}" for n in K.PROJ) + f"  [{time.time() - t0:.0f}s]")
    qstore.put("probe", {"base_nll": base, "delta_nll": res, "probe_sec": time.time() - t0})
pr = qstore.get("probe")
print("probe time", round(pr["probe_sec"]), "s")

# %%
numel = {(l, n): K.get_proj(K.blocks(model)[l], n).weight.numel() for l in range(L) for n in K.PROJ}
SENS = {"probe_dnll": {(l, n): {b: max(0.0, pr["delta_nll"][f"{l}.{n}.{b}"]) for b in BITS} for l in range(L) for n in K.PROJ},
        # local relative output error, scaled by the projection's share of parameters so that errors of small and large
        # matrices are comparable on one objective (a size-weighted proxy; the probe is the direct measurement)
        "local_err": {(l, n): {b: cal["err"][f"{l}.{n}"][f"awq_{b}"] * numel[(l, n)] / max(numel.values()) for b in BITS} for l in range(L) for n in K.PROJ}}
fig, ax = plt.subplots(1, 3, figsize=(17, 3.6))
for a, b in zip(ax, (2, 3, 4)):
    M_ = np.array([[SENS["probe_dnll"][(l, n)][b] for n in K.PROJ] for l in range(L)]).T
    im = a.imshow(M_, aspect="auto", cmap="magma"); a.set_yticks(range(7)); a.set_yticklabels(K.PROJ); a.set_xlabel("block"); a.set_title(f"probe ΔNLL, {b}-bit")
    plt.colorbar(im, ax=a)
plt.tight_layout(); plt.savefig(FIG / "q3proj_sensitivity.png", dpi=150); plt.show()

# %%
# ---------------- allocation (exact knapsack) for both budgets, dev-set selection between sensitivity candidates
def alloc(sname, ref):
    items = [((l, n), numel[(l, n)], SENS[sname][(l, n)]) for l in range(L) for n in K.PROJ]
    return K.mckp_bytes(items, BITS, ref)

if not qstore.has("selection"):
    sel = {}
    for ref in (4, 3):
        cands = []
        for sname in SENS:
            bm, obj = alloc(sname, ref)
            bank.restore(model); K.apply_quant_proj(model, bm, cal["awq"])
            by = K.quant_model_bytes_proj(model, bm)
            cands.append({"sens": sname, "objective": obj, "dev_nll": K.dev_nll(model, dev["input_ids"]), "total_bytes": by["total_bytes"],
                          "bits": {f"{l}.{n}": b for (l, n), b in bm.items()}})
            print(f"INT{ref} budget | {sname:10s} dev NLL {cands[-1]['dev_nll']:.4f}  bytes {by['total_bytes'] / 2**20:.2f} MB  "
                  f"bits used: {pd.Series(list(bm.values())).value_counts().to_dict()}")
        bank.restore(model); K.apply_quant(model, ref, cal["awq"])
        uni = K.dev_nll(model, dev["input_ids"])
        prev_block = C.load_json(OUT / "q3_dev_selection.json", {}).get(str(ref), {}).get("chosen", {}).get("dev_nll")
        sel[str(ref)] = {"candidates": cands, "uniform_Q2_dev_nll": uni, "block_level_Q3_dev_nll": prev_block,
                         "chosen": min(cands, key=lambda c: c["dev_nll"])}
        print(f"  uniform Q2 INT{ref} dev NLL {uni:.4f} | block-level Q3 {prev_block} | chosen: {sel[str(ref)]['chosen']['sens']}")
    qstore.put("selection", sel); C.save_json(sel, OUT / "q3proj_dev_selection.json")
    bank.restore(model)
sel = qstore.get("selection")

# %%
# ---------------- evaluate the chosen allocations exactly like every other T1 condition (full 2,000 HellaSwag)
LAT_REPS = 5 if not SMOKE else 2
def evaluate(name, extra):
    t0 = time.time(); r = {"name": name, **extra}
    r["wikitext2"] = K.eval_ppl(model, wt["windows"]); r["c4val"] = K.eval_ppl(model, c4v["windows"])
    r["hellaswag"] = K.eval_hellaswag(model, tok, hs); r["hellaswag"]["subset"] = "full2000"
    r["latency"] = K.measure_latency(model, reps=LAT_REPS, prompt_lens=(512, 2048) if not SMOKE else (64, 128), decode_tokens=64 if not SMOKE else 8)
    r["eval_sec"] = time.time() - t0
    print(f"{name}: wt2 {r['wikitext2']['ppl']:.3f}  c4 {r['c4val']['ppl']:.3f}  HS acc {r['hellaswag']['acc']:.4f} acc_norm {r['hellaswag']['acc_norm']:.4f}")
    return r

for ref in (4, 3):
    name = f"Q3proj_mixed_le_int{ref}"
    if store.has(name): continue
    ch = sel[str(ref)]["chosen"]
    bm = {(int(k.split(".")[0]), k.split(".")[1]): int(b) for k, b in ch["bits"].items()}
    bank.restore(model)
    st = K.apply_quant_proj(model, bm, cal["awq"])
    by = K.quant_model_bytes_proj(model, bm, measure_actual=True)
    budget = store.get(f"Q2_awq_int{ref}")["bytes"]["total_bytes"]
    by["budget_Q2_total_bytes"] = budget; by["within_budget"] = by["total_bytes"] <= budget
    assert by["within_budget"], (by["total_bytes"], budget)
    st["calib_rel_err_mean"] = float(np.mean([cal["err"][f"{l}.{n}"][f"awq_{b}"] for (l, n), b in bm.items()]))
    r = evaluate(name, {"quant": st, "bytes": by, "bits_map": ch["bits"], "family": "Q3proj", "sensitivity": ch["sens"]})
    store.put(name, r)
bank.restore(model)

# %%
# ---------------- bit maps, matched-budget check, paired bootstrap vs Q2 (and vs the block-level Q3)
fig, ax = plt.subplots(1, 2, figsize=(16, 3.4))
for a, ref in zip(ax, (4, 3)):
    bmap = store.get(f"Q3proj_mixed_le_int{ref}")["bits_map"]
    M_ = np.array([[bmap[f"{l}.{n}"] for l in range(L)] for n in K.PROJ])
    im = a.imshow(M_, aspect="auto", cmap="viridis", vmin=2, vmax=8); a.set_yticks(range(7)); a.set_yticklabels(K.PROJ); a.set_xlabel("block")
    a.set_title(f"Q3 projection-level bits (≤ Q2 INT{ref} packed bytes)"); plt.colorbar(im, ax=a)
plt.tight_layout(); plt.savefig(FIG / "q3proj_bit_map.png", dpi=150); plt.show()

rows, CI = [], {}
for ref in (4, 3):
    q2, q3p = store.get(f"Q2_awq_int{ref}"), store.get(f"Q3proj_mixed_le_int{ref}")
    rows.append({"budget": f"INT{ref}", "Q2_bytes_MB": q2["bytes"]["total_bytes"] / 2**20, "Q3proj_bytes_MB": q3p["bytes"]["total_bytes"] / 2**20,
                 "Q3proj_nominal_bits": q3p["bytes"]["nominal_bits_per_eligible_weight"], "within_budget": q3p["bytes"]["within_budget"],
                 "Q2_wt2": q2["wikitext2"]["ppl"], "Q3proj_wt2": q3p["wikitext2"]["ppl"], "Q2_c4": q2["c4val"]["ppl"], "Q3proj_c4": q3p["c4val"]["ppl"],
                 "Q2_hs_acc_norm": q2["hellaswag"]["acc_norm"], "Q3proj_hs_acc_norm": q3p["hellaswag"]["acc_norm"],
                 "dev_nll_Q2": sel[str(ref)]["uniform_Q2_dev_nll"], "dev_nll_Q3proj": sel[str(ref)]["chosen"]["dev_nll"], "sensitivity": q3p["sensitivity"]})
    out = {}
    for suite in ("wikitext2", "c4val"):
        out[suite] = C.paired_bootstrap_ppl(q2[suite]["per_window_nll"], q2[suite]["per_window_ntok"], q3p[suite]["per_window_nll"], q3p[suite]["per_window_ntok"])
    out["hs_acc"] = C.paired_bootstrap(np.array(q2["hellaswag"]["correct"]), np.array(q3p["hellaswag"]["correct"]))
    out["hs_acc_norm"] = C.paired_bootstrap(np.array(q2["hellaswag"]["correct_norm"]), np.array(q3p["hellaswag"]["correct_norm"]))
    CI[f"Q3proj-Q2@int{ref}"] = out
    print(f"Q3proj-Q2 @INT{ref}: ΔPPL wt2 {out['wikitext2']['diff']:+.3f} [{out['wikitext2']['ci_low']:+.3f},{out['wikitext2']['ci_high']:+.3f}]  "
          f"ΔPPL c4 {out['c4val']['diff']:+.3f} [{out['c4val']['ci_low']:+.3f},{out['c4val']['ci_high']:+.3f}]  "
          f"Δacc_norm {100 * out['hs_acc_norm']['diff']:+.2f}pp [{100 * out['hs_acc_norm']['ci_low']:+.2f},{100 * out['hs_acc_norm']['ci_high']:+.2f}]")
display(pd.DataFrame(rows).round(4)); pd.DataFrame(rows).to_csv(OUT / "q3proj_summary.csv", index=False)
C.save_json(CI, OUT / "q3proj_bootstrap.json")
# bits per projection type (how the rule spends the budget)
for ref in (4, 3):
    bmap = store.get(f"Q3proj_mixed_le_int{ref}")["bits_map"]
    print(f"INT{ref} budget, bits by projection type:", {n: pd.Series([bmap[f'{l}.{n}'] for l in range(L)]).value_counts().sort_index().to_dict() for n in K.PROJ})
