# %% [markdown]
# # PA4 – Task 3b: fixed prefix banks, distribution alignment (KL / TV / expected acceptance), standalone draft accuracy
# **Runtime:** T4 ≈ 30–45 min (bank generation ≈ 10 min if the staff banks are missing; alignment metrics ≈ 10 min; standalone
# accuracy with 512-token math cap for 5 drafts + target ≈ 15 min) · A100 ≈ 12 min · `SMOKE=True` ≈ 3 min. Requires T3a.
#
# Banks: (i) target, (ii) original student, (iii) exact speculative sampling with the original student at γ=4 — (i) and (iii) sample the
# same target-prefix law (distributional consistency control); plus one frozen rollout bank from **each** trained student; and a separate
# long-response target bank (positions 65–192, math). Up to 32 saved positions per prompt are drawn once (seeded) and every draft is
# scored on exactly those prefix IDs/positions. All metrics are token-weighted over (prompt, position) pairs.

# %%
#INCLUDE _setup.py

# %%
if RUN_DATA_SETUP and Path(DATA_DIR).exists() and (Path(DATA_DIR) / "scripts" / "setup_data.py").exists():
    sh(f"cd {DATA_DIR} && python scripts/setup_data.py --prefix-banks")
import json, time, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, data as D, specdec as S, distill as DS
from pa4lib.models import load_model, load_tokenizer
C.set_seed(C.SEED)
OUT = C.rdir("t3"); FIG = C.rdir("t3", "figs"); AD = C.rdir("t3", "adapters"); BK = C.rdir("t3", "banks")
store = C.ResultStore(OUT / "store_t3b.json")
T_ID, S_ID = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
tok = load_tokenizer(T_ID)
target = load_model(T_ID, torch.float16).eval()
dev = next(target.parameters()).device
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id} - {None}
test = D.t3_test_prompts()
if SMOKE: test = test[:4] + test[60:64] + test[90:94]
def subset(it): return "math" if it["domain"] == "math" else ("short_familiar" if it.get("template") == "familiar" else "short_heldout")
PIDS = {it["id"]: S.chat_ids(tok, it["prompt"], it["domain"]) for it in test}
DRAFT_NAMES = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
drafts = {"original": load_model(S_ID, torch.float16).eval()}
for n in DRAFT_NAMES[1:]:
    drafts[n], _ = DS.merge_adapter(lambda: load_model(S_ID, torch.float16), str(AD / n))
print("loaded drafts:", list(drafts))

# %%
# ---------------- prefix banks (staff banks if present, else generated here with fixed seeds and saved)
def load_staff_bank(key):
    m = D.find_manifest(key)
    if m is None: return None
    recs = D._records(D._read_any(m)); out = {}
    for r in recs:
        pid = r.get("prompt_id", r.get("id")); resp = r.get("response_ids", r.get("tokens", r.get("prefix_ids")))
        if pid in PIDS and resp is not None: out[pid] = list(resp)
    print(f"[bank] {key}: staff file {m} ({len(out)} prompts)"); return out or None

def gen_bank(name, model, cap, seed, spec_draft=None):
    p = BK / f"{name}.pt"
    if p.exists(): return torch.load(p, weights_only=False)
    gen = torch.Generator(device=dev).manual_seed(seed); out = {}
    t0 = time.time()
    if spec_draft is None:
        ids = list(PIDS)
        for i in range(0, len(ids), 12):
            chunk = ids[i:i + 12]
            for pid, r in zip(chunk, S.sample_batch(model, [PIDS[c] for c in chunk], cap, gen, EOS, pad_id=tok.pad_token_id)):
                out[pid] = r
    else:
        for pid in PIDS:
            out[pid], _ = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(spec_draft), PIDS[pid], 4, cap, gen, EOS)
    obj = {"bank": out, "producer": name, "seed": seed, "cap": cap, "sec": time.time() - t0}
    torch.save(obj, p); print(f"[bank] generated {name} in {obj['sec']:.0f}s"); return obj

BANKS = {}
staff = {"target": load_staff_bank("t3_bank_target"), "student_original": load_staff_bank("t3_bank_student"), "spec_original_g4": load_staff_bank("t3_bank_spec")}
BANKS["target"] = {"bank": staff["target"]} if staff["target"] else gen_bank("target", target, 64, 11)
BANKS["student_original"] = {"bank": staff["student_original"]} if staff["student_original"] else gen_bank("student_original", drafts["original"], 64, 12)
BANKS["spec_original_g4"] = {"bank": staff["spec_original_g4"]} if staff["spec_original_g4"] else gen_bank("spec_original_g4", None, 64, 13, spec_draft=drafts["original"])
for n in DRAFT_NAMES[1:]:
    BANKS[f"own_{n}"] = gen_bank(f"own_{n}", drafts[n], 64, 20 + DRAFT_NAMES.index(n))   # frozen rollouts of each trained student
math_ids = [it["id"] for it in test if it["domain"] == "math"]
long_obj = gen_bank("target_long", target, 192, 14)
BANKS["target_long"] = {"bank": {k: v for k, v in long_obj["bank"].items() if k in math_ids}}
print({k: len(v["bank"]) for k, v in BANKS.items()})

# fixed positions per (bank, prompt), drawn once
POS_PATH = BK / "positions.json"
POS = C.load_json(POS_PATH, {})
for bname, b in BANKS.items():
    if bname in POS: continue
    rng = np.random.default_rng([C.SEED, sum(map(ord, bname))])
    lo, hi = (65, 192) if bname == "target_long" else (1, 64)
    POS[bname] = {pid: S.select_positions(len(r), lo, hi, 32, rng) for pid, r in b["bank"].items()}
C.save_json(POS, POS_PATH)

# %%
# ---------------- alignment metrics on common prefixes
def bank_metrics(bname):
    key = f"align|{bname}"
    if store.has(key): return
    rows = []
    for it in test:
        pid = it["id"]
        if pid not in BANKS[bname]["bank"] or not POS[bname].get(pid): continue
        resp, pos = BANKS[bname]["bank"][pid], POS[bname][pid]
        ids = PIDS[pid] + resp
        absp = [len(PIDS[pid]) + t - 1 for t in pos]
        lp = S.seq_dists(target, ids, absp)
        for dn, dm in drafts.items():
            m = S.align_metrics(lp, S.seq_dists(dm, ids, absp))
            for j, t in enumerate(pos):
                rows.append({"bank": bname, "draft": dn, "prompt_id": pid, "subset": subset(it), "position": t,
                             **{k: float(v[j]) for k, v in m.items()}})
    store.put(key, rows)
for b in BANKS: bank_metrics(b)
al = pd.DataFrame([r for b in BANKS for r in store.get(f"align|{b}")])
al["pos_bin"] = pd.cut(al.position, [0, 16, 32, 64, 192], labels=["[1,16]", "[17,32]", "[33,64]", "[65,192]"])
al["method"] = al.draft.str.split("_").str[0]
al.to_csv(OUT / "alignment_per_position.csv", index=False)
METR = ["fkl", "rkl", "tv", "exp_accept", "greedy_agree"]
t1 = al.groupby(["bank", "draft"])[METR].mean().unstack("draft")
display(t1.round(4)); t1.to_csv(OUT / "alignment_by_bank_draft.csv")
t2 = al[al.bank.isin(["target", "student_original", "spec_original_g4"])].groupby(["subset", "draft"])[METR].mean()
display(t2.round(4)); t2.to_csv(OUT / "alignment_by_subset.csv")
t3 = al[al.bank.isin(["target", "target_long"])].groupby(["pos_bin", "draft"], observed=True)[["fkl", "tv", "exp_accept"]].mean().unstack("draft")
display(t3.round(4)); t3.to_csv(OUT / "alignment_by_position.csv")
# training-seed dispersion (method mean ± sd over the two seeds) on the shared banks
disp = al[al.bank.isin(["target", "student_original", "spec_original_g4"]) & (al.draft != "original")].groupby(["bank", "method", "draft"])[["fkl", "tv", "exp_accept"]].mean()
display(disp.groupby(["bank", "method"]).agg(["mean", "std"]).round(4))

# %%
# ---------------- paired comparisons on identical prefixes (bootstrap over prompts)
def paired_prompt(bank, a, b, metric="exp_accept"):
    d = al[al.bank == bank].groupby(["prompt_id", "draft"])[metric].mean().unstack("draft")
    return C.paired_bootstrap(d[a].values, d[b].values, n=2000)
cmp = []
for bank in ["target", "student_original", "spec_original_g4"] + [f"own_{n}" for n in DRAFT_NAMES[1:]]:
    for a, b in [("original", "off_s6304"), ("original", "on_s6304"), ("off_s6304", "on_s6304"), ("off_s6305", "on_s6305")]:
        r = paired_prompt(bank, a, b)
        cmp.append({"bank": bank, "comparison": f"{b} - {a}", "metric": "exp_accept", **r})
cmp = pd.DataFrame(cmp); display(cmp.round(4)); cmp.to_csv(OUT / "alignment_paired_ci.csv", index=False)

# %%
# ---------------- distributional consistency: target bank vs speculative bank (same prompts and sampling settings)
def bank_stats(bname):
    rows = []
    for it in test:
        pid = it["id"]; r = BANKS[bname]["bank"].get(pid)
        if r is None: continue
        ids = PIDS[pid] + r
        with torch.no_grad():
            lp = torch.log_softmax(target(torch.tensor([ids], device=dev)).logits[0, len(PIDS[pid]) - 1:-1].float(), -1)
        nll = -lp.gather(-1, torch.tensor(r, device=dev)[:, None]).squeeze(-1)
        rows.append({"prompt_id": pid, "len": len(r), "eos": bool(r and r[-1] in EOS), "target_nll_per_tok": nll.mean().item(),
                     "first_tok": r[0] if r else -1})
    return pd.DataFrame(rows).set_index("prompt_id")
if not store.has("consistency"):
    a, b = bank_stats("target"), bank_stats("spec_original_g4")
    from scipy.stats import ks_2samp, mannwhitneyu
    res = {}
    for col in ("len", "target_nll_per_tok"):
        res[col] = {"target_mean": a[col].mean(), "spec_mean": b[col].mean(), **C.paired_bootstrap(a[col].values, b.loc[a.index, col].values),
                    "ks_p": ks_2samp(a[col], b[col]).pvalue}
    res["eos_rate"] = {"target": a.eos.mean(), "spec": b.eos.mean()}
    ea = al[(al.draft == "original") & al.bank.isin(["target", "spec_original_g4"])].groupby("bank").exp_accept.mean().to_dict()
    res["original_draft_expected_acceptance_on_bank"] = ea
    store.put("consistency", res)
print(json.dumps(store.get("consistency"), indent=1, default=float))

# %%
# ---------------- aligned prefix-level disagreements (fixed rule: largest TV between off_s6304 and on_s6304 on the target bank, 6 cases)
d = al[(al.bank == "target") & al.draft.isin(["off_s6304", "on_s6304"])].pivot_table(index=["prompt_id", "position"], columns="draft", values="tv")
d["gap"] = (d["off_s6304"] - d["on_s6304"]).abs()
for (pid, t), row in d.sort_values("gap", ascending=False).head(6).iterrows():
    resp = BANKS["target"]["bank"][pid]; ids = PIDS[pid] + resp; ap = len(PIDS[pid]) + t - 1
    print(f"\n[{pid} pos {t}] prefix: ...{tok.decode(resp[max(0, t - 21):t - 1])!r}")
    lp = S.seq_dists(target, ids, [ap])[0]
    print("   target top5:", [(tok.decode([i]), round(float(v), 3)) for v, i in zip(*lp.exp().topk(5))])
    for dn in ("original", "off_s6304", "on_s6304"):
        lq = S.seq_dists(drafts[dn], ids, [ap])[0]
        print(f"   {dn:10s} TV={0.5 * (lp.exp() - lq.exp()).abs().sum().item():.3f} top5:", [(tok.decode([i]), round(float(v), 3)) for v, i in zip(*lq.exp().topk(5))])

# %%
# ---------------- standalone draft (and target) answer quality: temperature 1, caps 512 (math) / 32 (short-form)
def standalone(name, model):
    key = f"acc|{name}"
    if store.has(key): return
    gen = torch.Generator(device=dev).manual_seed(31); rows = []
    for dom, cap, bs in (("math", 512 if not SMOKE else 48, 20), ("short", 32, 30)):
        its = [it for it in test if it["domain"] == dom]
        for i in range(0, len(its), bs):
            chunk = its[i:i + bs]
            outs = S.sample_batch(model, [PIDS[c["id"]] for c in chunk], cap, gen, EOS, pad_id=tok.pad_token_id)
            for it, o in zip(chunk, outs):
                txt = tok.decode(o, skip_special_tokens=True); eos = bool(o and o[-1] in EOS)
                if dom == "math":
                    pred = S.extract_math(txt); ok = pred is not None and pred == S.norm_num(it["answer"])
                    rows.append({"id": it["id"], "subset": "math", "correct": ok, "extractable": pred is not None, "truncated": not eos, "len": len(o)})
                else:
                    rows.append({"id": it["id"], "subset": subset(it), "correct": S.short_correct(txt, it["answer"]), "extractable": True,
                                 "format_compliant": len(txt.split()) <= 3, "truncated": not eos, "len": len(o), "text": txt})
    store.put(key, rows)
for n, m in [("target", target)] + list(drafts.items()):
    standalone(n, m)
acc = pd.DataFrame([dict(r, model=k.split("|")[1]) for k in store.keys() if k.startswith("acc|") for r in store.get(k)])
tab = acc.groupby(["model", "subset"]).agg(acc=("correct", "mean"), extractable=("extractable", "mean"), truncated=("truncated", "mean"),
                                            mean_len=("len", "mean"), n=("correct", "size")).unstack("subset")
display(tab.round(3)); tab.to_csv(OUT / "standalone_accuracy.csv")
print("Standalone accuracy measures the draft as a model; speculative outputs follow the target distribution and are not used to rank drafts.")
