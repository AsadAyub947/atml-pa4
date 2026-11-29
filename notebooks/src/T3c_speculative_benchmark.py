# %% [markdown]
# # PA4 – Task 3c: speculative decoding benchmark (original + 4 merged distilled drafts, γ ∈ {2,4}, 2 paired repetitions)
# **Runtime (dominant cost of Task 3):** 120 prompts × 5 drafts × 2 γ × 2 repetitions = 2,400 speculative runs, each with an adjacent
# target-only run, 64-token EOS-aware cap, batch 1 → **T4 ≈ 2.0–2.5 h**, L4 ≈ 1.3 h, A100 ≈ 50 min; plus the 24-prompt fixed-64-token
# diagnostic (≈ 15 min on T4) and isolated cost measurements (≈ 3 min). `SMOKE=True` ≈ 5 min. Results stream to JSONL and resume.
# Requires the adapters from T3a (and, for the expected-vs-measured acceptance comparison, the T3b alignment results).
#
# Order is counterbalanced: for each prompt and repetition the 10 (draft, γ) conditions are visited in a seeded random order, and the
# target-only reference runs immediately before or after its speculative run (alternating). Every round is timed with synchronised timers
# split into draft proposal / target verification / acceptance+residual sampling / cache rollback; prefill and host overhead are separate.

# %%
#INCLUDE _setup.py

# %%
import json, time, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, data as D, specdec as S, distill as DS
from pa4lib.models import load_model, load_tokenizer
C.set_seed(C.SEED)
OUT = C.rdir("t3"); FIG = C.rdir("t3", "figs"); AD = C.rdir("t3", "adapters")
T_ID, S_ID = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
tok = load_tokenizer(T_ID)
target = load_model(T_ID, torch.float16).eval()
dev = next(target.parameters()).device
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id} - {None}
test = D.t3_test_prompts()
if SMOKE: test = test[:3] + test[60:62] + test[90:92]
def subset(it): return "math" if it["domain"] == "math" else ("short_familiar" if it.get("template") == "familiar" else "short_heldout")
PIDS = {it["id"]: S.chat_ids(tok, it["prompt"], it["domain"]) for it in test}
DRAFT_NAMES = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
drafts = {"original": load_model(S_ID, torch.float16).eval()}
for n in DRAFT_NAMES[1:]:
    drafts[n], _ = DS.merge_adapter(lambda: load_model(S_ID, torch.float16), str(AD / n))
GAMMAS = [2, 4]; REPS = 2; CAP = 64
C.save_json({**C.env_record({"target": T_ID, "student": S_ID}), "gammas": GAMMAS, "reps": REPS, "cap": CAP, "n_prompts": len(test)}, OUT / "t3c_config.json")

# %%
# ---------------- isolated draft / target step costs (c and v_gamma), merged vs unmerged adapter wrapper
from peft import PeftModel
COST = OUT / "isolated_costs.json"
if not COST.exists():
    lens = (128, 512, 1024) if not SMOKE else (32, 64)
    cost = {"target": S.isolated_step_costs(target, lens, (1, 3, 5))}
    for n, m in drafts.items():
        cost[n] = S.isolated_step_costs(m, lens, (1,))
    unm = PeftModel.from_pretrained(load_model(S_ID, torch.float16), str(AD / "off_s6304")).eval()
    cost["off_s6304_unmerged"] = S.isolated_step_costs(unm, lens, (1,))
    del unm; C.free_cuda()
    C.save_json(cost, COST)
cost = C.load_json(COST); display(pd.DataFrame(cost).round(2))
L_ref = sorted({int(k.split("_")[0][1:]) for k in cost["target"]})[1]
c_ratio = {n: cost[n][f"L{L_ref}_n1"] / cost["target"][f"L{L_ref}_n1"] for n in DRAFT_NAMES}
v_g = {g: cost["target"][f"L{L_ref}_n{g + 1}"] / cost["target"][f"L{L_ref}_n1"] for g in GAMMAS}
print("c (draft/target single step, L=%d):" % L_ref, {k: round(v, 3) for k, v in c_ratio.items()}, "| v_gamma:", {k: round(v, 3) for k, v in v_g.items()})
print("unmerged-adapter wrapper overhead (single step):", round(cost["off_s6304_unmerged"][f"L{L_ref}_n1"] / cost["off_s6304"][f"L{L_ref}_n1"], 3), "x")

# %%
# ---------------- main EOS-aware benchmark (streams to JSONL; resumes)
RUN_PATH = OUT / "spec_runs.jsonl"
done = set()
if RUN_PATH.exists():
    for l in open(RUN_PATH):
        r = json.loads(l); done.add((r["rep"], r["prompt_id"], r["draft"], r["gamma"], r.get("ignore_eos", False)))

def one(kind, pid, rep, dname, gamma, seed, ignore_eos=False):
    gen = torch.Generator(device=dev).manual_seed(seed)
    T = C.Timer(); C.reset_peak(); C.sync(); t0 = time.perf_counter()
    if kind == "spec":
        out, st = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(drafts[dname]), PIDS[pid], gamma, CAP, gen, EOS, timer=T, ignore_eos=ignore_eos)
    else:
        out, st = S.target_only_generate(S.HFAdapter(target), PIDS[pid], CAP, gen, EOS, timer=T, ignore_eos=ignore_eos)
    C.sync(); wall = time.perf_counter() - t0
    tt = {k: v["sec"] for k, v in T.as_dict().items()}
    st = {k: v for k, v in st.items() if k != "accept_lengths"} | ({"accept_hist": np.bincount(st["accept_lengths"], minlength=gamma + 1).tolist()} if kind == "spec" else {})
    return {"kind": kind, "wall_sec": wall, "times": tt, "host_overhead_sec": wall - sum(tt.values()), **st, **C.peak_mem(),
            "decode_sec": wall - tt.get("prefill", 0.0), "out_len": len(out)}

def bench(prompt_set, reps, ignore_eos=False, tag="main"):
    f = open(RUN_PATH, "a")
    for rep in range(reps):
        for i, it in enumerate(prompt_set):
            pid = it["id"]
            conds = [(d, g) for d in DRAFT_NAMES for g in GAMMAS]
            order = np.random.default_rng([C.SEED, rep, i, int(ignore_eos)]).permutation(len(conds))
            for j, ci in enumerate(order):
                d, g = conds[ci]
                if (rep, pid, d, g, ignore_eos) in done: continue
                seed = int(np.random.default_rng([C.SEED, rep, i, ci, int(ignore_eos)]).integers(2**31))
                first_target = (j + rep) % 2 == 0
                runs = {}
                for kind in (("target", "spec") if first_target else ("spec", "target")):
                    runs[kind] = one(kind, pid, rep, d, g, seed + (kind == "target"), ignore_eos)
                rec = {"tag": tag, "rep": rep, "prompt_id": pid, "subset": subset(it), "draft": d, "gamma": g, "ignore_eos": ignore_eos,
                       "target_first": first_target, "spec": runs["spec"], "target": runs["target"]}
                f.write(json.dumps(rec) + "\n"); f.flush(); done.add((rep, pid, d, g, ignore_eos))
            if i % 10 == 0: print(f"[{tag}] rep {rep} prompt {i}/{len(prompt_set)} done ({time.ctime()})", flush=True)
    f.close()

bench(test, REPS)

# %%
# ---------------- fixed-64-token throughput diagnostic (EOS ignored for timing only), 24 math prompts, 1 repetition
diag_prompts = [it for it in test if it["domain"] == "math"][:24]
bench(diag_prompts, 1, ignore_eos=True, tag="fixed64")

# %%
# ---------------- analysis
R = [json.loads(l) for l in open(RUN_PATH)]
rows = []
for r in R:
    s, t = r["spec"], r["target"]
    rows.append({"tag": r["tag"], "rep": r["rep"], "prompt_id": r["prompt_id"], "subset": r["subset"], "draft": r["draft"], "gamma": r["gamma"],
                 "out_len": s["new_tokens"], "target_out_len": t["new_tokens"], "eos": s["eos"], "truncated": s["truncated"], "target_eos": t["eos"],
                 "accepted": s["accepted"], "examined": s["examined"], "proposed": s["proposed"], "rounds": s["rounds"], "bonus": s["bonus"],
                 "draft_calls": s["draft_calls"], "target_calls": s["target_calls"],
                 "spec_wall": s["wall_sec"], "spec_decode": s["decode_sec"], "spec_prefill": s["times"].get("prefill", 0),
                 "t_draft": s["times"].get("draft", 0), "t_target": s["times"].get("target", 0), "t_accept": s["times"].get("accept", 0),
                 "t_rollback": s["times"].get("rollback", 0), "t_host": s["host_overhead_sec"],
                 "tgt_wall": t["wall_sec"], "tgt_decode": t["decode_sec"], "tgt_prefill": t["times"].get("prefill", 0),
                 "spec_peak_MB": s["peak_allocated_MB"], "tgt_peak_MB": t["peak_allocated_MB"]})
df = pd.DataFrame(rows); df.to_csv(OUT / "spec_runs_flat.csv", index=False)
m = df[df.tag == "main"].copy()
m["spec_tok_s"] = m.out_len / m.spec_wall; m["tgt_tok_s"] = m.target_out_len / m.tgt_wall
m["speedup_wall"] = (m.tgt_wall / m.target_out_len.clip(lower=1)) / (m.spec_wall / m.out_len.clip(lower=1))  # per-token latency ratio
g = m.groupby(["draft", "gamma"])
summ = pd.DataFrame({
    "accepted/examined": g.accepted.sum() / g.examined.sum(), "accepted/proposed": g.accepted.sum() / g.proposed.sum(),
    "mean_accepted_prefix_per_verification": g.accepted.sum() / g.rounds.sum(), "target_passes_per_output_token": g.rounds.sum() / g.out_len.sum(),
    "draft_passes_per_output_token": g.draft_calls.sum() / g.out_len.sum(), "spec_tok_per_s(mean prompt)": g.spec_tok_s.mean(),
    "target_tok_per_s(mean prompt)": g.tgt_tok_s.mean(), "per-prompt speedup (mean)": g.speedup_wall.mean(),
    "ratio of total time per token": (g.tgt_wall.sum() / g.target_out_len.sum()) / (g.spec_wall.sum() / g.out_len.sum()),
    "eos_frac": g.eos.mean(), "trunc_frac": g.truncated.mean(), "spec_peak_MB": g.spec_peak_MB.max(), "target_peak_MB": g.tgt_peak_MB.max(),
    "n_runs": g.size()})
display(summ.round(3)); summ.to_csv(OUT / "spec_summary.csv")
dec = g[["t_draft", "t_target", "t_accept", "t_rollback", "t_host", "spec_prefill"]].sum()
dec = dec.div(g.out_len.sum(), axis=0) * 1000
dec.columns = [c + "_ms_per_tok" for c in dec.columns]; display(dec.round(3)); dec.to_csv(OUT / "spec_time_decomposition.csv")

# %%
# ---------------- paired bootstrap over prompts (repetitions averaged within prompt), training seeds reported separately
ci = []
pp = m.groupby(["prompt_id", "draft", "gamma"]).agg(speedup=("speedup_wall", "mean"), acc=("accepted", "sum"), ex=("examined", "sum")).reset_index()
pp["acc_rate"] = pp.acc / pp.ex.clip(lower=1)
for gm in GAMMAS:
    base = pp[(pp.draft == "original") & (pp.gamma == gm)].set_index("prompt_id")
    for d in DRAFT_NAMES:
        x = pp[(pp.draft == d) & (pp.gamma == gm)].set_index("prompt_id").loc[base.index]
        r1 = C.bootstrap_mean_ci(x.speedup.values)
        ci.append({"gamma": gm, "draft": d, "metric": "speedup (target/spec per-token latency)", **r1})
        if d != "original":
            r2 = C.paired_bootstrap(base.acc_rate.values, x.acc_rate.values); r3 = C.paired_bootstrap(base.speedup.values, x.speedup.values)
            ci.append({"gamma": gm, "draft": d, "metric": "acceptance - original", "mean": r2["diff"], "ci_low": r2["ci_low"], "ci_high": r2["ci_high"]})
            ci.append({"gamma": gm, "draft": d, "metric": "speedup - original", "mean": r3["diff"], "ci_low": r3["ci_low"], "ci_high": r3["ci_high"]})
    for s_ in ("6304", "6305"):
        a = pp[(pp.draft == f"off_s{s_}") & (pp.gamma == gm)].set_index("prompt_id"); b = pp[(pp.draft == f"on_s{s_}") & (pp.gamma == gm)].set_index("prompt_id").loc[a.index]
        r = C.paired_bootstrap(a.acc_rate.values, b.acc_rate.values); r2 = C.paired_bootstrap(a.speedup.values, b.speedup.values)
        ci.append({"gamma": gm, "draft": f"on-off seed {s_}", "metric": "acceptance diff", "mean": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
        ci.append({"gamma": gm, "draft": f"on-off seed {s_}", "metric": "speedup diff", "mean": r2["diff"], "ci_low": r2["ci_low"], "ci_high": r2["ci_high"]})
ci = pd.DataFrame(ci); display(ci.round(4)); ci.to_csv(OUT / "spec_bootstrap.csv", index=False)

# %%
# ---------------- workload / output-length dependence, expected vs measured acceptance, analytical vs measured speedup
w = m.groupby(["subset", "draft", "gamma"]).apply(lambda x: pd.Series({"acc_rate": x.accepted.sum() / max(1, x.examined.sum()),
                                                                       "target_passes_per_tok": x.rounds.sum() / max(1, x.out_len.sum()),
                                                                       "speedup": x.speedup_wall.mean(), "mean_out_len": x.out_len.mean()}))
display(w.unstack("gamma").round(3)); w.to_csv(OUT / "spec_by_subset.csv")
m["len_bin"] = pd.cut(m.out_len, [0, 8, 16, 32, 63, 64], labels=["1-8", "9-16", "17-32", "33-63", "64(cap)"])
lb = m.groupby(["len_bin", "gamma"], observed=True).apply(lambda x: pd.Series({"acc_rate": x.accepted.sum() / max(1, x.examined.sum()), "speedup": x.speedup_wall.mean(), "n": len(x)}))
display(lb.round(3))
al_path = OUT / "alignment_by_bank_draft.csv"
proj = []
for d in DRAFT_NAMES:
    for gm in GAMMAS:
        x = m[(m.draft == d) & (m.gamma == gm)]
        a_hat = x.accepted.sum() / max(1, x.examined.sum())
        S_hat = S.speedup_model(a_hat, gm, c_ratio[d], v_g[gm])
        S_meas = (x.tgt_decode.sum() / x.target_out_len.sum()) / (x.spec_decode.sum() / x.out_len.sum())
        proj.append({"draft": d, "gamma": gm, "alpha_hat(accepted/examined)": a_hat, "c": c_ratio[d], "v_gamma": v_g[gm], "S_hat_model": S_hat,
                     "S_measured_decode": S_meas, "S_measured_wall": x.speedup_wall.mean(), "break_even_alpha": S.break_even_alpha(gm, c_ratio[d], v_g[gm])})
proj = pd.DataFrame(proj)
if al_path.exists():
    al = pd.read_csv(OUT / "alignment_per_position.csv")
    ea = al[al.bank.isin(["teacher", "exact_spec_original_gamma4"]) & (al.position <= 64)].groupby("draft").exp_accept.mean()
    proj["expected_accept_1-TV(common banks)"] = proj.draft.map(ea)
display(proj.round(4)); proj.to_csv(OUT / "spec_cost_model.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for gm, mk in zip(GAMMAS, ("o", "s")):
    q = proj[proj.gamma == gm]
    ax[0].scatter(q.S_hat_model, q.S_measured_decode, marker=mk, label=f"γ={gm}")
    for _, r in q.iterrows(): ax[0].annotate(r.draft, (r.S_hat_model, r.S_measured_decode), fontsize=6)
    if "expected_accept_1-TV(common banks)" in q:
        ax[1].scatter(q["expected_accept_1-TV(common banks)"], q["alpha_hat(accepted/examined)"], marker=mk, label=f"γ={gm}")
lim = [0, max(1.5, proj.S_hat_model.max() * 1.1)]; ax[0].plot(lim, lim, "k:"); ax[0].set_xlabel("model-projected Ŝ_γ"); ax[0].set_ylabel("measured S_γ (decode)"); ax[0].legend()
ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_xlabel("expected one-token acceptance 1−TV (fixed banks)"); ax[1].set_ylabel("empirical accepted/examined"); ax[1].legend()
plt.tight_layout(); plt.savefig(FIG / "speedup_model_vs_measured.png", dpi=150); plt.show()

# %%
# ---------------- fixed-64 diagnostic + deployment break-even including distillation cost
f64 = df[df.tag == "fixed64"]
if len(f64):
    d64 = f64.groupby(["draft", "gamma"]).apply(lambda x: pd.Series({"spec_tok_s": (x.out_len / x.spec_wall).mean(), "tgt_tok_s": (x.target_out_len / x.tgt_wall).mean(),
                                                                       "speedup": ((x.tgt_wall / x.target_out_len) / (x.spec_wall / x.out_len)).mean(),
                                                                       "acc_rate": x.accepted.sum() / max(1, x.examined.sum())}))
    display(d64.round(3)); d64.to_csv(OUT / "spec_fixed64_diagnostic.csv")
dc_path = OUT / "distill_costs.csv"
if dc_path.exists():
    dc = pd.read_csv(dc_path).set_index("run")
    be = []
    for d in DRAFT_NAMES[1:]:
        for gm in GAMMAS:
            x = m[(m.draft == d) & (m.gamma == gm)]; o = m[(m.draft == "original") & (m.gamma == gm)]
            save_vs_target = (x.tgt_wall - x.spec_wall).mean()            # seconds saved per request vs target-only
            save_vs_orig = (o.spec_wall.mean() - x.spec_wall.mean())      # vs speculative decoding with the undistilled draft
            tc = dc.loc[d, "total_cost_s"]
            be.append({"draft": d, "gamma": gm, "train_cost_s": tc, "saving_per_request_vs_target_s": save_vs_target,
                       "saving_per_request_vs_original_draft_s": save_vs_orig,
                       "break_even_requests_vs_original": (tc / save_vs_orig) if save_vs_orig > 0 else None})
    be = pd.DataFrame(be); display(be.round(4)); be.to_csv(OUT / "deployment_break_even.csv", index=False)

# %%
# ---------------- representative matched-prompt continuations (fixed rule: first math, familiar and held-out prompt; rep 0, gamma 4)
for it in [next(x for x in test if subset(x) == s_) for s_ in ("math", "short_familiar", "short_heldout")]:
    print(f"\n=== {it['id']} ({subset(it)}): {it['prompt'][:120]!r}")
    for d in DRAFT_NAMES:
        gen = torch.Generator(device=dev).manual_seed(77)
        out, st = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(drafts[d]), PIDS[it["id"]], 4, CAP, gen, EOS)
        print(f"  {d:10s} acc {st['accepted']}/{st['examined']} rounds {st['rounds']}: {tok.decode(out, skip_special_tokens=True)[:110]!r}")
