# %% [markdown]
# # PA4 – Task 3a: exact speculative sampler validation + off-/on-policy LoRA distillation (0.5B draft ← 1.5B target)
# **Runtime:** T4 ≈ 45–60 min (χ² tests ≈ 3 min, teacher pool ≈ 5 min, 2 off-policy runs ≈ 6 min, 2 on-policy runs ≈ 20–30 min, merging ≈ 1 min)
# · L4 ≈ 30 min · A100 ≈ 20 min · `SMOKE=True` ≈ 5 min. Outputs (adapters, logs, costs) feed notebooks T3b and T3c.
#
# Settings fixed by the handout: forward token-KL(p_T‖q_φ) over the full common vocabulary, 40,000 teacher-scored tokens per method and
# seed (30,000 math + 10,000 short), response caps 192/32, temperature 1, top-p 1, one optimiser update per 256 teacher-scored tokens
# (a response crossing an update boundary is split; both segment gradients are computed before the step), AdamW 3e-4, wd 0.01,
# FP16 frozen backbones, FP32 LoRA (r=8, α=16, dropout 0, q/k/v/o), FP16 autocast with dynamic loss scaling (unscale → normalise → clip 1.0).
# On-policy rollouts are generated in small batches by the current checkpoint; each presentation records the update index that produced it.

# %%
#INCLUDE _setup.py

# %%
import json, time, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, data as D, specdec as S, distill as DS
from pa4lib.models import load_model, load_tokenizer
C.set_seed(C.SEED)
OUT = C.rdir("t3"); FIG = C.rdir("t3", "figs"); AD = C.rdir("t3", "adapters")
store = C.ResultStore(OUT / "store_t3a.json")
T_ID, S_ID = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
tok = load_tokenizer(T_ID); tok_s = load_tokenizer(S_ID)
target = load_model(T_ID, torch.float16).eval()
dev = next(target.parameters()).device
EOS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id} - {None}
math_tr, short_tr = D.t3_train_prompts()
test = D.t3_test_prompts()
POOLS = {"math": math_tr, "short": short_tr}
QUOTA = DS.DCFG["quota"] if not SMOKE else {"math": 600, "short": 200}
C.save_json({**C.env_record({"target": T_ID, "student": S_ID}), "distill_cfg": DS.DCFG, "quota_used": QUOTA, "eos_ids": sorted(EOS)}, OUT / "t3a_config.json")

# %%
# ---------------- tokenizer / chat-template agreement between the two models on a fixed prompt set
chk = []
for it in math_tr[:10] + short_tr[:10] + test[:10]:
    a = S.chat_ids(tok, it["prompt"], it["domain"]); b = S.chat_ids(tok_s, it["prompt"], it["domain"])
    chk.append(a == b)
print("token IDs + chat template identical on", sum(chk), "/", len(chk), "prompts"); assert all(chk)
print("vocab sizes:", target.config.vocab_size, "(target)")
print(tok.decode(S.chat_ids(tok, test[0]["prompt"], test[0]["domain"])))

# %%
# ---------------- sampler correctness 1: three-symbol Markov toy, joint distribution of length-3 sequences, Pearson χ²
P_T = torch.tensor([[0.60, 0.30, 0.10], [0.20, 0.50, 0.30], [0.25, 0.25, 0.50]])
P_D = torch.tensor([[0.30, 0.40, 0.30], [0.50, 0.20, 0.30], [0.10, 0.60, 0.30]])
NTOY = 100_000 if not SMOKE else 20_000
if not store.has("chi2"):
    res = [S.chi2_markov_test(P_T, P_D, g, n=NTOY, seed=C.SEED) for g in (1, 2, 3)]
    res.append(S.chi2_markov_test(P_T, P_D, 2, n=NTOY, seed=C.SEED, residual="p"))
    store.put("chi2", res)
for r in store.get("chi2"):
    print(f"gamma={r['gamma']} residual={r['residual']:8s} chi2={r['chi2']:9.2f} dof={r['dof']} p={r['p_value']:.4g} reject@0.01={r['reject_at_0.01']} "
          f"min expected count={r['min_expected']:.1f}  accepted/examined={r['accepted'] / max(1, r['examined']):.3f}")
tab = pd.DataFrame(store.get("chi2")[1]["table"]).rename(columns={"empirical": "empirical_correct"})
tab["empirical_wrong_residual"] = [x["empirical"] for x in store.get("chi2")[3]["table"]]
display(tab.round(5)); tab.to_csv(OUT / "markov_joint_table.csv", index=False)
assert not store.get("chi2")[1]["reject_at_0.01"] and store.get("chi2")[3]["reject_at_0.01"]

# %%
# ---------------- sampler correctness 2: real-model cache / rollback / bonus / EOS / truncation tests
draft0 = load_model(S_ID, torch.float16).eval()
if not store.has("unit_tests"):
    ut = {}
    p = S.chat_ids(tok, test[0]["prompt"], test[0]["domain"])
    # (a) split-prefill equivalence: full forward vs adapter prefill + incremental feed
    with torch.no_grad():
        full = torch.softmax(target(torch.tensor([p], device=dev)).logits[0].float(), -1)
    A = S.HFAdapter(target); A.reset(p[:-5]); inc = A.feed(p[-6:-4]); inc2 = A.feed(p[-4:])
    ut["split_prefill_max_abs_prob"] = max((inc - full[-6:-4]).abs().max().item(), (inc2 - full[-4:]).abs().max().item())
    # (b) speculative run then compare the target cache state with a fresh prefill of the emitted sequence
    for gamma in (1, 2, 4):
        gen = torch.Generator(device=dev).manual_seed(1)
        tA, dA = S.HFAdapter(target), S.HFAdapter(draft0)
        out, st = S.speculative_generate(tA, dA, p, gamma, 24, gen, EOS)
        seq = p + out
        nxt = tA.feed(seq[tA.len:])[-1]
        with torch.no_grad():
            ref = torch.softmax(target(torch.tensor([seq], device=dev)).logits[0, -1].float(), -1)
        ut[f"rollback_gamma{gamma}_max_abs_prob"] = (nxt - ref).abs().max().item()
        ut[f"rollback_gamma{gamma}_cache_len_ok"] = tA.len == len(seq) and dA.len <= len(seq)
        ut[f"gamma{gamma}_stats"] = {k: v for k, v in st.items() if k != "accept_lengths"}
    # (c) draft == target -> every proposal accepted, bonus every full round
    gen = torch.Generator(device=dev).manual_seed(2)
    out, st = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(target), p, 4, 20, gen, EOS)
    ut["draft_equals_target_acceptance"] = st["accepted"] / max(1, st["examined"])
    ut["draft_equals_target_bonus_rounds"] = st["bonus"]
    # (d) truncation to max_new and one-token rounds (remaining = 1 -> zero proposals)
    for cap in (1, 2, 3, 7):
        gen = torch.Generator(device=dev).manual_seed(3)
        out, st = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(draft0), p, 4, cap, gen, set())
        ut[f"cap{cap}_len_ok"] = len(out) == cap
    # (e) EOS handling: treat a very frequent token as EOS and check generation stops right after it
    gen = torch.Generator(device=dev).manual_seed(4)
    fake_eos = {tok(" the", add_special_tokens=False).input_ids[0], tok(".", add_special_tokens=False).input_ids[0]}
    out, st = S.speculative_generate(S.HFAdapter(target), S.HFAdapter(draft0), p, 4, 64, gen, fake_eos)
    ut["eos_stops_correctly"] = (not st["eos"]) or (out[-1] in fake_eos and not any(t in fake_eos for t in out[:-1]))
    store.put("unit_tests", ut)
print(json.dumps(store.get("unit_tests"), indent=1))

# %%
# ---------------- parameter counts
stu = DS.make_student(load_model(S_ID, torch.float16), C.SEED)
pc = {"target_params": sum(p.numel() for p in target.parameters()), **{f"student_{k}": v for k, v in DS.count_params(stu).items()}}
C.save_json(pc, OUT / "param_counts.json"); print(pc); del stu; C.free_cuda()

# %%
# ---------------- off-policy: frozen teacher-response pool (counted in the off-policy cost), then two seeds
POOL_PATH = OUT / "teacher_pool.pt"
if POOL_PATH.exists():
    pool_obj = torch.load(POOL_PATH, weights_only=False)
else:
    C.reset_peak()
    pools_small = POOLS if not SMOKE else {"math": math_tr[:12], "short": short_tr[:12]}
    pool, sec = DS.teacher_pool(target, tok, pools_small, C.SEED, EOS, batch=16)
    pool_obj = {"pool": pool, "gen_sec": sec, **C.peak_mem(),
                "tokens": {k: sum(len(r["response_ids"]) for r in v.values()) for k, v in pool.items()}}
    torch.save(pool_obj, POOL_PATH)
print("teacher pool generation:", round(pool_obj["gen_sec"], 1), "s", pool_obj["tokens"])
POOLS_RUN = POOLS if not SMOKE else {"math": math_tr[:12], "short": short_tr[:12]}

def run_method(method, seed):
    key = f"{method}_s{seed}"
    if store.has(key): return
    C.set_seed(seed)
    stu = DS.make_student(load_model(S_ID, torch.float16), seed)
    logs = DS.train_distill(method, stu, target, tok, POOLS_RUN, seed, EOS, pool=pool_obj["pool"] if method == "off" else None, quota=QUOTA)
    stu.save_pretrained(AD / key)
    torch.save(logs["presentations"], OUT / f"presentations_{key}.pt")   # source id, rollout seed, response ids, termination, scored tokens
    logs_small = {k: v for k, v in logs.items() if k != "presentations"}
    logs_small["n_presentations"] = len(logs["presentations"])
    logs_small["termination_counts"] = pd.Series([p["termination"] for p in logs["presentations"]]).value_counts().to_dict()
    logs_small["mean_response_len"] = {c: float(np.mean([p["n_scored"] for p in logs["presentations"] if p["category"] == c])) for c in POOLS_RUN}
    if method == "off":
        logs_small["teacher_generation_sec_total_pool"] = pool_obj["gen_sec"]
    store.put(key, logs_small)
    print(f"{key}: {logs['n_updates']} updates ({logs['n_skipped']} skipped), scored {logs['scored_tokens']}, {logs['total_sec']:.0f}s, times {logs['time']}")
    del stu; C.free_cuda()

for seed in (6304, 6305):
    run_method("off", seed)
for seed in (6304, 6305):
    run_method("on", seed)

# %%
# ---------------- merge each adapter into a fresh FP16 backbone; verify merged vs unmerged logits
from peft import PeftModel
probe = [S.chat_ids(tok, it["prompt"], it["domain"]) for it in test[:4]]
for name in ("off_s6304", "off_s6305", "on_s6304", "on_s6305"):
    key = f"merge_{name}"
    if store.has(key): continue
    merged, sec = DS.merge_adapter(lambda: load_model(S_ID, torch.float16), str(AD / name))
    unm = PeftModel.from_pretrained(load_model(S_ID, torch.float16), str(AD / name)).eval()
    errs = []
    with torch.no_grad():
        for p in probe:
            x = torch.tensor([p], device=dev)
            errs.append((merged(x).logits.float() - unm(x).logits.float()).abs().max().item())
    store.put(key, {"merge_sec": sec, "max_abs_logit_diff_merged_vs_unmerged": max(errs)})
    print(key, store.get(key)); del merged, unm; C.free_cuda()

# %%
# ---------------- training curves, token quotas and cost table
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
rows = []
for name in ("off_s6304", "off_s6305", "on_s6304", "on_s6305"):
    lg = store.get(name)
    u = pd.DataFrame(lg["updates"]); u["cum_tokens"] = u.tokens.cumsum()
    ax[0].plot(u.cum_tokens, u.mean_kl.rolling(5, min_periods=1).mean(), label=name)
    ax[1].plot(u.cum_tokens, u.grad_norm, label=name, lw=0.7)
    t = lg["time"]
    off_pool = lg.get("teacher_generation_sec_total_pool", 0.0)
    rows.append({"run": name, "updates": lg["n_updates"], "skipped_updates": lg["n_skipped"], "scored_math": lg["scored_tokens"]["math"],
                 "scored_short": lg["scored_tokens"]["short"], "presentations": lg["n_presentations"],
                 "teacher_generation_s": off_pool, "teacher_scoring_s": t["teacher_scoring"], "student_rollout_s": t["student_rollout"],
                 "student_fwd_bwd_update_s": t["student_fwd_bwd_update"], "merge_s": store.get(f"merge_{name}")["merge_sec"],
                 "loop_wall_s": lg["total_sec"], "total_cost_s": lg["total_sec"] + off_pool + store.get(f"merge_{name}")["merge_sec"],
                 "peak_alloc_MB": lg["peak_allocated_MB"], "mean_resp_len_math": lg["mean_response_len"]["math"],
                 "mean_resp_len_short": lg["mean_response_len"]["short"], "terminations": lg["termination_counts"]})
ax[0].set_xlabel("teacher-scored tokens"); ax[0].set_ylabel("forward KL per token (5-update avg)"); ax[0].legend()
ax[1].set_xlabel("teacher-scored tokens"); ax[1].set_ylabel("grad norm (pre-clip)"); ax[1].set_yscale("log")
plt.tight_layout(); plt.savefig(FIG / "distill_curves.png", dpi=150); plt.show()
cost = pd.DataFrame(rows); display(cost); cost.to_csv(OUT / "distill_costs.csv", index=False)
print("Note: the off-policy teacher pool is generated once (seed 6304) and shared by both off-policy seeds; its full cost is charged to each.")
