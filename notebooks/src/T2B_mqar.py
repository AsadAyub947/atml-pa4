# %% [markdown]
# # PA4 – Task 2 Part B: multi-query associative recall with dense / local / dilated / linear attention
# **Runtime:** 42 training runs (14 configurations × seeds 6304-6306, 4,500 updates each) + evaluation + inference sweep.
# T4 ≈ 1.3–1.8 h · L4 ≈ 50 min · A100 ≈ 30 min · `SMOKE=True` (60 updates, 1 seed) ≈ 5 min. Runs are cached; re-running resumes.
#
# Distances are measured from the **key position of the queried pair** to the query position (both saved per query).
# Near: distance ≤ 63 (the whole pair is inside a W=64 window); far: distance ∈ [128, 250]; mixed: any free slot after the pairs.
# A two-layer W=64 model cannot route information over more than 2(W−1)=126 positions, so far queries are outside its receptive
# field **by construction** — this is an architectural access limit, not a training failure.
# Data: the course's frozen test (9,216) and development (2,304) files and its deterministic training generator
# `make_example('train', K, regime, index)` are used when the data repo is present (index = update × 32 + b; the same stream for every seed).

# %%
#INCLUDE _setup.py

# %%
import json, time, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from pa4lib import common as C, mqar as M
OUT = C.rdir("t2b"); FIG = C.rdir("t2b", "figs"); CK = C.rdir("t2b", "checkpoints")
store = C.ResultStore(OUT / "store.json")
dev = C.device()
SEEDS = [6304, 6305, 6306] if not SMOKE else [6304]
UPDATES = M.TRAIN_CFG["updates"] if not SMOKE else 60
N_TEST = 1024 if not SMOKE else 64
cfg = dict(M.TRAIN_CFG)
if SMOKE:
    cfg["checkpoints"] = (30, 60)
C.save_json({"train_cfg": cfg, "seeds": SEEDS, **C.env_record()}, OUT / "config.json")
torch.backends.cuda.matmul.allow_tf32 = False

# %%
# ---------------- fixed test / dev streams (generated once, invariant-checked, saved with per-query metadata)
from pa4lib import data as D
TEST, DEVS = {}, {}
STAFF_MQAR = D.t2_mqar_staff()
if STAFF_MQAR is not None:
    make_example, test_recs, dev_recs = STAFF_MQAR
    for K in (4, 8, 16):
        for reg in ("near", "far", "mixed"):
            TEST[(K, reg)] = M.records_to_batch([r for r in test_recs if r["K"] == K and r["regime"] == reg][:N_TEST])
            DEVS[(K, reg)] = M.records_to_batch([r for r in dev_recs if r["K"] == K and r["regime"] == reg][:256 if not SMOKE else 32])
            for B_ in (TEST[(K, reg)], DEVS[(K, reg)]):
                for i in range(len(B_["tokens"])):
                    M.check_example({"tokens": B_["tokens"][i].numpy(), "labels": B_["labels"][i].numpy(), "qpos": B_["qpos"][i], "src": B_["src"][i],
                                     "dist": B_["dist"][i], "K": K, "regime": reg})
    DATA_FN = {K: M.staff_data_fn(make_example, K, cfg["batch"]) for K in (4, 8, 16)}
    print("using the course MQAR generator and frozen test/dev files (invariant checks passed)")
else:
    print("FALLBACK: course MQAR files not found - using pa4lib's own generator (same rules)")
    DATA_FN = {K: None for K in (4, 8, 16)}
    for K in (4, 8, 16):
        for reg in ("near", "far", "mixed"):
            p = OUT / f"test_K{K}_{reg}.pt"
            if p.exists():
                TEST[(K, reg)] = torch.load(p, weights_only=False)
            else:
                TEST[(K, reg)] = M.gen_batch(M.stream_rng("test", K, reg), N_TEST, K, reg, check=True)
                torch.save(TEST[(K, reg)], p)
            DEVS[(K, reg)] = M.gen_batch(M.stream_rng("dev", K, reg), 256 if not SMOKE else 32, K, reg, check=True)
print({f"K{K}-{r}": (int(b['dist'].min()), int(b['dist'].max()), int(b['dist'].size)) for (K, r), b in TEST.items()})
# chance baselines
print("label-space chance 1/64 =", 1 / 64, "| random-choice among present values 1/K =", {K: 1 / K for K in (4, 8, 16)})

# %%
# ---------------- run list (B1, B2, B3)
RUNS = []
for K in (4, 8, 16): RUNS.append(("B1", "dense", K, "mixed"))
RUNS.append(("B1", "dense", 16, "near"))
for K in (4, 8, 16): RUNS.append(("B1", "window", K, "near"))
RUNS.append(("B1", "window", 16, "mixed"))
for K in (4, 8, 16): RUNS.append(("B2", "linear", K, "mixed"))
for K in (4, 16): RUNS.append(("B2", "local_dilated", K, "mixed"))
# B3 intervention (choose after inspecting B1/B2; default = learned softmax feature map with the SAME recurrent state size as ELU+1)
INTERVENTION = "hedgehog"        # or "linear+curriculum" (same arch as linear, near->mixed curriculum)
COMPARATOR = ("linear", 16, "mixed")
PREDICTION = os.environ.get("PA4_B3_PREDICTION", "WRITE YOUR OWN PREDICTION HERE BEFORE RUNNING THE B3 CELL")  # RUN_ALL passes it in
RUNS.append(("B3", INTERVENTION, 16, "mixed"))
print(len(RUNS), "configurations x", len(SEEDS), "seeds")

def run_key(stage, arch, K, reg, seed): return f"{stage}|{arch}|K{K}|{reg}|s{seed}"

def do_run(stage, arch, K, reg, seed):
    key = run_key(stage, arch, K, reg, seed)
    if store.has(key):
        return
    real_arch, curriculum = arch, None
    if arch == "linear+curriculum":
        real_arch, curriculum = "linear", {"near_until": 1000, "ramp_until": 2500}
    dsets = {r: DEVS[(K, r)] for r in ("near", "far", "mixed")}
    C.set_seed(seed)
    model, info = M.train_run(real_arch, K, reg, seed, dev, dsets, cfg, curriculum=curriculum, updates=UPDATES, data_fn=DATA_FN[K])
    torch.save(model.state_dict(), CK / f"{key.replace('|', '_')}.pt")
    tests = {}
    for (tK, tr), b in TEST.items():
        e = M.evaluate(model, b, dev)
        tests[f"K{tK}|{tr}"] = {k: v for k, v in e.items() if k != "correct"}
        np.save(OUT / f"pred_{key.replace('|', '_')}_K{tK}_{tr}.npy", e["correct"])
    controls = {}
    if real_arch == "dense":
        for ov in (("window", 64), ("topk", 64)):
            model.set_test_override(ov)
            controls[f"{ov[0]}{ov[1]}"] = {f"K{K}|{tr}": {k: v for k, v in M.evaluate(model, TEST[(K, tr)], dev).items() if k != "correct"}
                                           for tr in ("near", "far", "mixed")}
        model.set_test_override(None)
    store.put(key, {"stage": stage, "arch": arch, "K": K, "regime": reg, "seed": seed, **info, "test": tests, "controls": controls,
                    "curriculum": curriculum})
    print(f"  done {key}: test acc same-K near/far/mixed = " +
          ", ".join(f"{r}={tests[f'K{K}|{r}']['acc']:.3f}" for r in ("near", "far", "mixed")) + f"  [{info['train_sec']:.0f}s]")

# %%
# ---------------- B1 + B2 training
for stage, arch, K, reg in RUNS:
    if stage == "B3": continue
    for s in SEEDS:
        do_run(stage, arch, K, reg, s)

# %%
# ---------------- B3 intervention (state your prediction first)
assert not PREDICTION.startswith("WRITE") or SMOKE, "write your prediction in PREDICTION before running B3"
C.save_json({"intervention": INTERVENTION, "comparator": COMPARATOR, "prediction": PREDICTION, "time": time.ctime(),
             "params_intervention": M.n_params(M.TinyLM("linear" if INTERVENTION == "linear+curriculum" else INTERVENTION)),
             "params_comparator": M.n_params(M.TinyLM(COMPARATOR[0])),
             "state_intervention": M.theoretical_costs("linear" if INTERVENTION == "linear+curriculum" else INTERVENTION),
             "state_comparator": M.theoretical_costs(COMPARATOR[0]),
             "dev_selection_rule": "none: fixed design and final (4,500-update) checkpoint; dev accuracies are logged only"}, OUT / "b3_preregistration.json")
pp = C.load_json(OUT / "b3_preregistration.json")
print(f"param ratio intervention/comparator = {pp['params_intervention'] / pp['params_comparator']:.4f} (must be within 5%)")
assert abs(pp["params_intervention"] / pp["params_comparator"] - 1) <= 0.05
print("state elems/layer: intervention", pp["state_intervention"]["decode_state_elems_per_layer"], "comparator", pp["state_comparator"]["decode_state_elems_per_layer"])
for s in SEEDS:
    do_run("B3", INTERVENTION, 16, "mixed", s)

# %%
# ---------------- tables: accuracy by regime (same K as training) mean ± sd over seeds
rows = []
for k in store.keys():
    r = store.get(k)
    for reg in ("near", "far", "mixed"):
        t = r["test"][f"K{r['K']}|{reg}"]
        rows.append({"stage": r["stage"], "arch": r["arch"], "train_K": r["K"], "train_regime": r["regime"], "seed": r["seed"], "test_regime": reg,
                     "acc": t["acc"], "loss": t["loss"], **{f"bin{b}": v[0] for b, v in t["by_bin"].items()}, "train_sec": r["train_sec"], "params": r["params"]})
df = pd.DataFrame(rows); df.to_csv(OUT / "mqar_results_long.csv", index=False)
summ = df.groupby(["stage", "arch", "train_K", "train_regime", "test_regime"]).acc.agg(["mean", "std", "count"]).unstack("test_regime")
display(summ.round(3)); summ.to_csv(OUT / "mqar_summary.csv")
bins = df.groupby(["arch", "train_K", "train_regime", "test_regime"])[[c for c in df.columns if c.startswith("bin")]].mean()
display(bins.round(3))

# %%
# ---------------- learning curves
fig, ax = plt.subplots(1, 2, figsize=(15, 4))
for (stage, arch, K, reg) in RUNS:
    for s in SEEDS[:1]:
        k = run_key(stage, arch, K, reg, s)
        if not store.has(k): continue
        r = store.get(k)
        c = pd.DataFrame(r["curve"])
        ax[0].plot(c.step, c.loss, label=f"{arch} K{K} {reg}", lw=0.8)
        ev = r["dev_evals"]; steps = sorted(int(x) for x in ev)
        ax[1].plot(steps, [ev[str(st) if str(st) in ev else st][reg]["acc"] for st in steps], marker="o", label=f"{arch} K{K} {reg}")
ax[0].set_yscale("log"); ax[0].set_xlabel("update"); ax[0].set_title("train loss (seed 6304)"); ax[1].set_xlabel("update"); ax[1].set_title("dev accuracy, training regime")
ax[1].legend(fontsize=6, ncol=2); plt.tight_layout(); plt.savefig(FIG / "learning_curves.png", dpi=150); plt.show()

# %%
# ---------------- distance-by-load heatmap: each trained model evaluated on mixed test sets of every K
models = [(a, K, r) for (_, a, K, r) in RUNS]
binnames = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
fig, axes = plt.subplots(1, len(models), figsize=(2.2 * len(models), 3.2), sharey=True)
for ax, (a, K, r) in zip(np.atleast_1d(axes), models):
    mat = np.full((3, 4), np.nan)
    for i, tK in enumerate((4, 8, 16)):
        vals = [store.get(k)["test"][f"K{tK}|mixed"]["by_bin"] for k in store.keys()
                if store.get(k)["arch"] == a and store.get(k)["K"] == K and store.get(k)["regime"] == r]
        for j, b in enumerate(binnames):
            v = [x[b][0] for x in vals if x[b][0] is not None]
            mat[i, j] = np.mean(v) if v else np.nan
    ax.imshow(mat, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(binnames, rotation=60, fontsize=6); ax.set_yticks(range(3)); ax.set_yticklabels(["K=4", "K=8", "K=16"])
    ax.set_title(f"{a}\ntrain K={K} {r}", fontsize=7)
    for i in range(3):
        for j in range(4):
            if not np.isnan(mat[i, j]): ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
plt.tight_layout(); plt.savefig(FIG / "distance_by_load_heatmap.png", dpi=150); plt.show()

# %%
# ---------------- train-vs-test mask controls (dense trained, W=64 / top-64 imposed at test only) vs trained window
rows = []
for k in store.keys():
    r = store.get(k)
    if r["controls"]:
        for ov, d in r["controls"].items():
            for kk, e in d.items():
                rows.append({"model": f"dense K{r['K']} {r['regime']}", "test_mask": ov, "set": kk, "seed": r["seed"], "acc": e["acc"]})
    if r["arch"] in ("window", "dense"):
        for reg in ("near", "far", "mixed"):
            rows.append({"model": f"{r['arch']} K{r['K']} {r['regime']}", "test_mask": "as trained", "set": f"K{r['K']}|{reg}", "seed": r["seed"],
                         "acc": r["test"][f"K{r['K']}|{reg}"]["acc"]})
ctrl = pd.DataFrame(rows)
display(ctrl.groupby(["model", "test_mask", "set"]).acc.agg(["mean", "std"]).unstack("set").round(3))
ctrl.to_csv(OUT / "mask_controls.csv", index=False)

# %%
# ---------------- B3 vs comparator (paired over seeds and over identical test queries)
cmp_rows = []
for s in SEEDS:
    a = store.get(run_key("B2", *COMPARATOR, s)); b = store.get(run_key("B3", INTERVENTION, 16, "mixed", s))
    if a is None or b is None: continue
    for reg in ("near", "far", "mixed"):
        ca = np.load(OUT / f"pred_{run_key('B2', *COMPARATOR, s).replace('|', '_')}_K16_{reg}.npy").ravel()
        cb = np.load(OUT / f"pred_{run_key('B3', INTERVENTION, 16, 'mixed', s).replace('|', '_')}_K16_{reg}.npy").ravel()
        bt = C.paired_bootstrap(ca, cb, n=2000)
        cmp_rows.append({"seed": s, "test": reg, "comparator_acc": ca.mean(), "intervention_acc": cb.mean(), "diff": bt["diff"], "ci_low": bt["ci_low"], "ci_high": bt["ci_high"]})
display(pd.DataFrame(cmp_rows).round(4)); pd.DataFrame(cmp_rows).to_csv(OUT / "b3_vs_comparator.csv", index=False)

# %%
# ---------------- resources: theoretical pair counts / state bytes at T=256 and a forward-only inference sweep
theo = pd.DataFrame([{"arch": a, **M.theoretical_costs(a)} for a in M.ARCH]); display(theo); theo.to_csv(OUT / "theoretical_costs.csv", index=False)
SW_T = [256, 1024, 4096, 8192] if not SMOKE else [256, 512]
SB = 4
rows = []
for arch, impl in [("dense", None), ("window", None), ("local_dilated", None), ("linear", "cumsum"), ("linear", "chunked"), ("hedgehog", "chunked")]:
    m = M.TinyLM(arch).to(dev).eval()
    if impl: m.set_linear_impl(impl)
    for T in SW_T:
        x = torch.randint(0, 256, (SB, T), generator=torch.Generator().manual_seed(6304)).to(dev)
        try:
            C.reset_peak()
            with torch.no_grad():
                t = C.time_fn(lambda: m(x), reps=10 if not SMOKE else 2, warmup=2)
            rows.append({"arch": arch, "impl": impl or "dense-bool-mask SDPA", "T": T, "B": SB, "fwd_ms": t["mean"], "fwd_std": t["std"], **C.peak_mem()})
        except torch.cuda.OutOfMemoryError:
            rows.append({"arch": arch, "impl": impl, "T": T, "B": SB, "error": "OOM"})
        C.free_cuda()
sweep = pd.DataFrame(rows); display(sweep); sweep.to_csv(OUT / "inference_sweep.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for (a, i), g in sweep.dropna(subset=["fwd_ms"]).groupby(["arch", "impl"]):
    ax[0].plot(g["T"], g.fwd_ms, marker="o", label=f"{a} ({i})")
    if g.peak_allocated_MB.notna().any(): ax[1].plot(g["T"], g.peak_allocated_MB, marker="o", label=f"{a} ({i})")
for a_, t in zip(ax, ("forward latency (ms), B=4", "peak allocated (MB)")):
    a_.set_xscale("log", base=2); a_.set_yscale("log"); a_.set_xlabel("T"); a_.set_title(t); a_.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "inference_sweep.png", dpi=150); plt.show()
print("Note: window/dilated models here use explicit dense boolean masks (O(T^2) memory) - a correctness implementation, not a sparse kernel;"
      " 'cumsum' linear attention materialises a B*H*T*f*dv prefix tensor, 'chunked' carries the recurrent state instead.")
