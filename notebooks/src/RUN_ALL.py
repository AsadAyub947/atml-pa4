# %% [markdown]
# # PA4 – run everything unattended (one launcher for all seven notebooks)
#
# **Kaggle (recommended, free "GPU T4 x2"):** the launcher runs two chains in parallel, one per GPU
# `GPU0: T1 → T2A → T2C → T2B` (≈ 4.5 h) and `GPU1: T3a → T3b → T3c` (≈ 4–4.5 h) → **≈ 4.5–5 h wall-clock**, inside Kaggle's 12 h limit.
# Use *Settings → Accelerator: GPU T4 x2*, *Internet: on*, then **Save Version → Save & Run All (Commit)**: it runs in the background
# with the browser closed. Download `pa4_results.zip` from the version's Output tab afterwards.
#
# **Colab (one T4):** all seven notebooks run back-to-back on one GPU → **≈ 7–9 h**. Results go to Google Drive. If Colab disconnects
# (free sessions often stop after a few hours), just run this notebook again: finished notebooks are skipped and the interrupted
# notebook resumes from its last cached condition, so no finished work is repeated.
#
# Each executed notebook (with all outputs and figures) is saved to `results/executed/`. Progress is printed every few minutes below.

# %%
#INCLUDE _setup.py

# %%
# ---- Task 2B, step B3: write YOUR OWN prediction for the intervention (one or two sentences) before the run.
# The handout requires the prediction to be stated before evaluation; it is saved with a timestamp in results/t2b/b3_preregistration.json.
B3_PREDICTION = "WRITE YOUR OWN PREDICTION HERE"
os.environ["PA4_B3_PREDICTION"] = B3_PREDICTION

# ---- resume from an earlier Kaggle run: attach that version's output via "Add Input -> Your Work / Notebook output".
# Finished notebooks (.done markers) are skipped and partly finished ones resume from their caches.
import glob, shutil
if IN_KAGGLE and not (Path(RESULTS_DIR) / "run_status.jsonl").exists():
    prev_dirs = sorted(glob.glob("/kaggle/input/**/atml-pa4/results", recursive=True))
    prev_zips = sorted(glob.glob("/kaggle/input/**/pa4_results.zip", recursive=True))
    if prev_dirs:
        shutil.copytree(prev_dirs[0], RESULTS_DIR, dirs_exist_ok=True); print("restored previous results from", prev_dirs[0])
    elif prev_zips:
        sh(f"cd {Path(RESULTS_DIR).parent} && unzip -o -q {prev_zips[0]}"); print("restored previous results from", prev_zips[0])
    else:
        print("no previous results attached - starting fresh")
done_now = sorted(p.stem for p in (Path(RESULTS_DIR) / "executed").glob("*.done")) if (Path(RESULTS_DIR) / "executed").exists() else []
print("already finished (will be skipped):", done_now)

# %%
import json, time, subprocess, torch
from pathlib import Path
N_GPU = torch.cuda.device_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
N_CH = int(os.environ.get("PA4_FORCE_CHAINS", 0)) or N_GPU   # testing hook
G = (lambda i: i if N_GPU else None)
if N_CH >= 2:
    CHAINS = {"gpu0": (G(0), ["T1_compression", "T1b_q3_projection_level", "T2A_attention_ops", "T2C_kv_cache", "T2B_mqar"]),
              "gpu1": (G(1), ["T3a_sampler_and_distillation", "T3b_prefix_banks_alignment", "T3c_speculative_benchmark"])}
else:
    # single GPU: shortest notebooks first so problems surface early; T3b/T3c come after T3a (they need its adapters)
    CHAINS = {"gpu0": (0 if N_GPU else None, ["T2A_attention_ops", "T3a_sampler_and_distillation", "T1_compression", "T1b_q3_projection_level", "T2C_kv_cache",
                                              "T3b_prefix_banks_alignment", "T2B_mqar", "T3c_speculative_benchmark"])}
ONLY = os.environ.get("PA4_ONLY")          # e.g. "T2A_attention_ops,T3a_sampler_and_distillation" to run a subset
if ONLY:
    keep = ONLY.split(",")
    CHAINS = {k: (g, [n for n in nbs if n in keep]) for k, (g, nbs) in CHAINS.items()}
print(json.dumps({k: v[1] for k, v in CHAINS.items()}, indent=1))

# staff data preparation once, before the chains start (children skip it)
if Path(DATA_DIR).exists() and (Path(DATA_DIR) / "scripts" / "setup_data.py").exists():
    sh(f"cd {DATA_DIR} && python scripts/setup_data.py --public")
    if N_GPU: sh(f"cd {DATA_DIR} && python scripts/setup_data.py --prefix-banks")
else:
    print("WARNING: course data repo not found at", DATA_DIR, "- loaders will use FALLBACK selections (fine for SMOKE, not for final results)")

# %%
# launch the chains and wait (this cell blocks until everything has finished, which keeps the session alive)
LOGS = Path(RESULTS_DIR) / "logs"; LOGS.mkdir(parents=True, exist_ok=True)
procs = {}
for name, (gpu, nbs) in CHAINS.items():
    if not nbs: continue
    cmd = [sys.executable, str(Path(REPO_DIR) / "scripts" / "run_chain.py"), "--name", name] + (["--gpu", str(gpu)] if gpu is not None else []) + nbs
    procs[name] = subprocess.Popen(cmd, stdout=open(LOGS / f"{name}.log", "a"), stderr=subprocess.STDOUT, env=os.environ.copy())
    print("started", name, "pid", procs[name].pid)
    time.sleep(20)   # stagger model downloads
t0 = time.time()
STATUS = Path(RESULTS_DIR) / "run_status.jsonl"
n_seen = sum(1 for _ in open(STATUS)) if STATUS.exists() else 0
while True:
    alive = {n: p.poll() is None for n, p in procs.items()}
    lines = [json.loads(l) for l in open(STATUS)] if STATUS.exists() else []
    print(f"\n[{time.strftime('%H:%M:%S')}] elapsed {(time.time() - t0) / 60:.0f} min | running: {[n for n, a in alive.items() if a]}")
    for name in procs:
        mine = [l for l in lines if l["chain"] == name]
        if mine: print(f"  {name}: {mine[-1]['notebook']} -> {mine[-1]['event']}" + (f" ({mine[-1].get('minutes')} min)" if 'minutes' in mine[-1] else ""))
    for l in lines[n_seen:]:   # show every failure as soon as it happens
        if l["event"] == "FAILED":
            print(f"\n!!! {l['notebook']} FAILED - last part of the error:\n{(l.get('error') or '')[-1500:]}\n")
    n_seen = len(lines)
    if not any(alive.values()): break
    time.sleep(300 if not SMOKE else 30)
print("\nall chains finished in", round((time.time() - t0) / 60), "min")

# %%
# summary + archive of results (adapters, CSV/JSON, figures, executed notebooks; data cache excluded)
lines = [json.loads(l) for l in open(STATUS)]
import pandas as pd
st = pd.DataFrame([l for l in lines if l["event"] in ("finished", "FAILED")]).drop_duplicates("notebook", keep="last")
display(st[["chain", "notebook", "event", "minutes", "time"]])
for _, r in st[st.event == "FAILED"].iterrows():
    print(f"\n=== {r.notebook} FAILED ===\n{r.error}\n(open results/executed/{r.notebook}.ipynb to see the failing cell; fix, then re-run this launcher)")
out_zip = (Path("/kaggle/working") if IN_KAGGLE else Path(RESULTS_DIR).parent) / "pa4_results.zip"
sh(f"cd {Path(RESULTS_DIR).parent} && zip -qr {out_zip} {Path(RESULTS_DIR).name} -x '*/data_cache/*' '*/checkpoints/*'")
print("archive:", out_zip)
