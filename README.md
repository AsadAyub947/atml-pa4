# ATML PA4 – efficient LLM inference: compression, attention/KV memory, speculative decoding

Code for EE-5102/CS-6304 Programming Assignment 4. Seven notebooks, one per task part, all backed by the small `pa4lib/` package.
Every notebook:
- starts with the same setup cell (clone, pinned installs, data paths, optional Google Drive results folder);
- caches each finished condition (`results/<task>/store*.json` or `*.jsonl`), so re-running after a disconnect resumes where it stopped;
- writes every displayed number to a machine-readable CSV/JSON under `results/`, and every figure to `results/<task>/figs/`.

## Notebooks and estimated runtime

The estimates are for the full specification (not `SMOKE`), batch 1 where the handout requires it, and include model and data downloads.
They come from per-step cost estimates for these model sizes. The code was not timed on these GPUs. Expect ±30%.

| Notebook | What it does | T4 16 GB | L4 24 GB | A100 40 GB | Peak VRAM |
|---|---|---|---|---|---|
| `T1_compression` | FP16 baseline; calibration sweep (Wanda norms, OWL ratios, AWQ α-search at 2/3/4/8 bits, local errors); P1/P2 at 25/50/75 %; P3 (3 sensitivities × 4 λ chosen on dev); Q1/Q2 at INT8/4/3; Q3 (exact knapsack at the INT4/INT3 byte budgets); 2:4; bootstrap CIs; plots; qualitative cases | **1.5 – 2 h** | ~1 h | ~35 min | ~9 GB |
| `T2A_attention_ops` | dense / tiled online-softmax / SDPA (all backends), L = 256…8192, FP16+FP32, output+gradient error, causality and edge cases, latency and memory | **15 – 25 min** | ~10 min | ~8 min | ~10 GB (dense FP32 at 8k may OOM, which is recorded) |
| `T2B_mqar` | 14 configurations × 3 seeds × 4,500 updates (B1 dense/window, B2 linear/local+dilated, B3 intervention), test-time mask controls, distance×load heatmap, forward-only sweep to T = 8192 | **1 – 1.5 h** | ~50 min | ~40 min | < 3 GB |
| `T2C_kv_cache` | C1 cache validation; 180 prompts × (FP16 + 5 compressed caches at the matched INT4 byte budget); bootstrap; breakdowns; packed encode/decode + decode-step benchmark at B = 1/8, L = 2k/4k | **35 – 50 min** | ~25 min | ~15 min | ~8 GB |
| `T3a_sampler_and_distillation` | χ² Markov test (100k sequences) + negative control; cache/rollback/bonus/EOS/truncation tests; teacher pool; off-policy ×2 seeds; on-policy ×2 seeds; LoRA merge + check | **45 – 60 min** | ~30 min | ~20 min | ~8 GB |
| `T3b_prefix_banks_alignment` | target / student / speculative / own-student / long banks; forward and reverse KL, TV, 1−TV, greedy agreement on identical prefixes; consistency check; standalone accuracy (512-token math cap) | **30 – 45 min** | ~20 min | ~12 min | ~9 GB |
| `T3c_speculative_benchmark` | 120 prompts × 5 drafts × γ∈{2,4} × 2 reps (2,400 speculative runs, each next to a target-only run) + 24-prompt fixed-64 diagnostic, cost model c / v_γ / Ŝ_γ / break-even α, deployment break-even | **2.25 – 2.75 h** | ~1.5 h | ~55 min | ~9 GB |
| **Total** | | **≈ 7 – 9 h** | ≈ 4.5 h | ≈ 3 h | |

`SMOKE=True` in the setup cell runs every notebook end-to-end on tiny subsets in about 5–10 min each on a T4. Use it to check data paths before starting the long runs.

### Running everything: `notebooks/RUN_ALL.ipynb`
One launcher runs all seven notebooks unattended, saves each executed notebook (with outputs and figures) to `results/executed/` and zips the results at the end.
- **Kaggle, "GPU T4 x2" (free, recommended):** two chains run in parallel, one per GPU: `T1 → T2A → T2C → T2B` and `T3a → T3b → T3c`. That is **≈ 4.5–5 h wall-clock**, within Kaggle's 12 h session limit.
  - Turn on Internet and choose *Save Version → Save & Run All (Commit)*; the run continues with the browser closed.
  - Download `pa4_results.zip` from the version's Output tab when it finishes.
- **Colab, one T4:** the seven notebooks run back-to-back (**≈ 7–9 h**) with results on Google Drive. If the session drops, run `RUN_ALL` again: finished notebooks are skipped and the interrupted one resumes from its last cached condition.
- `PA4_ONLY=T1_compression,T2A_attention_ops` (environment variable) restricts the launch to a subset.

On Kaggle the two chains share the 4 CPU cores. The Python-bound decode loops in T3c can therefore be slightly slower than when run alone. State the hardware and concurrency in the report.

## Setup

1. Push this folder to your public GitHub repository and set `REPO_URL` in `notebooks/src/_setup.py`, or edit the setup cell in each notebook.
2. Set `DATA_REPO_URL` to the course `atml-pa4-datasets` repository. The notebooks run `python scripts/setup_data.py --public` (T1) and `--prefix-banks` (T3b) inside it.
3. Colab/Kaggle: *Runtime → GPU*, then run all cells. With `USE_DRIVE=True` results go to `MyDrive/atml-pa4-results`.
4. Pinned versions: `transformers==4.57.1`, `huggingface_hub==0.36.2`, `datasets==4.4.1` (newer `datasets` pulls `huggingface_hub>=1.0`, which `transformers 4.57.1` rejects). See `requirements.txt`.

### Staff manifests (important)
`pa4lib/data.py` first searches `PA4_DATA` for the staff manifests: C4 calibration and dev IDs, WikiText-2 and C4-val windows, HellaSwag IDs, the retrieval JSONL, GSM8K and short-form IDs, the held-out prompts and the prefix banks. It prints either `MANIFEST <path>` or `FALLBACK` for each one.
`FALLBACK` means a deterministic, seeded selection from the public Hugging Face datasets with the same sizes and rules. The fallback retrieval set and short-form set are synthetic stand-ins. **Final results must use the staff manifests.** If auto-discovery picks the wrong file or cannot parse its format, set the path in `MANIFEST_OVERRIDES` at the top of `pa4lib/data.py`. Adjust the record-field aliases there too if needed. The selection actually used is always saved under `results/<task>/selections/`.

## Implementation notes worth stating in the report
- **T1.** Allocation unit: the block. Zeros are matched exactly to P1/P2 (assertion), and Q3 bytes are verified ≤ the Q2 budget (assertion).
  - Packed format: row-major bitstream, FP16 scale + uint8 zero-point per 128-group. AWQ o_proj scales are serialised in FP16 because GQA (v_proj out 256 ≠ o_proj in 1536) prevents folding. These bytes are counted.
  - Not reproduced from AWQ: weight clipping search, the block-output loss, and the W4A16 kernels.
  - All compressed models run dense FP16 kernels, so latency is measured but not expected to drop.
- **T2B.** Distance = query position − key position of the queried pair.
  - The window/dilated masks are dense boolean masks, a correctness implementation rather than a sparse kernel.
  - Default B3 intervention: a learned softmax feature map ("Hedgehog"-style) at the **same** recurrent state size as ELU+1 (+1.8 % parameters). `INTERVENTION="linear+curriculum"` is the alternative.
  - Write your own prediction into `PREDICTION` before the B3 cell; the notebook refuses to continue otherwise.
- **T2C.** Question-aware scores come from captured q_proj outputs, re-rotated with RoPE, against the cached keys. They use masked FP32 softmax and max-pool 7, and are selected per layer and per KV head with int16 indices counted.
  - The scoring path is validated against the real SDPA output (C1).
  - The hybrid keeps 8 sink + 64 recent + top-scored positions in FP16 and stores the rest as CW-K/TW-V INT2 in complete 64-groups.
  - The INT4 layouts re-quantise newly completed 64-token groups during decoding.
- **T3.** One sampler (`speculative_generate`) is used for the Markov χ² test and for the real models.
  - Updates have exactly 256 scored tokens. A response that straddles an update boundary is split, and both segment gradients are taken before the step.
  - Loss scaling is manual and dynamic, with overflowed updates skipped and recorded.
  - On-policy rollouts are generated in small batches by the current checkpoint, and the producing update is recorded per presentation.
  - Merged adapters are used for timing. The unmerged wrapper is timed separately.

## Results in this repository
`results/` holds the machine-readable outputs of the final runs (Kaggle, 2×T4): per-condition and per-example CSV/JSON files, figures (`results/*/figs/`),
the executed notebooks with all outputs (`results/executed/`), the run log (`results/run_status.jsonl`) and the LoRA adapters (`results/t3/adapters/`).
Large intermediate tensors (`*.pt`: prefix banks, teacher pool, KV selections) are not committed; the notebooks regenerate them.
`python scripts/rescore_short_form.py results <data_repo>` writes `results/t3/standalone_accuracy_rescored.csv` (strict format match and lenient answer match).

## Repository layout
```
pa4lib/        common.py data.py models.py compress.py attention.py mqar.py kvcache.py specdec.py distill.py
notebooks/     *.ipynb (generated from notebooks/src/*.py by scripts/build_notebooks.py)
scripts/       build_notebooks.py, run_fake.py (offline CPU smoke test with tiny random Qwen2 models: PA4_FAKE=1)
results/       outputs of the final runs (CSV/JSON/figures/executed notebooks); *.pt intermediates excluded
```

## Attribution
- The Wanda scoring follows Sun et al. (2024) and the AWQ scale search follows Lin et al. (2024) / AutoAWQ's `auto_scale` (re-implemented, not copied).
- The online-softmax recurrence follows FlashAttention (Dao et al. 2022). The speculative sampling algorithm follows Leviathan et al. (2023).
- HellaSwag formatting follows lm-evaluation-harness (`hellaswag` v1.0 preprocessing).
- LoRA uses Hugging Face PEFT.
- Code was written with LLM coding assistance, which the course policy permits. You remain responsible for understanding every line, and the PDF report must be written by you.
