"""Task 3: off-policy / on-policy forward-KL distillation of Qwen2.5-0.5B-Instruct (LoRA) towards Qwen2.5-1.5B-Instruct."""
from __future__ import annotations

import time

import numpy as np
import torch

from .common import peak_mem, reset_peak, sync
from .specdec import chat_ids, sample_batch


def _disable_torchao_dispatch():
    """Kaggle/Colab images ship an old torchao (0.10) that recent PEFT rejects with an ImportError while creating LoRA layers.
    torchao is not used here (plain FP16 nn.Linear backbones), so its dispatcher is switched off."""
    try:
        import peft.import_utils as iu
        import peft.tuners.lora.torchao as lt

        iu.is_torchao_available = lambda: False
        lt.is_torchao_available = lambda: False
        try:
            import peft.utils.quantization_utils as qu

            qu.is_torchao_available = lambda: False
        except Exception:
            pass
    except Exception as e:  # pragma: no cover
        print("torchao guard not applied:", e)


_disable_torchao_dispatch()

DCFG = dict(quota={"math": 30_000, "short": 10_000}, caps={"math": 192, "short": 32}, temperature=1.0, tokens_per_update=256,
            lr=3e-4, wd=0.01, clip=1.0, lora_r=8, lora_alpha=16, lora_dropout=0.0, targets=["q_proj", "k_proj", "v_proj", "o_proj"])


class Schedule:
    """Fixed seeded round-robin permutation within each quota category; the category of the next presentation is the one
    with the largest remaining fraction of its token quota (deterministic interleaving). Prompts are reused after exhaustion."""

    def __init__(self, pools: dict, seed: int, quota=DCFG["quota"]):
        self.pools, self.quota = pools, dict(quota)
        rng = np.random.default_rng(seed)
        self.perm = {k: rng.permutation(len(v)).tolist() for k, v in pools.items()}
        self.ptr = {k: 0 for k in pools}
        self.used = {k: 0 for k in pools}

    def done(self):
        return all(self.used[k] >= self.quota[k] for k in self.pools)

    def next_category(self):
        rem = {k: (self.quota[k] - self.used[k]) / self.quota[k] for k in self.pools if self.used[k] < self.quota[k]}
        return max(rem, key=rem.get) if rem else None

    def next_prompt(self, cat):
        i = self.perm[cat][self.ptr[cat] % len(self.perm[cat])]
        self.ptr[cat] += 1
        return self.pools[cat][i]

    def remaining(self, cat):
        return self.quota[cat] - self.used[cat]


def make_student(base_model, seed):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    cfg = LoraConfig(r=DCFG["lora_r"], lora_alpha=DCFG["lora_alpha"], lora_dropout=DCFG["lora_dropout"], target_modules=DCFG["targets"],
                     bias="none", task_type="CAUSAL_LM")
    m = get_peft_model(base_model, cfg)
    for n, p in m.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()  # FP32 adapters; frozen FP16 backbone
    return m


def count_params(m):
    tot = sum(p.numel() for p in m.parameters())
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {"total": tot, "trainable": tr}


@torch.no_grad()
def teacher_pool(teacher, tok, pools: dict, seed: int, eos_ids, batch=16, log=print):
    """Frozen teacher-response collection: one temperature-1 response per training prompt (caps 192 math / 32 short)."""
    gen = torch.Generator(device=next(teacher.parameters()).device).manual_seed(seed)
    out = {}
    sync()
    t0 = time.perf_counter()
    for cat, items in pools.items():
        cap = DCFG["caps"][cat]
        res = []
        for i in range(0, len(items), batch):
            chunk = items[i:i + batch]
            pids = [chat_ids(tok, it["prompt"], cat) for it in chunk]
            gens = sample_batch(teacher, pids, cap, gen, eos_ids, pad_id=tok.pad_token_id)
            for it, p, r in zip(chunk, pids, gens):
                res.append({"source_id": it["id"], "prompt_ids": p, "response_ids": r, "rollout_seed": seed,
                            "termination": "eos" if (r and r[-1] in eos_ids) else "cap"})
        out[cat] = {r["source_id"]: r for r in res}
        log(f"  teacher pool {cat}: {len(res)} responses, {sum(len(r['response_ids']) for r in res)} tokens")
    sync()
    return out, time.perf_counter() - t0


def kl_token_losses(student, teacher, prompt_ids, resp_ids, dev, autocast=True):
    """Per-token forward KL(p_T || q_phi) over the full common vocabulary at every response position."""
    ids = torch.tensor([prompt_ids + resp_ids], device=dev)
    P = len(prompt_ids)
    n = len(resp_ids)
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        lt = teacher(ids).logits[0, P - 1:P - 1 + n].float()
        lpt = torch.log_softmax(lt, -1)
    sync()
    t_score = time.perf_counter() - t0
    with torch.autocast("cuda", dtype=torch.float16, enabled=autocast and ids.is_cuda):
        ls = student(ids).logits[0, P - 1:P - 1 + n]
    lps = torch.log_softmax(ls.float(), -1)
    kl = (lpt.exp() * (lpt - lps)).sum(-1)
    return kl, t_score


def train_distill(method, student, teacher, tok, pools, seed, eos_ids, pool=None, log=print, rollout_batch=None, max_updates=None, quota=None):
    """method in {'off','on'}. Returns log dict. Exactly `tokens_per_update` teacher-scored tokens per optimizer update
    (a response that straddles an update boundary contributes its first part to the current update and the rest to the next)."""
    dev = next(teacher.parameters()).device
    cfg = DCFG
    sched = Schedule(pools, seed, quota or cfg["quota"])
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    use_scale = dev.type == "cuda"
    S = 2.0 ** 16 if use_scale else 1.0          # dynamic loss scale (FP16 autocast)
    good = 0
    gen = torch.Generator(device=dev).manual_seed(seed)
    rollout_batch = rollout_batch or {"math": 4, "short": 8}
    TPU = cfg["tokens_per_update"]
    logs = {"presentations": [], "updates": [], "time": {"teacher_scoring": 0.0, "student_rollout": 0.0, "student_fwd_bwd_update": 0.0}}
    buf = {k: [] for k in pools}
    acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    st = {"tokens": 0, "loss": 0.0, "bad": False, "upd": 0}
    student.train()
    reset_peak()
    t_start = time.perf_counter()

    def do_step():
        nonlocal S, good
        if st["bad"]:
            skipped, gn = True, float("nan")
            S = max(1.0, S / 2)
        else:
            for p, a_ in zip(params, acc):
                p.grad = (a_ / st["tokens"]).to(p.dtype)      # KL normalised by supervised tokens in this update
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
            opt.step()
            skipped = False
            good += 1
            if use_scale and good % 2000 == 0:
                S *= 2
        opt.zero_grad(set_to_none=True)
        logs["updates"].append({"update": st["upd"], "tokens": st["tokens"], "mean_kl": st["loss"] / st["tokens"], "grad_norm": gn,
                                "skipped_overflow": skipped, "lr": cfg["lr"], "loss_scale": S})
        st["upd"] += 1
        st["tokens"], st["loss"], st["bad"] = 0, 0.0, False
        for a_ in acc:
            a_.zero_()

    while not sched.done():
        if max_updates is not None and st["upd"] >= max_updates:
            break
        cat = sched.next_category()
        cap = cfg["caps"][cat]
        if method == "off":
            it = sched.next_prompt(cat)
            r = pool[cat][it["id"]]
            prompt_ids, resp, rseed, term, producer = r["prompt_ids"], r["response_ids"], r["rollout_seed"], r["termination"], "teacher"
        else:
            if not buf[cat]:
                its = [sched.next_prompt(cat) for _ in range(rollout_batch[cat])]
                pids = [chat_ids(tok, x["prompt"], cat) for x in its]
                student.eval()
                sync()
                t0 = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    gens = sample_batch(student, pids, cap, gen, eos_ids, pad_id=tok.pad_token_id)
                sync()
                logs["time"]["student_rollout"] += time.perf_counter() - t0
                student.train()
                buf[cat] = [(x, p, g_, st["upd"]) for x, p, g_ in zip(its, pids, gens)]
            it, prompt_ids, resp, producer = buf[cat].pop(0)
            rseed, term = seed, ("eos" if resp and resp[-1] in eos_ids else "cap")
        if not resp:
            continue
        rem = sched.remaining(cat)
        truncated_quota = len(resp) > rem
        resp = resp[:rem]
        kl, t_score = kl_token_losses(student, teacher, prompt_ids, resp, dev)
        logs["time"]["teacher_scoring"] += t_score
        sync()
        t0 = time.perf_counter()
        n = len(resp)
        # split this response at update boundaries; all segment gradients are taken before any optimizer step
        bounds, s0, room = [], 0, TPU - st["tokens"]
        while s0 < n:
            take = min(n - s0, room)
            bounds.append((s0, s0 + take))
            s0 += take
            room = TPU
        segs = []
        for j, (a, b) in enumerate(bounds):
            part = kl[a:b].sum()
            (part * S).backward(retain_graph=j < len(bounds) - 1)
            g_ = [(p.grad.float() / S) if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in params]
            finite = all(torch.isfinite(x).all() for x in g_)
            segs.append((b - a, g_, part.item(), finite))
            for p in params:
                p.grad = None
        for take, g_, lsum, finite in segs:
            for a_, x in zip(acc, g_):
                a_.add_(x)
            st["tokens"] += take
            st["loss"] += lsum
            st["bad"] |= not finite
            if st["tokens"] >= TPU:
                do_step()
        sync()
        logs["time"]["student_fwd_bwd_update"] += time.perf_counter() - t0
        sched.used[cat] += n
        logs["presentations"].append({"source_id": it["id"], "category": cat, "rollout_seed": rseed,
                                      "producer_update": producer if method == "on" else "teacher",
                                      "response_ids": resp, "n_scored": n, "termination": "quota" if truncated_quota else term,
                                      "mean_kl": kl.mean().item()})
    if st["tokens"] > 0:
        do_step()  # short final update
    logs["total_sec"] = time.perf_counter() - t_start
    logs["scored_tokens"] = dict(sched.used)
    logs["n_updates"] = st["upd"]
    logs["n_skipped"] = sum(u["skipped_overflow"] for u in logs["updates"])
    logs.update(peak_mem())
    student.eval()
    return logs


def merge_adapter(base_loader, adapter_dir, dtype=torch.float16):
    """Load a fresh FP16 backbone, attach the saved adapter and merge it. Returns (merged_model, seconds)."""
    from peft import PeftModel

    t0 = time.perf_counter()
    base = base_loader()
    pm = PeftModel.from_pretrained(base, adapter_dir)
    merged = pm.merge_and_unload()
    merged = merged.to(dtype)
    sync()
    return merged.eval(), time.perf_counter() - t0
