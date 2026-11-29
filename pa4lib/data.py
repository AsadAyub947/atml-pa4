"""Data adapters.

Every loader first looks for the staff-supplied manifest produced by
`python scripts/setup_data.py --public / --prefix-banks` inside PA4_DATA (default ./atml-pa4-datasets).
If it cannot find/parse one it builds a deterministic seeded FALLBACK selection from the public
Hugging Face datasets and says so loudly. The selection actually used is always saved under
results/<task>/selections/ so it can be reported. If a loader prints FALLBACK but you do have the
staff manifest, set the matching entry in MANIFEST_OVERRIDES to its path.
"""
from __future__ import annotations

import glob
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

from .common import CACHE_ROOT, DATA_ROOT, SEED, load_jsonl, save_json
from .models import FAKE


def _fake_text(rng, n_sent=40):
    return " ".join(rng.choice(_FILLER_TOPICS) for _ in range(n_sent))

# Point these at the staff files if auto-discovery fails, e.g. {"t1_calib": "/content/atml-pa4-datasets/manifests/c4_calib.json"}
MANIFEST_OVERRIDES: dict[str, str] = {}

_PATTERNS = {
    "t1_calib": ["**/*c4*calib*", "**/*calib*c4*", "**/*calibration*"],
    "t1_dev": ["**/*c4*dev*", "**/*dev*c4*", "**/*development*"],
    "t1_wikitext": ["**/*wikitext*test*", "**/*wikitext*"],
    "t1_c4val": ["**/*c4*val*", "**/*val*c4*"],
    "t1_hellaswag": ["**/*hellaswag*"],
    "t2_mqar_gen": ["**/*mqar*.py"],
    "t2_retrieval": ["**/*retrieval*.jsonl", "**/*kv*.jsonl", "**/*needle*.jsonl"],
    "t3_gsm8k_train": ["**/*gsm8k*train*"],
    "t3_short_train": ["**/*short*train*.jsonl", "**/*extraction*train*.jsonl", "**/*instruction*train*.jsonl"],
    "t3_test": ["**/*spec*test*", "**/*heldout*", "**/*test_prompts*", "**/*t3*test*"],
    "t3_bank_target": ["**/*bank*target*", "**/*target*bank*"],
    "t3_bank_student": ["**/*bank*student*", "**/*student*bank*", "**/*bank*draft*"],
    "t3_bank_spec": ["**/*bank*spec*", "**/*spec*bank*"],
}


def find_manifest(key: str) -> Path | None:
    if key in MANIFEST_OVERRIDES:
        p = Path(MANIFEST_OVERRIDES[key])
        return p if p.exists() else None
    if not DATA_ROOT.exists():
        return None
    for pat in _PATTERNS.get(key, []):
        hits = sorted(h for h in glob.glob(str(DATA_ROOT / pat), recursive=True) if Path(h).is_file())
        if hits:
            return Path(hits[0])
    return None


def _read_any(path: Path):
    s = path.suffix.lower()
    if s in (".pt", ".pth"):
        return torch.load(path, map_location="cpu")
    if s == ".npy":
        return np.load(path, allow_pickle=True)
    if s == ".jsonl":
        return load_jsonl(path)
    if s == ".json":
        with open(path) as f:
            return json.load(f)
    if s in (".txt", ".csv"):
        return [l.strip() for l in open(path) if l.strip()]
    raise ValueError(f"unknown manifest format {path}")


def _records(obj):
    """Normalise a manifest into a list of records."""
    if isinstance(obj, dict):
        for k in ("records", "items", "windows", "sequences", "examples", "data", "ids"):
            if k in obj:
                return obj[k]
        return [obj]
    return list(obj)


def _say(kind, src):
    tag = "MANIFEST" if src != "FALLBACK" else "FALLBACK (seeded public selection - replace with staff manifest for final results)"
    print(f"[data] {kind}: {tag} {src if src != 'FALLBACK' else ''}", flush=True)


# ============================================================================ Task 1
def _c4_docs(split="train", shard=0):
    from datasets import load_dataset

    if split == "train":
        f = f"en/c4-train.{shard:05d}-of-01024.json.gz"
    else:
        f = f"en/c4-validation.{shard:05d}-of-00008.json.gz"
    return load_dataset("allenai/c4", data_files={split: f}, split=split)


def t1_calibration(tok, which="calib", n=None, seqlen=512, out_dir=None):
    """Returns {'input_ids': LongTensor[n, seqlen], 'ids': [...], 'source': ...}."""
    n = n or (128 if which == "calib" else 32)
    cache = CACHE_ROOT / f"t1_{which}_{n}x{seqlen}.pt"
    if cache.exists():
        d = torch.load(cache)
        _say(f"T1 {which}", d["source"])
        return d
    key = "t1_calib" if which == "calib" else "t1_dev"
    m = find_manifest(key)
    if FAKE:
        rng = random.Random(SEED + (which == "dev"))
        rows = [tok(_fake_text(rng, 200), return_tensors="pt").input_ids[0][:seqlen] for _ in range(n)]
        return {"input_ids": torch.stack(rows), "ids": [{"doc_id": i, "start": 0} for i in range(n)], "source": "FAKE"}
    if m is not None:
        recs = _records(_read_any(m))
        ids, rows = [], []
        docs = None
        for r in recs[:n]:
            if isinstance(r, dict) and ("input_ids" in r or "tokens" in r):
                t = torch.tensor(r.get("input_ids", r.get("tokens")))[:seqlen]
                ids.append(r.get("id", r.get("doc_id", len(ids))))
            elif isinstance(r, dict) and "text" in r:
                t = tok(r["text"], return_tensors="pt").input_ids[0]
                st = int(r.get("start", 0))
                t = t[st:st + seqlen]
                ids.append(r.get("id", r.get("doc_id", len(ids))))
            else:  # doc index (+ optional start)
                docs = docs or _c4_docs("train")
                di = int(r["doc_id"] if isinstance(r, dict) else r)
                st = int(r.get("start", 0)) if isinstance(r, dict) else 0
                t = tok(docs[di]["text"], return_tensors="pt").input_ids[0][st:st + seqlen]
                ids.append({"doc_id": di, "start": st})
            assert len(t) == seqlen, f"manifest window shorter than {seqlen}"
            rows.append(t)
        d = {"input_ids": torch.stack(rows), "ids": ids, "source": str(m)}
    else:
        docs = _c4_docs("train")
        rng = random.Random(SEED + (0 if which == "calib" else 1))
        exclude = set()
        if which == "dev":  # keep dev disjoint from calibration
            c = t1_calibration(tok, "calib", 128, seqlen)
            exclude = {x["doc_id"] for x in c["ids"]}
        rows, ids = [], []
        while len(rows) < n:
            di = rng.randrange(len(docs))
            if di in exclude:
                continue
            t = tok(docs[di]["text"], return_tensors="pt").input_ids[0]
            if len(t) <= seqlen:
                continue
            st = rng.randrange(len(t) - seqlen)
            rows.append(t[st:st + seqlen])
            ids.append({"doc_id": di, "start": st})
            exclude.add(di)
        d = {"input_ids": torch.stack(rows), "ids": ids, "source": "FALLBACK",
             "fallback_rule": f"allenai/c4 en train shard 0, random.Random({SEED + (0 if which == 'calib' else 1)}), docs >512 tokens, random start"}
    torch.save(d, cache)
    if out_dir:
        save_json({"ids": d["ids"], "source": d["source"], "seqlen": seqlen}, Path(out_dir) / f"t1_{which}_ids.json")
    _say(f"T1 {which}", d["source"])
    return d


def _wikitext_docs():
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    docs, cur = [], []
    for line in ds["text"]:
        if re.match(r"^ = [^=].* = \n$", line):  # level-1 heading starts a new article
            if cur:
                docs.append("".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        docs.append("".join(cur))
    return [d for d in docs if d.strip()]


def t1_eval_windows(tok, suite="wikitext2", scored_tokens=50_000, win=512, out_dir=None):
    """List of windows [{'id':..., 'input_ids': LongTensor}] ; each window scores len-1 tokens (first token excluded)."""
    cache = CACHE_ROOT / f"t1_eval_{suite}_{scored_tokens}_{win}.pt"
    if cache.exists():
        d = torch.load(cache)
        _say(f"T1 eval {suite}", d["source"])
        return d
    m = find_manifest("t1_wikitext" if suite == "wikitext2" else "t1_c4val")
    windows = []
    if FAKE:
        rng = random.Random(SEED + (suite == "c4val") + 5)
        total = 0
        while total < scored_tokens:
            w = tok(_fake_text(rng, 150), return_tensors="pt").input_ids[0][:win]
            w = w[:scored_tokens - total + 1]
            windows.append({"id": len(windows), "input_ids": w})
            total += len(w) - 1
        return {"windows": windows, "source": "FAKE", "scored_tokens": total}
    if m is not None and m.suffix in (".pt", ".json", ".jsonl", ".npy"):
        recs = _records(_read_any(m))
        docs = None
        for i, r in enumerate(recs):
            if isinstance(r, dict) and ("input_ids" in r or "tokens" in r):
                t = torch.tensor(r.get("input_ids", r.get("tokens")))
            elif isinstance(r, dict) and "text" in r:
                t = tok(r["text"], return_tensors="pt").input_ids[0][int(r.get("start", 0)):int(r.get("start", 0)) + win]
            else:
                if docs is None:
                    docs = _wikitext_docs() if suite == "wikitext2" else _c4_docs("validation")
                di = int(r["doc_id"]) if isinstance(r, dict) else int(r)
                st = int(r.get("start", 0)) if isinstance(r, dict) else 0
                en = int(r.get("end", st + win)) if isinstance(r, dict) else st + win
                text = docs[di] if suite == "wikitext2" else docs[di]["text"]
                t = tok(text, return_tensors="pt").input_ids[0][st:en]
            windows.append({"id": r.get("id", i) if isinstance(r, dict) else i, "input_ids": t})
        src = str(m)
    else:
        if suite == "wikitext2":
            texts = _wikitext_docs()
        else:
            ds = _c4_docs("validation")
            order = list(range(len(ds)))
            random.Random(SEED).shuffle(order)
            texts = (ds[i]["text"] for i in order)
        total = 0
        for di, text in enumerate(texts):
            ids = tok(text, return_tensors="pt").input_ids[0]
            for st in range(0, len(ids), win):
                w = ids[st:st + win]
                if len(w) < 2:
                    continue
                need = scored_tokens - total
                if len(w) - 1 > need:
                    w = w[:need + 1]
                windows.append({"id": {"doc": di, "start": st}, "input_ids": w})
                total += len(w) - 1
                if total >= scored_tokens:
                    break
            if total >= scored_tokens:
                break
        src = "FALLBACK"
    d = {"windows": windows, "source": src, "scored_tokens": int(sum(len(w["input_ids"]) - 1 for w in windows))}
    torch.save(d, cache)
    if out_dir:
        save_json({"ids": [w["id"] for w in windows], "source": src, "scored_tokens": d["scored_tokens"]},
                  Path(out_dir) / f"t1_eval_{suite}_ids.json")
    _say(f"T1 eval {suite}", src)
    return d


def _hs_preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def _load_hellaswag_val():
    from datasets import load_dataset

    errs = []
    for args, kw in ((("Rowan/hellaswag",), {"split": "validation"}),
                     (("parquet",), {"data_files": "hf://datasets/Rowan/hellaswag@refs/convert/parquet/default/validation/*.parquet", "split": "train"}),
                     (("hellaswag",), {"split": "validation"})):
        try:
            return load_dataset(*args, **kw)
        except Exception as e:  # datasets>=4 refuses script-based repos; fall back to the Hub's parquet conversion
            errs.append(f"{args}: {str(e)[:120]}")
    raise RuntimeError("could not load HellaSwag validation:\n" + "\n".join(errs))


def t1_hellaswag(n=2000, out_dir=None):
    """lm-evaluation-harness `hellaswag` formatting (task v1.0): query=preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize())."""
    if FAKE:
        rng = random.Random(SEED)
        return [{"ind": i, "row": i, "query": _fake_text(rng, 2), "choices": [_fake_text(rng, 1) for _ in range(4)], "label": rng.randrange(4)}
                for i in range(n)]
    ds = _load_hellaswag_val()
    m = find_manifest("t1_hellaswag")
    if m is not None:
        recs = _records(_read_any(m))
        ids = [int(r["ind"] if isinstance(r, dict) and "ind" in r else (r["id"] if isinstance(r, dict) else r)) for r in recs][:n]
        by_ind = {int(x): i for i, x in enumerate(ds["ind"])}
        rows = [by_ind[i] if i in by_ind else i for i in ids]
        src = str(m)
    else:
        rows = sorted(random.Random(SEED).sample(range(len(ds)), n))
        src = "FALLBACK"
    out = []
    for r in rows:
        ex = ds[int(r)]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"ind": int(ex["ind"]), "row": int(r), "query": _hs_preprocess(ex["activity_label"] + ": " + ctx),
                    "choices": [_hs_preprocess(e) for e in ex["endings"]], "label": int(ex["label"])})
    if out_dir:
        save_json({"inds": [o["ind"] for o in out], "source": src, "format": "lm-eval-harness hellaswag v1.0; continuation=' '+choice"},
                  Path(out_dir) / "t1_hellaswag_ids.json")
    _say("T1 HellaSwag", src)
    return out


# ============================================================================ Task 2C retrieval prompts
_FIELD_ALIASES = {
    "context": ["context", "document", "haystack", "prefix", "passage"],
    "question": ["question", "query", "final_question"],
    "answer": ["answer", "target_code", "code", "gold", "target"],
    "prompt": ["prompt", "input", "text", "messages"],
    "evidence": ["evidence_span", "evidence", "gold_span", "evidence_char_span"],
    "length": ["context_tokens", "length", "ctx_len", "target_length", "approx_tokens"],
    "position": ["position", "evidence_position", "location", "depth"],
    "distractors": ["distractors", "n_distractors", "num_distractors"],
}


def _pick(r, name, default=None):
    for k in _FIELD_ALIASES[name]:
        if k in r:
            return r[k]
    return default


def t2_retrieval_prompts(out_dir=None):
    """Canonical record: id, context, question, answer, evidence=(char_start, char_end) within context, length, position, distractors."""
    m = find_manifest("t2_retrieval")
    if m is not None:
        recs = load_jsonl(m)
        out = []
        for i, r in enumerate(recs):
            ctx, q = _pick(r, "context"), _pick(r, "question")
            if ctx is None and _pick(r, "prompt") is not None:
                p = _pick(r, "prompt")
                if isinstance(p, list):  # chat messages
                    p = p[-1]["content"]
                # split off the explicit final question (last paragraph)
                cut = p.rstrip().rfind("\n")
                ctx, q = p[:cut], p[cut + 1:]
            ev = _pick(r, "evidence")
            if isinstance(ev, dict):
                ev = (ev.get("start", ev.get("char_start")), ev.get("end", ev.get("char_end")))
            out.append({"id": r.get("id", i), "context": ctx, "question": q, "answer": str(_pick(r, "answer")),
                        "evidence": tuple(ev) if ev is not None else None, "length": _pick(r, "length"),
                        "position": _pick(r, "position"), "distractors": _pick(r, "distractors"), "raw_keys": list(r.keys())})
        src = str(m)
    else:
        out = synth_retrieval_prompts()
        src = "FALLBACK"
    if out_dir:
        save_json({"ids": [o["id"] for o in out], "source": src}, Path(out_dir) / "t2c_prompt_ids.json")
    _say("T2C retrieval prompts", src)
    return out


_FILLER_TOPICS = [
    "The committee reviewed the quarterly maintenance schedule for the regional water treatment facility and noted minor delays.",
    "Local historians describe how the old railway station was converted into a community library during the late twentieth century.",
    "A survey of migratory birds recorded unusually high numbers of herons along the river delta this spring.",
    "The bakery on the corner introduced a rye loaf that uses a slow overnight fermentation process.",
    "Engineers tested a new composite material for bridge decks under repeated freeze and thaw cycles.",
    "The city orchestra announced a programme of chamber works by lesser known composers of the baroque era.",
    "Volunteers planted several hundred native shrubs to stabilise the eroding hillside near the school.",
    "A software team migrated its billing service to a message queue to reduce latency during peak hours.",
    "The museum's textile collection includes woven tapestries that were restored with natural dyes.",
    "Farmers in the valley rotated barley and clover to improve soil nitrogen without synthetic fertiliser.",
    "Researchers compared reading habits among commuters who use trains, buses and bicycles.",
    "The harbour authority dredged the northern channel so that larger ferries could dock at low tide.",
]


def synth_retrieval_prompts(lengths=(2048, 4096), positions=("start", "middle", "end"), distractors=(0, 2, 8), per_cell=10,
                            seed=SEED, tok=None, chars_per_token=4.2):
    """Seeded stand-in with the same 2x3x3x10 factorial structure (ONLY for smoke tests / if the staff JSONL is missing)."""
    rng = random.Random(seed)
    out = []
    for L in lengths:
        for pos in positions:
            for nd in distractors:
                for c in range(per_cell):
                    entity = f"vault {rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
                    code = f"{rng.randint(10000, 99999)}"
                    ev = f"Record: the access code for {entity} is {code}."
                    dis = []
                    for _ in range(nd):
                        ent2 = f"vault {rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
                        while ent2 == entity:
                            ent2 = f"vault {rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(10, 99)}"
                        dis.append(f"Record: the access code for {ent2} is {rng.randint(10000, 99999)}.")
                    n_chars = int(L * chars_per_token)
                    sents = []
                    while sum(len(s) + 1 for s in sents) < n_chars:
                        sents.append(rng.choice(_FILLER_TOPICS))
                    for d in dis:
                        sents.insert(rng.randrange(len(sents)), d)
                    k = {"start": int(0.05 * len(sents)), "middle": len(sents) // 2, "end": int(0.95 * len(sents))}[pos]
                    sents.insert(k, ev)
                    ctx = " ".join(sents)
                    st = ctx.index(ev)
                    out.append({"id": f"synth-{L}-{pos}-{nd}-{c}", "context": ctx,
                                "question": f"Question: What is the five-digit access code for {entity}? Answer with the code only.",
                                "answer": code, "evidence": (st, st + len(ev)), "length": L, "position": pos, "distractors": nd})
    return out


# ============================================================================ Task 3
SHORT_TEMPLATES = {
    # family -> (template, answer_fn); familiar families used for training, held-out families only for evaluation
    "date_iso": ("Convert the date '{d} {mon} {y}' to ISO format (YYYY-MM-DD). Reply with the date only.", lambda v: f"{v['y']}-{v['m']:02d}-{v['d']:02d}"),
    "field_email": ("From the record 'name={name}; email={email}; city={city}', extract the email. Reply with the value only.", lambda v: v["email"]),
    "quantity_sum": ("An order lists {a} apples and {b} pears. How many fruits in total? Reply with a number only.", lambda v: str(v["a"] + v["b"])),
    "field_city": ("Record: {name} | {city} | {email}. Which city is listed? Answer in one word.", lambda v: v["city"]),
    "json_field": ("Return only the value of key \"id\" in this JSON: {{\"id\": {a}{b}, \"name\": \"{name}\"}}", lambda v: f"{v['a']}{v['b']}"),
    "upper_name": ("Write the name '{name}' in uppercase letters only.", lambda v: v["name"].upper()),
    # held-out families
    "date_us": ("Rewrite {y}-{m:02d}-{d:02d} as MM/DD/YYYY. Output only the date.", lambda v: f"{v['m']:02d}/{v['d']:02d}/{v['y']}"),
    "kv_lookup": ("Given the pairs color:{city}, owner:{name}, count:{a}, what is the owner? One word.", lambda v: v["name"]),
    "quantity_diff": ("A tank held {b} litres and {a} litres were drained. How many litres remain? Number only.", lambda v: str(v["b"] - v["a"])),
}
FAMILIAR = ["date_iso", "field_email", "quantity_sum", "field_city", "json_field", "upper_name"]
HELDOUT = ["date_us", "kv_lookup", "quantity_diff"]
_MON = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_NAMES = ["Amina", "Bilal", "Chen", "Dara", "Elif", "Farah", "Goran", "Hana", "Ivan", "Jia", "Kofi", "Lena", "Musa", "Nora"]
_CITIES = ["Lahore", "Oslo", "Lima", "Quito", "Accra", "Hanoi", "Porto", "Tunis", "Perth", "Cork"]


def _short_example(fam, rng, uid):
    v = {"d": rng.randint(1, 28), "m": rng.randint(1, 12), "y": rng.randint(1990, 2030), "name": rng.choice(_NAMES),
         "city": rng.choice(_CITIES), "a": rng.randint(2, 40), "b": rng.randint(41, 99)}
    v["mon"] = _MON[v["m"] - 1]
    v["email"] = f"{v['name'].lower()}{rng.randint(1, 99)}@example.org"
    t, f = SHORT_TEMPLATES[fam]
    return {"id": uid, "family": fam, "prompt": t.format(**v), "answer": f(v), "domain": "short"}


def t3_train_prompts():
    """500 GSM8K train + 300 short-form training prompts."""
    if FAKE:
        rng = random.Random(SEED)
        mp = [_fake_math(rng, f"gsm-train-{i}") for i in range(500)]
        return mp, [_short_example(FAMILIAR[i % len(FAMILIAR)], rng, f"short-train-{i}") for i in range(300)]
    from datasets import load_dataset

    m = find_manifest("t3_gsm8k_train")
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    if m is not None:
        recs = _records(_read_any(m))
        idx = [int(r["id"] if isinstance(r, dict) else r) for r in recs][:500]
        _say("T3 GSM8K train", str(m))
    else:
        idx = sorted(random.Random(SEED).sample(range(len(gsm)), 500))
        _say("T3 GSM8K train", "FALLBACK")
    math_p = [{"id": f"gsm-train-{i}", "prompt": gsm[i]["question"], "answer": gsm[i]["answer"].split("####")[-1].strip(), "domain": "math"} for i in idx]
    m2 = find_manifest("t3_short_train")
    if m2 is not None:
        short = []
        for i, r in enumerate(load_jsonl(m2)[:300]):
            short.append({"id": r.get("id", f"short-train-{i}"), "prompt": r.get("prompt", r.get("instruction", r.get("question"))),
                          "answer": str(r.get("answer", r.get("output", ""))), "family": r.get("family", r.get("template", "unknown")), "domain": "short"})
        _say("T3 short-form train", str(m2))
    else:
        rng = random.Random(SEED)
        short = [_short_example(FAMILIAR[i % len(FAMILIAR)], rng, f"short-train-{i}") for i in range(300)]
        _say("T3 short-form train", "FALLBACK")
    return math_p, short


def t3_test_prompts():
    """60 GSM8K test + 60 short-form (30 familiar-template, 30 held-out-template)."""
    if FAKE:
        rng = random.Random(SEED + 9)
        out = [dict(_fake_math(rng, f"gsm-test-{i}"), template=None) for i in range(60)]
        out += [dict(_short_example(FAMILIAR[i % len(FAMILIAR)], rng, f"short-test-fam-{i}"), template="familiar") for i in range(30)]
        out += [dict(_short_example(HELDOUT[i % len(HELDOUT)], rng, f"short-test-held-{i}"), template="heldout") for i in range(30)]
        return out
    from datasets import load_dataset

    m = find_manifest("t3_test")
    if m is not None and m.suffix == ".jsonl":
        out = []
        for i, r in enumerate(load_jsonl(m)):
            dom = r.get("domain", r.get("category", "math" if "gsm" in str(r.get("id", "")).lower() else "short"))
            fam = r.get("split", r.get("template_split", r.get("family_type", "")))
            out.append({"id": r.get("id", i), "prompt": r.get("prompt", r.get("question")), "answer": str(r.get("answer", "")),
                        "domain": "math" if "math" in str(dom).lower() or "gsm" in str(dom).lower() else "short",
                        "template": "heldout" if "held" in str(fam).lower() or "shift" in str(fam).lower() or "unused" in str(fam).lower() else ("familiar" if dom != "math" else None),
                        "family": r.get("family")})
        _say("T3 test prompts", str(m))
        return out
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    idx = sorted(random.Random(SEED + 7).sample(range(len(gsm)), 60))
    out = [{"id": f"gsm-test-{i}", "prompt": gsm[i]["question"], "answer": gsm[i]["answer"].split("####")[-1].strip(), "domain": "math", "template": None} for i in idx]
    rng = random.Random(SEED + 8)
    for i in range(30):
        e = _short_example(FAMILIAR[i % len(FAMILIAR)], rng, f"short-test-fam-{i}")
        e["template"] = "familiar"
        out.append(e)
    for i in range(30):
        e = _short_example(HELDOUT[i % len(HELDOUT)], rng, f"short-test-held-{i}")
        e["template"] = "heldout"
        out.append(e)
    _say("T3 test prompts", "FALLBACK")
    return out


def _fake_math(rng, uid):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    return {"id": uid, "prompt": f"Sam has {a} marbles and buys {b} more. How many marbles does Sam have now?", "answer": str(a + b), "domain": "math"}
