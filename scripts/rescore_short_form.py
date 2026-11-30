"""Re-score the T3b standalone short-form answers from the saved generations (no GPU needed).

strict  = reply equals the reference answer (format compliance, as in T3b)
lenient = reference answer appears in the reply as a whole word/number (case-insensitive), i.e. answer correctness
          irrespective of extra words. Both are reported; neither is used to select anything.
Usage: python scripts/rescore_short_form.py <results_dir>"""
import json, re, sys
from pathlib import Path
import pandas as pd

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
st = json.load(open(res / "t3" / "store_t3b.json"))
data_root = Path(sys.argv[2]) if len(sys.argv) > 2 else None
rows = []
answers = {}
if data_root and (data_root / "data/short_form/short_test.jsonl").exists():
    for l in open(data_root / "data/short_form/short_test.jsonl"):
        r = json.loads(l); answers[r["id"]] = str(r["answer"])
for k, v in st.items():
    if not k.startswith("acc|"):
        continue
    model = k.split("|")[1]
    for r in v:
        if r["subset"] == "math":
            rows.append({"model": model, "subset": "math", "strict": r["correct"], "lenient": r["correct"]})
            continue
        ans = answers.get(r["id"])
        txt = r.get("text", "")
        lenient = bool(ans) and re.search(r"(?<![\w])" + re.escape(ans.strip()) + r"(?![\w])", txt, flags=re.I) is not None
        rows.append({"model": model, "subset": r["subset"], "strict": bool(r["correct"]), "lenient": lenient or bool(r["correct"]),
                     "format_compliant": r.get("format_compliant")})
df = pd.DataFrame(rows)
tab = df.groupby(["model", "subset"])[["strict", "lenient"]].mean().unstack("subset").round(3)
tab.to_csv(res / "t3" / "standalone_accuracy_rescored.csv")
print(tab.to_string())
