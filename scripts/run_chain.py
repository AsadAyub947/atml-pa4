"""Execute a chain of notebooks one after another on one GPU (used by RUN_ALL.ipynb).

python scripts/run_chain.py --name gpu0 --gpu 0 T1_compression T2A_attention_ops ...
Each executed notebook (with all outputs/figures) is saved to <results>/executed/<name>.ipynb. A notebook that finished
successfully gets a .done marker and is skipped on the next launch; a notebook that failed is retried on the next launch
(its own result cache makes the retry resume where it stopped)."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--gpu", default=None)
ap.add_argument("notebooks", nargs="+")
a = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("PA4_RESULTS", ROOT / "results"))
EXE = RES / "executed"
EXE.mkdir(parents=True, exist_ok=True)
STATUS = RES / "run_status.jsonl"
if a.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
os.environ.update({"PA4_CHILD": "1", "PA4_SKIP_PIP": "1", "PA4_SKIP_DATA_SETUP": "1"})


def log(**kw):
    kw.update(chain=a.name, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(STATUS, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw), flush=True)


for nb_name in a.notebooks:
    done = EXE / f"{nb_name}.done"
    if done.exists():
        log(notebook=nb_name, event="skip (already done)")
        continue
    src = ROOT / "notebooks" / f"{nb_name}.ipynb"
    nb = nbformat.read(src, as_version=4)
    log(notebook=nb_name, event="start", cells=len(nb.cells))
    t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False,
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    ok, err = True, None
    try:
        client.execute()
    except Exception as e:  # keep going with the next notebook; record the error
        ok, err = False, re.sub(r"\x1b\[[0-9;]*m", "", str(e))[-3000:]
    finally:
        nbformat.write(nb, EXE / f"{nb_name}.ipynb")
    if ok:
        done.write_text(time.ctime())
    log(notebook=nb_name, event="finished" if ok else "FAILED", minutes=round((time.time() - t0) / 60, 1), error=err)
