# ==== SETUP (identical in every notebook) ====================================================
# 1) Put this code folder in your public GitHub repo and set REPO_URL (or upload the folder and set REPO_DIR).
# 2) Set DATA_REPO_URL to the course data repository (atml-pa4-datasets). The notebook runs
#    `python scripts/setup_data.py --public` (and `--prefix-banks` where needed) inside it.
# 3) Colab: results go to Google Drive (survives disconnects). Kaggle: results go to /kaggle/working/results.
# When launched from RUN_ALL.ipynb all of this is inherited from the launcher (PA4_* environment variables).
REPO_URL = "https://github.com/YOUR_USER/atml-pa4.git"            # <- edit
DATA_REPO_URL = "https://github.com/COURSE_ORG/atml-pa4-datasets.git"  # <- edit (course data repo)
USE_DRIVE = True
SMOKE = False   # True = tiny subsets, ~5-10 min end-to-end sanity run before the real run

import os, sys, subprocess
from pathlib import Path

def sh(cmd):
    print("+", cmd); r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    print(r.stdout[-3000:], r.stderr[-3000:]); return r.returncode

SMOKE = SMOKE or os.environ.get("PA4_SMOKE") == "1"
CHILD = os.environ.get("PA4_CHILD") == "1"          # started by RUN_ALL.ipynb
IN_COLAB = "google.colab" in sys.modules
IN_KAGGLE = Path("/kaggle/working").exists()
ROOT = Path("/kaggle/working") if IN_KAGGLE else Path("/content")
REPO_DIR = os.environ.get("PA4_REPO", str(ROOT / "atml-pa4"))
DATA_DIR = os.environ.get("PA4_DATA", str(ROOT / "atml-pa4-datasets"))
if IN_COLAB and USE_DRIVE and not CHILD:
    from google.colab import drive; drive.mount("/content/drive")

# use a local checkout if the notebook is opened from inside the repo
for cand in [Path.cwd(), Path.cwd().parent]:
    if (cand / "pa4lib").exists():
        REPO_DIR = str(cand); break
if not (Path(REPO_DIR) / "pa4lib").exists():
    sh(f"git clone {REPO_URL} {REPO_DIR}")
if "PA4_RESULTS" in os.environ:
    RESULTS_DIR = os.environ["PA4_RESULTS"]
elif IN_COLAB and USE_DRIVE:
    RESULTS_DIR = "/content/drive/MyDrive/atml-pa4-results"
else:
    RESULTS_DIR = str(Path(REPO_DIR) / "results")
if not Path(DATA_DIR).exists() and "COURSE_ORG" not in DATA_REPO_URL:
    sh(f"git clone {DATA_REPO_URL} {DATA_DIR}")

if os.environ.get("PA4_SKIP_PIP") != "1":
    sh("pip install -q transformers==4.57.1 huggingface_hub==0.36.2 datasets==4.4.1 peft==0.22.0 accelerate scipy pandas matplotlib nbclient")
    sh("pip uninstall -y -q torchao")   # preinstalled torchao 0.10 breaks PEFT's LoRA dispatch; not needed here
os.environ["PA4_DATA"] = DATA_DIR
os.environ["PA4_RESULTS"] = RESULTS_DIR
os.environ["PA4_CACHE"] = str(Path(RESULTS_DIR) / "data_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, REPO_DIR)
RUN_DATA_SETUP = os.environ.get("PA4_SKIP_DATA_SETUP") != "1"
print("REPO_DIR", REPO_DIR, "| DATA_DIR", DATA_DIR, "| RESULTS_DIR", RESULTS_DIR, "| SMOKE", SMOKE, "| child", CHILD)
