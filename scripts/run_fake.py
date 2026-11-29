"""Offline CPU smoke test: executes a notebook with tiny random models (PA4_FAKE=1, PA4_SMOKE=1)."""
import os, sys, time
import nbformat
from nbclient import NotebookClient
nb_path = sys.argv[1]
os.environ.update({"PA4_FAKE": "1", "PA4_SMOKE": "1", "PA4_SKIP_PIP": "1"})
os.environ.setdefault("PA4_RESULTS", "/tmp/pa4_fake_results")
nb = nbformat.read(nb_path, as_version=4)
t0 = time.time()
c = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(os.path.abspath(nb_path))}})
import re
try:
    c.execute()
except Exception as e:
    msg = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
    print("FAILED:\n", msg[-4000:])
    sys.exit(1)
finally:
    nbformat.write(nb, "/tmp/executed_" + os.path.basename(nb_path))
print("OK", nb_path, f"{time.time()-t0:.0f}s")
