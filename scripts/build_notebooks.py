"""Convert notebooks/src/*.py (cells separated by '# %%' / '# %% [markdown]') into .ipynb files."""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "src"
OUT = ROOT / "notebooks"


def build(path: Path):
    text = path.read_text()
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, "\n".join(cur).strip("\n")))
            kind = "md" if "[markdown]" in line else "code"
            cur = []
        else:
            cur.append(line)
    if kind is not None:
        cells.append((kind, "\n".join(cur).strip("\n")))
    nb = nbf.v4.new_notebook()
    for k, src in cells:
        if k == "md":
            src = "\n".join(l[2:] if l.startswith("# ") else (l[1:] if l.startswith("#") else l) for l in src.splitlines())
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            if src.strip().startswith("#INCLUDE "):
                src = (SRC / src.strip().split()[1]).read_text().strip("\n")
            nb.cells.append(nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["accelerator"] = "GPU"
    out = OUT / (path.stem + ".ipynb")
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    for p in sorted(p for p in SRC.glob("*.py") if not p.name.startswith("_")) if len(sys.argv) == 1 else [Path(a) for a in sys.argv[1:]]:
        build(p)
