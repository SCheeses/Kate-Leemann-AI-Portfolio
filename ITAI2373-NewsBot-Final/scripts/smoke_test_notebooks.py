"""Execute every notebook's code cells on the synthetic demo corpus.

Purpose: catch broken notebook code without the BBC CSV. Outputs go to a
temporary folder and are NOT saved into the notebooks or data/results.
Run from the project folder:  python scripts/smoke_test_notebooks.py
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
os.environ["NEWSBOT_DEMO"] = "1"
os.environ.setdefault("NEWSBOT_USE_TRANSFORMERS", "0")
plt.show = lambda *a, **k: plt.close("all")


def run(nb_path: Path, out_dir: Path) -> bool:
    os.chdir(ROOT / "notebooks")
    ns = {"display": lambda *a, **k: None, "__name__": "__main__"}
    cells = [c for c in json.loads(nb_path.read_text())["cells"] if c["cell_type"] == "code"]
    for i, cell in enumerate(cells):
        src = "".join(cell["source"])
        if src.lstrip().startswith("#") and all(l.strip().startswith("#") or not l.strip() for l in src.splitlines()):
            continue  # fully commented-out cell (e.g. interactive chat)
        try:
            exec(compile(src, f"{nb_path.name}[cell {i}]", "exec"), ns)
        except Exception:
            print(f"FAILED {nb_path.name} cell {i}:\n{traceback.format_exc()}")
            return False
        if "cfg" in ns and ns.get("RESULTS") != out_dir:  # redirect outputs after setup
            ns["cfg"].results_dir = ns["RESULTS"] = out_dir
            ns["cfg"].processed_dir = ns["cfg"].models_dir = out_dir
    print(f"ok     {nb_path.name} ({len(cells)} code cells)")
    return True


if __name__ == "__main__":
    targets = sorted((ROOT / "notebooks").glob("0*.ipynb"))
    with tempfile.TemporaryDirectory() as tmp:
        results = [run(p, Path(tmp)) for p in targets]
    sys.exit(0 if all(results) else 1)
