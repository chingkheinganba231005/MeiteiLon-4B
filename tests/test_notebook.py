import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks", "meiteilon_4b_gpu.ipynb")


def test_notebook_cells_are_python():
    # every code cell parses once its IPython lines (%cd) are set aside; rehearsal/run_notebook.py runs them for real
    nb = json.load(open(NB, encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) > 5
    for i, src in enumerate(cells):
        compile(re.sub(r"(?m)^(\s*)[%!].*$", r"\1pass", src), f"code cell {i}", "exec")
