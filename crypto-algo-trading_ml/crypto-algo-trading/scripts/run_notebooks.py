#!/usr/bin/env python
"""Execute notebooks and store the outputs inside the .ipynb files.

    python scripts/run_notebooks.py                      # all notebooks, in order
    python scripts/run_notebooks.py notebooks/01_eda.ipynb
    python scripts/run_notebooks.py --engine jupyter     # force `jupyter nbconvert --execute`
    python scripts/run_notebooks.py --engine builtin     # force the built-in executor

Engines
-------
jupyter  : uses nbconvert (the normal route; used automatically when nbconvert + ipykernel are installed)
builtin  : tiny executor (stdlib + matplotlib only) for machines/sandboxes without Jupyter. It runs the code cells
           in one shared namespace, captures stdout, the value of the last expression (text + HTML for DataFrames)
           and every matplotlib figure (PNG), and writes standard nbformat-4 output cells. It does not support
           IPython magics (%matplotlib ...) - the notebooks in this project do not use any.
"""
from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import traceback
import uuid
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["01_eda", "02_modeling", "03_simulation", "04_benchmark_analysis", "workflow"]


def _src(cell) -> str:
    s = cell["source"]
    return s if isinstance(s, str) else "".join(s)


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


class _Collector(io.TextIOBase):
    """Collects text written to stdout/stderr and flushes it as a stream output before any display output."""

    def __init__(self, outputs: list, name: str):
        self.outputs, self.name, self.buf = outputs, name, []

    def write(self, s):
        self.buf.append(s)
        return len(s)

    def flush_to_output(self):
        text = "".join(self.buf)
        self.buf = []
        if text:
            if self.outputs and self.outputs[-1].get("output_type") == "stream" and self.outputs[-1]["name"] == self.name:
                self.outputs[-1]["text"] += _lines(text)
            else:
                self.outputs.append({"output_type": "stream", "name": self.name, "text": _lines(text)})


def _rich(obj) -> dict:
    data = {"text/plain": _lines(repr(obj))}
    h = getattr(obj, "_repr_html_", None)
    if callable(h):
        try:
            html = h()
            if html:
                data["text/html"] = _lines(html)
        except Exception:
            pass
    return data


def execute_builtin(path: Path) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    nb = json.loads(path.read_text())
    ns: dict = {"__name__": "__main__"}
    os.chdir(path.parent)                         # notebooks do sys.path.append(abspath(".."))
    sys.path.insert(0, str(ROOT))
    ok, count = True, 0

    for cell in nb["cells"]:
        cell.setdefault("id", uuid.uuid4().hex[:8])
        if cell["cell_type"] != "code":
            continue
        count += 1
        outputs: list = []
        out_c, err_c = _Collector(outputs, "stdout"), _Collector(outputs, "stderr")

        def snap_figures():
            for num in plt.get_fignums():
                buf = io.BytesIO()
                plt.figure(num).savefig(buf, format="png", dpi=100, bbox_inches="tight")
                out_c.flush_to_output()
                outputs.append({"output_type": "display_data", "metadata": {},
                                "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.close("all")

        def show(*a, **k):
            snap_figures()

        def display(*objs):
            for o in objs:
                out_c.flush_to_output()
                outputs.append({"output_type": "display_data", "metadata": {}, "data": _rich(o)})

        plt.show = show
        ns["display"] = display
        value = None
        try:
            tree = ast.parse(_src(cell))
            last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(out_c), contextlib.redirect_stderr(err_c):
                exec(compile(tree, f"<{path.name} cell {count}>", "exec"), ns)
                if last is not None:
                    value = eval(compile(last, f"<{path.name} cell {count}>", "eval"), ns)
        except Exception as e:
            ok = False
            out_c.flush_to_output()
            outputs.append({"output_type": "error", "ename": type(e).__name__, "evalue": str(e),
                            "traceback": _lines("".join(traceback.format_exception(e)))})
            print(f"  !! {path.name} cell {count} failed: {type(e).__name__}: {e}", file=sys.stderr)
        out_c.flush_to_output()
        err_c.flush_to_output()
        snap_figures()
        if value is not None and ok:
            outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {}, "data": _rich(value)})
        cell["outputs"], cell["execution_count"] = outputs, count
        if not ok:
            break

    nb["metadata"]["language_info"] = {"name": "python", "version": sys.version.split()[0]}
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return ok


def execute_jupyter(path: Path, timeout: int) -> bool:
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           f"--ExecutePreprocessor.timeout={timeout}", str(path)]
    return subprocess.run(cmd, cwd=path.parent).returncode == 0


def have_jupyter() -> bool:
    try:
        import ipykernel, nbconvert  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebooks", nargs="*")
    ap.add_argument("--engine", choices=["auto", "jupyter", "builtin"], default="auto")
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    paths = [Path(p).resolve() for p in a.notebooks] or [ROOT / "notebooks" / f"{n}.ipynb" for n in ORDER
                                                        if (ROOT / "notebooks" / f"{n}.ipynb").exists()]
    engine = a.engine if a.engine != "auto" else ("jupyter" if have_jupyter() else "builtin")
    failed = []
    for p in paths:
        print(f"[{engine}] executing {p.name} ...", flush=True)
        ok = execute_jupyter(p, a.timeout) if engine == "jupyter" else execute_builtin(p)
        print(f"[{engine}] {p.name}: {'ok' if ok else 'FAILED'}", flush=True)
        if not ok:
            failed.append(p.name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
