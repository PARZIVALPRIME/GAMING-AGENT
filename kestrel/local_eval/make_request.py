#!/usr/bin/env python3
"""Build one run request folder for the owner (v19 relay, prompt section 3b) and zip it.

    python local_eval/make_request.py --n 1 --base ../experiments/v19_base.ipynb --request-md REQ1.md \
        [--cpu] -- <make_lab.py arguments after --base/--out>

Writes experiments/run_requests/req_<n>/{gga-req-<n>.ipynb, kernel-metadata.json, REQUEST.md} and experiments/run_requests/req_<n>.zip.
Checks: every code cell of the lab notebook parses (magics outside %%writefile are refused), REQUEST.md is at most
15 lines, kernel-metadata.json has no byte-order mark.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TEMPLATE = ROOT / "handoff" / "kaggle_templates" / "gga-testbed-2.kernel-metadata.json"


def check_cells(nb_path: Path) -> int:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    n = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if src.startswith("%%writefile "):
            src = src.split("\n", 1)[1]
        ast.parse(src, filename=f"cell {i}")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--request-md", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("lab_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    lab_args = [x for x in a.lab_args if x != "--"]
    out = ROOT / "experiments" / "run_requests" / f"req_{a.n}"
    out.mkdir(parents=True, exist_ok=True)
    nb = out / f"gga-req-{a.n}.ipynb"
    cmd = [sys.executable, str(HERE / "make_lab.py"), "--base", a.base, "--out", str(nb)] + lab_args + (
        ["--cpu"] if a.cpu else [])
    subprocess.run(cmd, check=True)
    cells = check_cells(nb)
    meta = json.loads(TEMPLATE.read_text(encoding="utf-8-sig"))
    meta.update(id=f"parzivalprime1/gga-req-{a.n}", title=f"gga-req-{a.n}", code_file=nb.name)
    if a.cpu:
        meta["enable_gpu"] = False
        meta.pop("machine_shape", None)
    (out / "kernel-metadata.json").write_bytes(json.dumps(meta, indent=2).encode("utf-8"))
    md = Path(a.request_md).read_text(encoding="utf-8").strip().splitlines()
    assert len(md) <= 15, f"REQUEST.md has {len(md)} lines (max 15)"
    (out / "REQUEST.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    assert not (out / "kernel-metadata.json").read_bytes().startswith(b"\xef\xbb\xbf")
    z = ROOT / "experiments" / "run_requests" / f"req_{a.n}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.iterdir()):
            zf.write(p, f"req_{a.n}/{p.name}")
    print(f"request {a.n}: {cells} code cells parse; {z} ({z.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
