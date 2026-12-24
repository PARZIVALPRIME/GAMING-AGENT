#!/usr/bin/env python3
"""Write the agent that a submission notebook contains to a folder, with the notebook's CONFIG, so
that the local scorer plays exactly what the notebook submits.

    python local_eval/extract_notebook.py kestrel_submission_final.ipynb /tmp/final_agent
    python local_eval/scorer.py --harness ../generalist-gaming-agent --agent /tmp/final_agent/agent.py ...

Every `%%writefile /kaggle/working/<path>` cell becomes <folder>/<path>; the KESTREL_CONFIG
dictionary of the CONFIG cell becomes <folder>/kestrel_config.json (where the agent looks for it).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path


def extract(notebook: Path, out: Path) -> dict:
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in nb["cells"] if c["cell_type"] == "code"]
    files, config = 0, None
    for src in cells:
        if src.startswith("%%writefile "):
            head, body = src.split("\n", 1)
            name = head.split(None, 1)[1].strip()
            if not name.startswith("/kaggle/working/"):
                continue
            target = out / name[len("/kaggle/working/"):]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8", newline="\n")
            files += 1
        elif config is None and "KESTREL_CONFIG = {" in src:
            ns: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "config cell", "exec"), {"__name__": "config"}, ns)
            config = ns["KESTREL_CONFIG"]
    if config is not None:
        (out / "kestrel_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    return {"files": files, "config": config}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    r = extract(Path(sys.argv[1]), Path(sys.argv[2]))
    on = sorted(k for k, v in (r["config"] or {}).items() if k.startswith("use_") and v is True)
    print(f"{r['files']} files written to {sys.argv[2]}; switches on: {', '.join(on)}")
