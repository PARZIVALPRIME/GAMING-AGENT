"""Build handoff/gga_handoff_v15.zip for an outside review of v15 (see REVIEW_PROMPT_v15.md)."""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "handoff" / "gga_handoff_v15_1.zip"
SKIP_DIRS = {"__pycache__", "_nobrowsers", ".git"}
SECRET = re.compile(rb"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|KAGGLE_KEY\s*=\s*\S{8,}")

ITEMS = [  # (source relative to ROOT, name in zip, glob or None for one file)
    ("handoff/REVIEW_PROMPT_v15_1.md", "REVIEW_PROMPT_v15_1.md", None),
    ("handoff/v15b_audit.md", "handoff/v15b_audit.md", None),
    ("handoff/AUDIT_PROMPT_v15b.md", "handoff/AUDIT_PROMPT_v15b.md", None),
    ("handoff/v15_review.md", "handoff/v15_review.md", None),
    ("handoff/REVIEW_PROMPT_v15.md", "handoff/REVIEW_PROMPT_v15.md", None),
    ("README.md", "README.md", None),
    ("TO_AGENT.md", "TO_AGENT.md", None),
    ("v14_design.md", "v14_design.md", None),
    ("docs", "docs", "**/*"),
    ("logs", "logs", "**/*"),
    ("kestrel/agent", "agent_src/kestrel/agent", "**/*"),
    ("kestrel/local_eval", "agent_src/kestrel/local_eval", "**/*.py"),
    ("kestrel/runs", "agent_src/kestrel/runs", "*.py"),
    ("kestrel/runs/v15_smoke", "agent_src/kestrel/runs/v15_smoke", "agent.log"),
    ("kestrel/build_notebook.py", "agent_src/kestrel/build_notebook.py", None),
    ("generalist-gaming-agent/gga", "harness/gga", "**/*"),
    ("generalist-gaming-agent/games.json", "harness/games.json", None),
    ("kestrel/runs/v14_smoke", "agent_src/kestrel/runs/v14_smoke", "agent.log"),
    ("experiments/v15-architecture.ipynb", "notebooks/v15-architecture.ipynb", None),
    ("experiments/lab7-v15.ipynb", "notebooks/lab7-v15.ipynb", None),
    ("submissions/kestrel-v14-0.356.ipynb", "notebooks/kestrel-v14-0.356.ipynb", None),
    ("ref_workbooks/gga-18-versions-no-clear-gain-lb-0-414.ipynb", "ref_workbooks/gga-18-versions-no-clear-gain-lb-0-414.ipynb", None),
]


def files():
    for src, dst, pattern in ITEMS:
        p = ROOT / src
        if pattern is None:
            if p.is_file():
                yield p, dst
            continue
        for f in sorted(p.glob(pattern)):
            if f.is_file() and not SKIP_DIRS.intersection(f.relative_to(p).parts) and f.suffix != ".pyc":
                yield f, f"{dst}/{f.relative_to(p).as_posix()}"


def main():
    found, n = [], 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f, name in files():
            data = f.read_bytes()
            if SECRET.search(data):
                found.append(name)
                continue
            z.writestr(name, data)
            n += 1
    print(f"{OUT.name}: {n} files, {OUT.stat().st_size / 1e6:.1f} MB; skipped for possible secrets: {found or 'none'}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
