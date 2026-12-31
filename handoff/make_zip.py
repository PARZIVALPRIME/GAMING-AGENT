"""Build handoff/gga_handoff_v19.zip (and 3 parts) for the autonomous build-and-test run (see COWORK_PROMPT_v19.md)."""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "handoff" / "zips" / "gga_handoff_v19.zip"
SKIP_DIRS = {"__pycache__", "_nobrowsers", ".git"}
SKIP_SUFFIX = (".pyc",)
SECRET = re.compile(rb"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{16,}|"
                    rb"KAGGLE_KEY\s*=\s*\S{8,}|\"key\"\s*:\s*\"[0-9a-f]{32}\"")

ITEMS = [  # (source relative to ROOT, name in zip, glob or None for one file)
    ("handoff/prompts/COWORK_PROMPT_v19.md", "COWORK_PROMPT_v19.md", None),
    ("handoff/reviews/v18_architecture.md", "handoff/v18_architecture.md", None),
    ("handoff/prompts/IDEAS_PROMPT_v18.md", "handoff/IDEAS_PROMPT_v18.md", None),
    ("handoff/kaggle_templates", "handoff/kaggle_templates", "*.json"),
    ("handoff/reviews/v16_architecture.md", "handoff/v16_architecture.md", None),
    ("handoff/reviews/v14_ledger_review.md", "handoff/v14_ledger_review.md", None),
    ("handoff/prompts/ARCHITECT_PROMPT_v16.md", "handoff/ARCHITECT_PROMPT_v16.md", None),
    ("handoff/reviews/v151_review.md", "handoff/v151_review.md", None),
    ("handoff/reviews/v15b_audit.md", "handoff/v15b_audit.md", None),
    ("handoff/reviews/v15_review.md", "handoff/v15_review.md", None),
    ("handoff/benchmark_concentration.py", "handoff/benchmark_concentration.py", None),
    ("README.md", "README.md", None),
    ("docs/TO_AGENT.md", "TO_AGENT.md", None),
    ("docs", "docs", "**/*"),
    ("logs", "logs", "**/*"),
    ("kestrel/agent", "kestrel/agent", "**/*"),
    ("kestrel/local_eval", "kestrel/local_eval", "**/*.py"),
    ("kestrel/runs", "kestrel/runs", "*.py"),
    ("kestrel/build_notebook.py", "kestrel/build_notebook.py", None),
    ("ref_workbooks/gga-v55-predictive-credited.ipynb", "ref_workbooks/gga-v55-predictive-credited.ipynb", None),
    ("generalist-gaming-agent/gga", "harness/gga", "**/*"),
    ("generalist-gaming-agent/games.json", "harness/games.json", None),
    ("experiments/v14b.ipynb", "notebooks/v14b.ipynb", None),
    ("submissions/v16-0.352.ipynb", "notebooks/v16-0.352.ipynb", None),
]


def files():
    for src, dst, pattern in ITEMS:
        p = ROOT / src
        if pattern is None:
            if p.is_file():
                yield p, dst
            continue
        for f in sorted(p.glob(pattern)):
            if f.is_file() and not SKIP_DIRS.intersection(f.relative_to(p).parts) and not f.name.endswith(SKIP_SUFFIX):
                yield f, f"{dst}/{f.relative_to(p).as_posix()}"


def part_of(name: str) -> int:
    """1 = prompt, reviews, docs, logs; 2 = our code; 3 = harness and notebook."""
    if name.startswith("kestrel/"):
        return 2
    if name.startswith(("harness/", "notebooks/", "ref_workbooks/")):
        return 3
    return 1


def main():
    found, n = [], 0
    parts = {i: zipfile.ZipFile(OUT.with_name(f"{OUT.stem}_part{i}of3.zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=9)
             for i in (1, 2, 3)}
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f, name in files():
            data = f.read_bytes()
            if SECRET.search(data):
                found.append(name)
                continue
            z.writestr(name, data)
            parts[part_of(name)].writestr(name, data)
            n += 1
    for i, p in parts.items():
        p.close()
        print(f"  {Path(p.filename).name}: {len(p.namelist())} files, {Path(p.filename).stat().st_size / 1e6:.2f} MB")
    print(f"{OUT.name}: {n} files, {OUT.stat().st_size / 1e6:.1f} MB; skipped for possible secrets: {found or 'none'}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
