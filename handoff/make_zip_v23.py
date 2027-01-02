"""Build handoff/zips/gga_handoff_v23.zip: the repository for prompt v23 (v22 contents + gga_v22/ with req_221 returns and the gym dataset) (no Chromium kit, no
.git, no secrets, no old handoff packages). Run from anywhere: python handoff/make_zip_v23.py"""
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "handoff" / "zips" / "gga_handoff_v23.zip"
SKIP_DIRS = {"__pycache__", ".git", "_nobrowsers", "marks_out", "kit", "node_modules", ".ipynb_checkpoints"}
MAX_BYTES = 25 * 1024 * 1024
SECRET = re.compile(rb"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{16,}|"
                    rb"KAGGLE_KEY\s*=\s*\S{8,}|\"key\"\s*:\s*\"[0-9a-f]{32}\"")

TREES = ["docs", "generalist-gaming-agent", "kestrel/agent", "kestrel/local_eval", "kestrel/runs", "v12plus",
         "submissions", "logs", "ref_workbooks", "handoff/prompts", "handoff/reviews", "handoff/v19_block1",
         "handoff/kaggle_templates", "raju_claude", "gga_v20", "gga_v21", "gga_v22"]
FILES = {"README.md": "README.md", "handoff/prompts/PROMPT_v23.md": "PROMPT_v23.md", "handoff/prompts/PROMPT_v22.md": "PROMPT_v22.md", "handoff/prompts/PROMPT_v21.md": "PROMPT_v21.md", "handoff/prompts/BREAKTHROUGH_PROMPT_v20.md": "BREAKTHROUGH_PROMPT_v20.md",
         "drafts/v12plus.ipynb": "drafts/v12plus.ipynb", "drafts/v12plus-off.ipynb": "drafts/v12plus-off.ipynb",
         "experiments/gga_pool_src.zip": "games/gga_pool_src.zip"}
for name in ("gga_games_v19_competition.zip", "gga_games_v19_practice.zip", "gga_games_v19_gym_jam.zip"):
    FILES[f"handoff/zips/{name}"] = f"games/{name}"
for f in (ROOT / "kestrel").glob("*"):
    if f.is_file() and f.suffix in (".py", ".md"):
        FILES[f"kestrel/{f.name}"] = f"kestrel/{f.name}"


def entries():
    for rel, dst in FILES.items():
        p = ROOT / rel
        if p.is_file():
            yield p, dst
    for tree in TREES:
        base = ROOT / tree
        for p in sorted(base.rglob("*")):
            parts = p.relative_to(ROOT).parts
            if not p.is_file() or SKIP_DIRS.intersection(parts) or p.suffix == ".pyc" or p.name == ".env":
                continue
            if any(part.startswith("frames_") for part in parts):
                continue
            if p.stat().st_size > MAX_BYTES or p.name.endswith("_r0.jsonl"):
                continue
            yield p, p.relative_to(ROOT).as_posix()


def main():
    skipped, n = [], 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p, name in entries():
            data = p.read_bytes()
            if SECRET.search(data):
                skipped.append(name)
                continue
            z.writestr(name, data)
            n += 1
    print(f"{OUT.relative_to(ROOT)}: {n} files, {OUT.stat().st_size / 1e6:.1f} MB; "
          f"skipped for possible secrets: {skipped or 'none'}")


if __name__ == "__main__":
    main()
