"""The offline game bundle: exactly the web_build tree of every game in games.json.

The evaluation service requires pre-bundled assets and no runtime downloads. The gateway serves
assets/ over loopback and refuses to start without a game's entry file; this
module pins the bundle (assets.sha256, `sha256sum -c` format) so any copy can
be verified before an episode, and lists it so `make assets-pack` can tar it.

    python -m gga.assets files    # bundle file list, relative to assets/
    python -m gga.assets pin      # rewrite assets.sha256 from assets/
    python -m gga.assets verify   # exit 1 listing missing/changed files
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from .spec import ASSETS, REPO, GameSpec, load_games

MANIFEST = REPO / "assets.sha256"


def bundle_dirs(games: dict[str, GameSpec] | None = None) -> list[Path]:
    """Each game's web_build directory, relative to assets/."""
    dirs = set()
    for spec in (games or load_games()).values():
        parts = Path(spec.entry).parts
        cut = parts.index("web_build") + 1 if "web_build" in parts else len(parts) - 1
        dirs.add(Path(*parts[:cut]))
    return sorted(dirs)


def bundle_files(root: Path = ASSETS, games=None) -> list[Path]:
    return sorted(p.relative_to(root) for d in bundle_dirs(games)
                  for p in (root / d).rglob("*") if p.is_file())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin(root: Path = ASSETS, out: Path = MANIFEST, games=None) -> int:
    files = bundle_files(root, games)
    out.write_text("".join(f"{_sha256(root / f)}  {f}\n" for f in files))
    return len(files)


def verify(root: Path = ASSETS, manifest: Path = MANIFEST) -> list[str]:
    """Missing or changed files; empty means the copy matches the pin."""
    problems = []
    for line in manifest.read_text().splitlines():
        digest, rel = line.split("  ", 1)
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif _sha256(path) != digest:
            problems.append(f"changed: {rel}")
    return problems


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "files":
        print("\n".join(str(f) for f in bundle_files()))
    elif cmd == "pin":
        mib = sum((ASSETS / f).stat().st_size for f in bundle_files()) / 2**20
        print(f"pinned {pin()} files, {mib:.0f} MiB -> {MANIFEST.name}")
    else:
        problems = verify()
        print("\n".join(problems) or f"assets/ matches {MANIFEST.name}")
        sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
