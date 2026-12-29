"""Build the practice-pack harness twin on Windows (symlinks replaced by copies) for local runs.

    python local_eval/practice_twin.py --pack %USERPROFILE%/gga_data/practice --harness ../generalist-gaming-agent --target %TEMP%/gga_practice_root
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--harness", required=True)
ap.add_argument("--target", required=True)
a = ap.parse_args()


def _copy(src, dst, target_is_directory=False):
    src = Path(src)
    (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)


if os.name == "nt":
    os.symlink = _copy                                    # Windows needs admin rights for symlinks
sys.path.insert(0, str(Path(a.pack).resolve()))
from gga_practice.install import install  # noqa: E402

print(install(harness=Path(a.harness).resolve(), target=Path(a.target)))
