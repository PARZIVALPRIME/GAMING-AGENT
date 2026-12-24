#!/usr/bin/env python3
"""Rehearse the submission notebook from the first cell to GGAInferenceServer().run(), without Kaggle.

    python local_eval/rehearse_notebook.py --notebook kestrel_submission_final.ipynb \
        --harness ../generalist-gaming-agent [--modes commit,rerun-noserver,...]

The notebook's code cells are executed in order in one namespace, as a kernel would (a %%writefile
cell writes its file). What is NOT real here, and why the result is a rehearsal and not a proof:

  * /kaggle/... is a temporary directory (the string is rewritten in the cells before they run);
  * the inputs are empty look-alikes: the competition folder is the real harness, the wheelhouse and
    the two model folders hold only the files the input-discovery cell looks for;
  * pip, dpkg, Xvfb and the Python 3.12 probe are do-nothing stand-ins on PATH;
  * kaggle_evaluation's transport (gRPC) is not installed here, so its base class is a stand-in. The
    real kaggle_evaluation/gga/gga_inference_server.py is loaded on top of it, so the agent is loaded
    and called by the organizers' own code (predict, observation reconstruction, the JSON check on
    every action);
  * the model server is never the real one: it is absent, or a tiny stand-in that says "ok".

Modes (each must end as stated or the rehearsal fails):

  commit            every input there, not a rerun: the model server is not started, the pre-flight
                    passes, the last cell writes the placeholder submission
  commit-missing    a model input is missing, not a rerun: the input cell stops with the list of
                    missing inputs (so such a notebook cannot be saved and submitted)
  rerun-noserver    the scored rerun, the model server cannot be installed: no exception, the serve
                    cell is reached at once (not after the 13-minute wait) and the agent plays
  rerun-missing     the scored rerun with a model input not mounted: the same
  rerun-healthy     the scored rerun with a model server answering on 127.0.0.1:8001: the warm-up
                    request succeeds and the agent plays with the coach on
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import http.server
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ("commit", "commit-missing", "rerun-noserver", "rerun-missing", "rerun-healthy")
INPUTS = {
    "wheelhouse": ("datasets/dfranzen/pennyroyal-v253", ["requirements.lock", "wheels/.keep"]),
    "model": ("models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1",
              ["model.safetensors.index.json", "config.json"]),
    "drafter": ("models/dfranzen/albucino-qwen3-8-flash-next-drafter/transformers/default/1",
                ["model.safetensors.index.json", "config.json"]),
}


def cells_of(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "code"]


def make_tree(root: Path, harness: Path, missing: tuple[str, ...]) -> None:
    """<root>/kaggle/input with look-alike inputs, <root>/kaggle/working, <root>/bin with stand-in tools."""
    (root / "kaggle/working").mkdir(parents=True)
    comp = root / "kaggle/input/competitions/generalist-gaming-agent"
    comp.mkdir(parents=True)
    for name in ("gga", "games.json", "kaggle_evaluation", "assets"):
        if (harness / name).exists():
            (comp / name).symlink_to((harness / name).resolve())
    for sub in ("wheels", "browsers", "debs"):
        (comp / "kit" / sub).mkdir(parents=True)
    for key, (rel, files) in INPUTS.items():
        if key in missing:
            continue
        for f in files:
            p = root / "kaggle/input" / rel / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}" if f.endswith(".json") else "")
    bin_dir = root / "bin"
    bin_dir.mkdir()
    for name, body in (("pip", "exit 0"), ("dpkg", "exit 0"), ("Xvfb", "sleep 1"), ("python3.12", 'echo "3 12 1"')):
        p = bin_dir / name
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


class _Model(http.server.BaseHTTPRequestHandler):
    """A stand-in for the model server: healthy, and every chat request gets a short fixed reply."""
    calls = 0

    def log_message(self, *a):
        pass

    def _send(self, body: dict):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok", "data": [{"id": "flashnext"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).calls += 1
        text = ("SCREEN: a test picture\nSTATE: playing\nMODE: live\nSCORE: 0\nACT: hold ArrowLeft 400\nKERNEL: none\n"
                "CODE:\n```python\ndef control(s):\n    b = sorted(s.things(), key=lambda q: -q.n)\n"
                "    return 'hold ArrowRight' if b else 'tap Space'\n```\nLEARNED: nothing yet\nPLAN: keep moving")
        self._send({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def load_inference_server(harness: Path, working: Path, record: dict):
    """The organizers' gga_inference_server.py on a stand-in for its gRPC base class."""
    for name in [m for m in sys.modules if m == "kaggle_evaluation" or m.startswith("kaggle_evaluation.")]:
        del sys.modules[name]

    class InferenceServer:
        def __init__(self, endpoint):
            self.endpoint = endpoint

        def run(self):
            if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
                record["served"] = play(self.endpoint, record)
            else:
                (working / "submission.parquet").write_bytes(b"placeholder (rehearsal)")
                record["placeholder"] = True

    for name in ("kaggle_evaluation", "kaggle_evaluation.core", "kaggle_evaluation.gga"):
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
    templates = types.ModuleType("kaggle_evaluation.core.templates")
    templates.InferenceServer = InferenceServer
    sys.modules["kaggle_evaluation.core.templates"] = templates
    sys.modules["kaggle_evaluation.core"].templates = templates
    sys.modules["kaggle_evaluation"].core = sys.modules["kaggle_evaluation.core"]
    src = (harness / "kaggle_evaluation/gga/gga_inference_server.py").read_text(encoding="utf-8")
    assert src.count("Path('/kaggle/working')") == 1, "the organizers' inference server changed"
    src = src.replace("Path('/kaggle/working')", f"Path({str(working)!r})")
    mod = types.ModuleType("kaggle_evaluation.gga.gga_inference_server")
    mod.__file__ = str(harness / "kaggle_evaluation/gga/gga_inference_server.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def play(predict, record: dict, steps: int = 60) -> int:
    """What the gateway does, in small: a readiness ping, then observations as plain dicts."""
    import numpy as np
    from PIL import Image
    from gga import protocol

    assert predict({"ping": True}) == {"ready": True}
    rng = np.random.default_rng(0)
    tools = [dataclasses.asdict(t) for t in protocol.tools(1600, 1000)]
    info = {"description": "Dodge the red blocks and collect the yellow coins.", "controls": "Arrow keys move. Click Play to start.",
            "remaining_s": 600.0, "width": 1600, "height": 1000, "fps": 20, "grid_frames": 4}
    worst, valid, last = 0.0, 0, {}
    for i in range(steps):
        a = np.full((1000, 1600, 3), (30, 40, 60), np.uint8)
        x = 200 + (i * 37) % 1200
        a[700:760, x:x + 60] = (40, 120, 255)
        for _ in range(4):
            bx, by = int(rng.integers(0, 1500)), int(rng.integers(0, 600))
            a[by:by + 50, bx:bx + 50] = (220, 40, 40)
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "JPEG", quality=80)
        t = round(0.2 * (i + 1), 2)
        obs = {"image": buf.getvalue(), "elapsed_s": t, "info": dict(info, remaining_s=600.0 - t), "frame": 4 * (i + 1),
               "frames": [(t, buf.getvalue())], "held": {"keys": [], "buttons": [], "pointer": None},
               "program_left_s": 0.0, "last_action": last}
        t0 = time.perf_counter()
        reply = predict({"observation": obs, "tools": tools})
        worst = max(worst, time.perf_counter() - t0)
        assert isinstance(reply, dict) and "error" not in (reply.get("meta") or {}), reply
        protocol.validate(reply["tool"], reply["params"], 1600, 1000)
        last = {"tool": reply["tool"], "ok": True, "error": None, "frame": 4 * (i + 1)}
        valid += 1
        if record.get("pace"):
            time.sleep(record["pace"])
    record["worst_step_ms"] = round(worst * 1000)
    return valid


def rehearse(mode: str, cells: list[str], harness: Path, verbose: bool) -> dict:
    root = Path(tempfile.mkdtemp(prefix="rehearse_"))
    rerun = mode.startswith("rerun")
    missing = ("model",) if mode.endswith("missing") else ()
    make_tree(root, harness, missing)
    working = root / "kaggle/working"
    record: dict = {"mode": mode}
    env = dict(os.environ)
    saved_cwd = os.getcwd()
    os.environ["PATH"] = f"{root / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    os.environ["KAGGLE_KERNEL_RUN_TYPE"] = "Batch"
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    os.environ.pop("KESTREL_SET", None)
    if rerun:
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    server = None
    if mode == "rerun-healthy":
        _Model.calls = 0
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 8001), _Model)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        record["pace"] = 0.05                      # leave the coach's thread time to answer within the short game
    load_inference_server(harness, working, record)
    ns = {"__name__": "__main__"}
    out = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(out):
            for n, src in enumerate(cells):
                src = src.replace("/kaggle/", f"{root}/kaggle/")
                if src.startswith("%%writefile "):
                    head, body = src.split("\n", 1)
                    target = Path(head.split(None, 1)[1].strip())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(body, encoding="utf-8", newline="\n")
                    continue
                record["cell"] = n
                exec(compile(src, f"<cell {n}>", "exec"), ns)
        record["ok"] = True
    except BaseException as exc:  # noqa: BLE001 - a rehearsal reports whatever stopped the notebook
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"[:400]
    finally:
        record["seconds"] = round(time.time() - t0, 1)
        record["output"] = out.getvalue()
        if server is not None:
            record["model_calls"] = _Model.calls
            server.shutdown()
            server.server_close()
        for k in ("FLASH_PROC",):
            proc = ns.get(k)
            if proc is not None and getattr(proc, "poll", lambda: 0)() is None:
                proc.kill()
        os.environ.clear()
        os.environ.update(env)
        os.chdir(saved_cwd)
        shutil.rmtree(root, ignore_errors=True)
    text = record["output"]
    if verbose:
        print("\n".join("    | " + line for line in text.splitlines()[-40:]))

    def need(cond, what):
        if not cond:
            raise AssertionError(f"{mode}: {what}\n--- last output ---\n{text[-2500:]}\n--- error: {record.get('error')}")

    if mode == "commit-missing":
        need(not record["ok"] and "Attach these inputs" in record.get("error", "")
             and "intel-qwen3.8-flash-next-w4a16-autoround" in record["error"], "a missing input must stop the notebook, by name")
        return record
    need(record["ok"], "the notebook raised")
    need("smoke ok" in text and "sandbox ok" in text and "embedded files: 18/18 identical" in text, "the pre-flight did not pass")
    need("solvers ok" in text, "the sample-game solvers did not load")
    if mode == "commit":
        need("the model server starts only in the rerun" in text and record.get("placeholder"), "commit run: placeholder not written")
    else:
        need(record.get("served", 0) >= 60, "the agent did not play through the inference server")
        need(record["seconds"] < 240, f"start-up took {record['seconds']} s in a rehearsal with nothing to wait for")
        if mode == "rerun-healthy":
            need("model warm" in text, "the warm-up request did not succeed")
            need(record.get("model_calls", 0) >= 2, "the agent never asked the model")
        else:
            need("serving anyway" in text, "the fallback message is missing")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--notebook", default=str(HERE.parent / "kestrel_submission_final.ipynb"))
    ap.add_argument("--harness", default=str(HERE.parent.parent / "generalist-gaming-agent"))
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    harness = Path(args.harness).resolve()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if len(modes) > 1:                            # one fresh interpreter per mode, as a notebook run is
        for mode in modes:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--notebook", args.notebook, "--harness", str(harness),
                   "--modes", mode] + (["--verbose"] if args.verbose else [])
            done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            lines = [line for line in done.stdout.splitlines() if line != "rehearsal passed"]
            print("\n".join(lines))
            if done.returncode:
                print(done.stderr[-4000:], file=sys.stderr)
                sys.exit(f"rehearsal FAILED in mode {mode}")
        print("rehearsal passed")
        return
    cells = cells_of(Path(args.notebook))
    for n, src in enumerate(cells):
        if not src.startswith("%%writefile "):
            ast.parse(src, filename=f"cell {n}")
    shim = HERE / "cv2shim"
    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(shim))             # Kaggle has OpenCV; here the numpy stand-in takes its place
    for mode in modes:
        assert mode in MODES, mode
        r = rehearse(mode, cells, harness, args.verbose)
        extra = ""
        if "served" in r:
            extra = f", {r['served']} decisions through the inference server, slowest {r.get('worst_step_ms')} ms"
        if "model_calls" in r:
            extra += f", {r['model_calls']} model requests answered"
        print(f"{mode:15s} ok in {r['seconds']:5.1f} s" + (f": stopped as it must ({r['error'][:110]}...)" if not r["ok"] else extra))
    print("rehearsal passed")


if __name__ == "__main__":
    main()
