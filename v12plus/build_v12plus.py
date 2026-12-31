"""Build the v12+ submission notebook from the scored v12 notebook (public 0.392), changing only the agent files
that v12plus/ changed, adding objects.py, the new switches in KESTREL_CONFIG and the pre-flight hashes.

    python v12plus/build_v12plus.py [--off]    (--off: every v12+ switch False = v12 behaviour, for a paired lab)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "submissions" / "version-12-0.392.ipynb"
AGENT = ROOT / "v12plus" / "agent"
OFF = "--off" in sys.argv
OUT = ROOT / "drafts" / ("v12plus-off.ipynb" if OFF else "v12plus.ipynb")
SWITCHES = ["use_contract", "use_reflect", "use_memory", "use_objects", "use_endgame"]


def src(c):
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


nb = json.loads(BASE.read_text(encoding="utf-8"))
cells = nb["cells"]
written = []
for i, c in enumerate(list(cells)):
    s = src(c)
    m = re.match(r"%%writefile\s+/kaggle/working/(\S+)\n", s)
    if m:
        rel = m.group(1)
        f = AGENT / rel
        body = f.read_text(encoding="utf-8")
        c["source"] = f"%%writefile /kaggle/working/{rel}\n" + body
        written.append(rel)
        if rel == "kestrel/core.py":
            cells.insert(cells.index(c) + 1, code("%%writefile /kaggle/working/kestrel/objects.py\n"
                                                  + (AGENT / "kestrel" / "objects.py").read_text(encoding="utf-8")))
            written.append("kestrel/objects.py")

cfg_cell = next(c for c in cells if src(c).startswith("# ===================== CONFIG"))
s = src(cfg_cell)
anchor = '    "seed": 0,\n}'
assert s.count(anchor) == 1
lines = "".join(f'    "{k}": {not OFF},\n' for k in SWITCHES)
cfg_cell["source"] = s.replace(anchor, "    # v12+ (ideas from the 0.41+ notebooks; False = v12)\n" + lines + anchor)

pre = next(c for c in cells if src(c).startswith("EMBEDDED_SHA256 = {"))
s = src(pre)
j = s.index("}") + 1
hashes = {}
for rel in written:
    data = (AGENT / rel).read_bytes().replace(b"\r\n", b"\n")
    hashes[rel] = hashlib.sha256(data.rstrip(b"\n") + b"\n").hexdigest()
pre["source"] = "EMBEDDED_SHA256 = " + json.dumps(hashes, indent=1) + s[j:]

for c in cells:
    if c["cell_type"] == "code":
        body = src(c)
        if body.startswith("%%writefile"):
            body = body.split("\n", 1)[1]
        compile(body, "cell", "exec") if not body.lstrip().startswith(("%", "!")) else None
OUT.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8", newline="\n")
print(f"wrote {OUT.relative_to(ROOT)}: {len(cells)} cells, {len(written)} embedded files, switches "
      f"{'off' if OFF else 'on'}: {', '.join(SWITCHES)}")
