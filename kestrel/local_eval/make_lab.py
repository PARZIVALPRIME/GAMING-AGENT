#!/usr/bin/env python3
"""Build a Kaggle "lab" notebook: a submission notebook's model server and agent, then the open-game pool
(local_eval/pool.py) played blind with scores, instead of the pre-flight and serve cells.

    python local_eval/make_lab.py --base ../submissions/v05.1-0.386-BEST.ipynb --out ../experiments/lab-v51.ipynb --minutes 5
    python local_eval/make_lab.py --base ../submissions/v05.1-0.386-BEST.ipynb --also v8=../submissions/v08-0.333.ipynb --out ../experiments/lab-v51-v8.ipynb

Run it on Kaggle with the same inputs as the base notebook, GPU on and INTERNET ON (the pool is cloned
from GitHub). Never submit a lab notebook: it has no serve cell.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_notebook import extract  # noqa: E402

KAGGLE_METADATA = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaRtxPro6000", "isInternetEnabled": False, "isGpuEnabled": True,
               "language": "python", "sourceType": "notebook"},
}


def _cell(kind: str, src: str) -> dict:
    lines = src.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "source": lines, "outputs": [], "execution_count": None}


def _src(c: dict) -> str:
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]


# --interleave (v15.1 review): game by game, arms in ABBA order, one run_eval call per (arm, game). A run stopped by
# hand keeps every finished pair; each run's log digest is printed at once (cell output survives a stop) and the
# scores go to paired.jsonl as they come. RESULTS and lab_runs/<tag>/agent.log keep the layout the later cells read.
INTERLEAVED = r"""MINUTES = @MINUTES@
TRUTH_ARGS = @TRUTH@
RESULTS = {}
import statistics
env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', PYTHONUNBUFFERED='1')
RUNS = Path('/kaggle/working/lab_runs'); RUNS.mkdir(parents=True, exist_ok=True)
PAIRED = RUNS / 'paired.jsonl'
DIGEST = ('controller:', 'judge:', 'card', 'looks:', 'code gate', 'tournament:', 'rejected', 'stopped', 'queue:',
          'step error', 'sensor:')
tags = list(AGENTS)
for gi, (game, hroot, hargs) in enumerate(JOBS):
    order = tags if gi % 2 == 0 else tags[::-1]
    for tag in order:
        out = RUNS / tag / game
        cmd = [sys.executable, str(LAB / 'run_eval.py'), '--harness', str(hroot), *hargs, '--agent', AGENTS[tag], '--games', game,
               '--minutes', str(MINUTES), '--blind', '--browsers', '/tmp/browsers', '--out', str(out)] + TRUTH_ARGS
        try:
            subprocess.run(cmd, env=dict(env, KESTREL_SET=SETS.get(tag, '')), check=False,
                           timeout=MINUTES * 60 * 1.5 + 600)
        except subprocess.TimeoutExpired:
            print('RUN TIMED OUT', tag, game, flush=True)
        try:
            r = json.loads((out / 'results.json').read_text())
        except Exception as e:
            print('NO RESULT', tag, game, e, flush=True)
            continue
        R = RESULTS.setdefault(tag, {'summary': {}, 'episodes': [], 'mean_scored': None})
        R['summary'].update(r['summary']); R['episodes'] += r['episodes']
        ms = [v['mean'] for v in R['summary'].values() if v.get('mean') is not None]
        R['mean_scored'] = sum(ms) / len(ms) if ms else None
        log = out / 'agent.log'
        lines = log.read_text(errors='replace').splitlines() if log.is_file() else []
        with open(RUNS / tag / 'agent.log', 'a') as f:
            f.write('\n'.join(lines) + '\n')
        took = [float(l.split('coach (')[1].split('s,')[0]) for l in lines if 'coach (' in l and 's, age' in l]
        sc = r['summary'].get(game, {}).get('mean')
        with open(PAIRED, 'a') as f:
            f.write(json.dumps({'game': game, 'tag': tag, 'score': sc, 'coach_n': len(took),
                                'coach_p50': statistics.median(took) if took else None}) + '\n')
        print(f'===== {game} {tag}: score {sc} | coach replies {len(took)}, p50 '
              f'{statistics.median(took) if took else float("nan"):.1f}s', flush=True)
        for l in [l for l in lines if any(k in l for k in DIGEST)][:30]:
            print('   ', l[:180])
"""


def build(base: Path, out: Path, minutes: float, games: str | None, also: list[str], variants: list[str] = (),
          samples: str | None = None, jam: str | None = None, interleave: bool = False,
          practice: str | None = None, gym: str | None = None, cpu: bool = False, truth: int = 0) -> None:
    nb = json.loads(base.read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        s = _src(c)
        if "GGAInferenceServer" in s or "Load the agent exactly as the evaluation does" in s:
            continue
        if cpu and ("SGLANG = " in s or "def _supervise" in s):
            continue                                      # v19 --cpu: no model server, no GPU
        if c["cell_type"] == "markdown" and s.lstrip().startswith(("## Pre-flight", "## Serve")):
            continue
        c = dict(c, outputs=[], execution_count=None) if c["cell_type"] == "code" else c
        cells.append(c)
        if c["cell_type"] == "code" and "KESTREL_CONFIG = {" in s:
            cells.append(_cell("code", "# LAB: start the model server in any run mode; no sample-game practice\n"
                                       "RUN_BLIND_TEST = True\nSMOKE_GAME = None\n"))

    others = {}
    for spec in also:
        tag, _, path = spec.partition("=")
        tmp = Path(tempfile.mkdtemp(prefix=f"lab_{tag}_"))
        extract(Path(path), tmp)
        others[tag] = {str(p.relative_to(tmp)).replace("\\", "/"): p.read_text(encoding="utf-8")
                       for p in tmp.rglob("*") if p.is_file()}

    tools = {name: (HERE / name).read_text(encoding="utf-8") for name in ("pool.py", "readers_local.py", "run_eval.py",
                                                                         "lab7_readout.py")}
    sets = dict(v.split("=", 1) for v in variants)        # tag -> KESTREL_SET for the base agent
    if cpu:
        sets = {"base": "use_llm=false", **sets}           # v19 --cpu: no model server, so no arm asks for one
    lab = [
        _cell("markdown", "## LAB: open-game pool, played blind with scores\n"
                          f"Base agent: `{base.name}`" + (f"; also: {', '.join(others)}" if others else "") +
                          (f"; variants: {', '.join(f'{k} ({v})' for k, v in sets.items())}" if sets else "") +
                          f". {minutes:g} game minutes per game. "
                          + ("" if games == "none" else "Attach the gga-pool-games dataset. ")
                          + ("Attach alexchilton/gga-open-jam-games-test-set. " if jam else "")
                          + "Do not submit this notebook."),
        _cell("code", "import json, os\nfrom pathlib import Path\nLAB = Path('/kaggle/working/lab'); LAB.mkdir(parents=True, exist_ok=True)\n"
                      f"for name, text in json.loads({json.dumps(json.dumps(tools))}).items():\n"
                      "    (LAB / name).write_text(text)\n"
                      f"OTHERS = json.loads({json.dumps(json.dumps(others))})\n"
                      "AGENTS = {'base': '/kaggle/working/agent.py'}\n"
                      "for tag, files in OTHERS.items():\n"
                      "    root = Path('/kaggle/working/agent_' + tag)\n"
                      "    for rel, text in files.items():\n"
                      "        (root / rel).parent.mkdir(parents=True, exist_ok=True); (root / rel).write_text(text)\n"
                      "    AGENTS[tag] = str(root / 'agent.py')\n"
                      f"SETS = {sets!r}\n"
                      "for tag in SETS:\n"
                      "    AGENTS[tag] = AGENTS['base']\n"
                      "print('lab tools written; agents:', AGENTS, 'settings:', SETS)\n"),
        _cell("code", "import sys, subprocess\nsys.path.insert(0, str(LAB))\nimport pool\n"
                      "POOL = Path('/kaggle/working/pool')\n"
                      f"WANT = {([] if games == 'none' else games.split(',') if games else None)!r}\n"
                      "# the games come from an attached dataset (gga_pool_src.zip uploaded to Kaggle); else from GitHub\n"
                      "marks = sorted(Path('/kaggle/input').rglob('POOL_SRC.txt'))\n"
                      "zips = sorted(Path('/kaggle/input').rglob('gga_pool_src*.zip'))\n"
                      "if WANT == []:\n"
                      "    POOL_SRC = Path('/kaggle/working/pool_src_none')    # sample games only: no pool dataset needed\n"
                      "elif marks:\n"
                      "    POOL_SRC = marks[0].parent\n"
                      "elif zips:\n"
                      "    import zipfile\n"
                      "    POOL_SRC = Path('/kaggle/working/pool_src')\n"
                      "    zipfile.ZipFile(zips[0]).extractall(POOL_SRC)\n"
                      "else:\n"
                      "    # internet is off in these notebooks: say so at once instead of 12 failed clones\n"
                      "    raise RuntimeError('No pool games found under /kaggle/input. Add Input -> the gga-pool-games dataset '\n"
                      "                       '(the one used for lab 4/5, with POOL_SRC.txt or gga_pool_src.zip), then run again.')\n"
                      "print('pool sources:', POOL_SRC)\n"
                      f"POOL_GAMES = pool.build(POOL_SRC, Path(harness), POOL, WANT, "
                      f"samples={(samples.split(',') if samples else [])!r})\n"
                      "JOBS = [(g, POOL, ['--extra-readers', str(POOL / 'extra_readers.json')]) for g in POOL_GAMES]\n"
                      + ("" if practice or gym else "assert POOL_GAMES, 'no pool games: attach the gga-pool-games dataset'\n")),
    ]
    if practice:
        lab.append(_cell("code", (
            "# PRACTICE: teddybrown414/gga-practice-pack (14 games, 12 genres, readers in the harness's own format),\n"
            "# played through a writable twin of the competition harness, briefs only (as hidden games).\n"
            "packs = sorted(Path('/kaggle/input').rglob('gga_practice/install.py'))\n"
            "if not packs:\n"
            "    raise RuntimeError('Add Input -> teddybrown414/gga-practice-pack')\n"
            "PACK = packs[0].parents[1]\n"
            "TWIN = Path('/tmp/gga_practice_root')\n"
            "subprocess.run([sys.executable, '-c', 'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); '\n"
            "                'from gga_practice.install import install; install(harness=Path(sys.argv[2]), target=Path(sys.argv[3]))',\n"
            "                str(PACK), str(Path(harness)), str(TWIN)], check=True)\n"
            f"PRACTICE = {practice!r}\n"
            "known = list(json.loads((PACK / 'games.json').read_text())['games'])\n"
            "names = known if PRACTICE == 'all' else [g for g in PRACTICE.split(',') if g in known]\n"
            "print('NOT IN THE PRACTICE PACK (skipped):', [g for g in PRACTICE.split(',') if g not in known and PRACTICE != 'all'])\n"
            "JOBS += [(g, TWIN, ['--practice', str(PACK)]) for g in names]\n"
            "print('practice games:', names)\n")))
    if gym:
        lab.append(_cell("code", (
            "# GYM: abishek9324/gga-game-gym (11 games, 9 genres), added to the pool harness as hidden games\n"
            "gyms = sorted(Path('/kaggle/input').rglob('games_gym.json'))\n"
            "if not gyms:\n"
            "    raise RuntimeError('Add Input -> abishek9324/gga-game-gym')\n"
            f"GYM = {gym!r}\n"
            "rows = json.loads((gyms[0].parent / 'games_gym.json').read_text())['games']\n"
            "print('gym games and briefs:')\n"
            "for g_, row_ in rows.items():\n"
            "    print('  ', g_, '|', str(row_.get('genre')), '|', str(row_.get('description'))[:150])\n"
            "if GYM.startswith('all-except:'):\n"
            "    skip = set(GYM.split(':', 1)[1].split(','))\n"
            "    want = [g_ for g_ in rows if g_ not in skip]\n"
            "elif GYM in ('tuning', 'heldout'):\n"
            "    # the v19 split (GPU_LEDGER.md): named games by class; the unnamed ones by alphabetical order\n"
            "    t_named, h_named = ['fair_mines', 'falling_blocks'], ['bubble_merge']\n"
            "    unnamed = sorted(g_ for g_ in rows if g_ not in t_named + h_named)\n"
            "    want = [g_ for g_ in t_named if g_ in rows] + unnamed[:2] if GYM == 'tuning' else \\\n"
            "        [g_ for g_ in h_named if g_ in rows] + unnamed[2:]\n"
            "    print('gym split', GYM, want)\n"
            "elif GYM.startswith('first:'):\n"
            "    want = sorted(rows)[:int(GYM.split(':', 1)[1])]\n"
            "else:\n"
            "    want = None if GYM == 'all' else GYM.split(',')\n"
            "added = pool.add_gym(gyms[0].parent, POOL, want)\n"
            "JOBS += [(g, POOL, ['--extra-readers', str(POOL / 'extra_readers.json')]) for g in added]\n")))
    lab += [
        (_cell("code", "print('CPU lab: no model server; every arm must run with use_llm=false')\n") if cpu else
         _cell("code", "import time\nt0 = time.time()\n"
                      "while not _flash_healthy() and time.time() - t0 < 25 * 60:\n"
                      "    time.sleep(10)\n"
                      "print('model healthy' if _flash_healthy() else 'MODEL NOT UP: results will be reflex-only',\n"
                      "      f'after {time.time() - NOTEBOOK_START_TIME:.0f}s from notebook start')\n")),
        (_cell("code", INTERLEAVED.replace("@MINUTES@", repr(minutes)).replace(
            "@TRUTH@", repr(["--truth-every", str(truth)] if truth else []))) if interleave else
        _cell("code", f"MINUTES = {minutes}\nRESULTS = {{}}\n"
                      "env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', PYTHONUNBUFFERED='1')\n"
                      "for tag, agent_path in AGENTS.items():\n"
                      "    out = Path('/kaggle/working/lab_runs') / tag\n"
                      "    cmd = [sys.executable, str(LAB / 'run_eval.py'), '--harness', str(POOL), '--extra-readers',\n"
                      "           str(POOL / 'extra_readers.json'), '--agent', agent_path, '--games', ','.join(POOL_GAMES),\n"
                      "           '--minutes', str(MINUTES), '--blind', '--browsers', '/tmp/browsers', '--out', str(out)]\n"
                      "    print('=====', tag, SETS.get(tag, ''), flush=True)\n"
                      "    subprocess.run(cmd, env=dict(env, KESTREL_SET=SETS.get(tag, '')), check=False)\n"
                      "    RESULTS[tag] = json.loads((out / 'results.json').read_text())\n")),
        _cell("code", "rows = sorted({g for r in RESULTS.values() for g in r['summary']})\n"
                      "tags = list(RESULTS)\n"
                      "raw = {t: {e['game']: e['raw_best'] for e in RESULTS[t]['episodes']} for t in tags}\n"
                      "print(f\"{'game':18s}\" + ''.join(f'{t + \" score\":>14s}{t + \" raw\":>10s}' for t in tags))\n"
                      "for g in rows:\n"
                      "    line = f'{g:18s}'\n"
                      "    for t in tags:\n"
                      "        m = RESULTS[t]['summary'][g]['mean']\n"
                      "        line += f\"{'-' if m is None else f'{m:.3f}':>14s}{str(raw[t].get(g)):>10s}\"\n"
                      "    print(line)\n"
                      "print(f\"{'MEAN':18s}\" + ''.join(f\"{(RESULTS[t]['mean_scored'] or 0):>14.3f}{'':>10s}\" for t in tags))\n"
                      "print('\\nLAB_JSON', json.dumps({t: {'mean': RESULTS[t]['mean_scored'], 'raw': raw[t],\n"
                      "      'status': {e['game']: e['status'] for e in RESULTS[t]['episodes']}} for t in tags}))\n"),
        _cell("code", "# per game: the controller timeline (installs, holds, sticks, slices, sensor, refusals) and the coach's first looks\n"
                      "KEYS = ('controller:', 'hold:', 'stick:', 'epoch:', 'sensor:', 'tournament:', 'rejected', 'unstick', 'error',\n"
                      "        'first look', 'merge board', 'stopped', 'judge:', 'card', 'looks:', 'code gate', 'queue:')\n"
                      "for tag in AGENTS:\n"
                      "    log = Path('/kaggle/working/lab_runs') / tag / 'agent.log'\n"
                      "    if not log.is_file():\n"
                      "        continue\n"
                      "    lines = log.read_text(errors='replace').splitlines()\n"
                      "    print('=====', tag, len(lines), 'log lines')\n"
                      "    game, n_coach, n_code, keep = None, 0, 0, []\n"
                      "    def flush():\n"
                      "        if game is not None:\n"
                      "            print(f'--- {game} | coach replies {n_coach}, with new CODE {n_code}')\n"
                      "            for l in keep[:25]:\n"
                      "                print('   ', l[:200])\n"
                      "    for l in lines + ['=== game end']:\n"
                      "        if '=== game' in l:\n"
                      "            flush()\n"
                      "            game, n_coach, n_code, keep = l.split('|')[0].strip()[-40:], 0, 0, []\n"
                      "            continue\n"
                      "        if 'coach (' in l:\n"
                      "            n_coach += 1\n"
                      "            n_code += 'CODE=yes' in l\n"
                      "        if any(k in l for k in KEYS):\n"
                      "            keep.append(l)\n"),
        _cell("code", "# v15 mechanism checks (lab7_readout.py): did each new part work with the real model?\n"
                      "ref = Path('/kaggle/working/lab_runs/v14/agent.log')\n"
                      "for tag in AGENTS:\n"
                      "    log = Path('/kaggle/working/lab_runs') / tag / 'agent.log'\n"
                      "    if tag == 'v14' or not log.is_file():\n"
                      "        continue\n"
                      "    print('=====', tag, 'read-out')\n"
                      "    cmd = [sys.executable, str(LAB / 'lab7_readout.py'), str(log), '--games', ','.join(POOL_GAMES),\n"
                      "           '--turn', 'blarglike', '--survival', 'off_line'] + (['--v14', str(ref)] if ref.is_file() else [])\n"
                      "    subprocess.run(cmd, check=False)\n"),
    ]
    if jam:
        lab.append(_cell("code", (
            "# JAM: js13k jam games from the public test set (Kaggle dataset alexchilton/gga-open-jam-games-test-set), played\n"
            "# by each arm through the dataset's own runner and score readers. Scale = that dataset's (idle..weak reference).\n"
            f"JAM = {jam.split(',')!r}\n"
            "import shutil\n"
            "roots = sorted(Path('/kaggle/input').rglob('games_extra.json'))\n"
            "if not roots:\n"
            "    print('JAM SKIPPED: Add Input -> alexchilton/gga-open-jam-games-test-set')\n"
            "else:\n"
            "    jroot = roots[0].parents[2]\n"
            "    G = Path('/kaggle/working/gga_games')\n"
            "    for d in ('tools', 'baselines', 'data/extra_games'):\n"
            "        if (jroot / d).exists() and not (G / d).exists():\n"
            "            shutil.copytree(jroot / d, G / d)\n"
            "    raw = G / 'data' / 'raw'\n"
            "    raw.mkdir(parents=True, exist_ok=True)\n"
            "    if not (raw / 'gga').exists():\n"
            "        shutil.copytree(Path(harness) / 'gga', raw / 'gga')\n"
            "    shutil.copy(Path(harness) / 'games.json', raw / 'games.json')\n"
            "    (raw / '__init__.py').touch()\n"
            "    for tag in AGENTS:\n"
            "        log = Path('/kaggle/working/lab_runs') / f'{tag}_jam' / 'agent.log'\n"
            "        log.parent.mkdir(parents=True, exist_ok=True)\n"
            "        setv = ','.join(x for x in (SETS.get(tag, ''), f'log_path={log}') if x)\n"
            "        cmd = [sys.executable, 'tools/extra_games_score.py', '--agent', AGENTS[tag], '--jobs', '1',\n"
            "               '--games', ','.join(JAM), '--minutes', str(MINUTES), '--env', f'KESTREL_SET={setv}']\n"
            "        print('===== JAM', tag, flush=True)\n"
            "        subprocess.run(cmd, cwd=G, env=env, check=False)\n"
            "        if log.is_file():\n"
            "            subprocess.run([sys.executable, str(LAB / 'lab7_readout.py'), str(log), '--games', ','.join(JAM),\n"
            "                            '--turn', '', '--survival', ''], check=False)\n")))
    nb["cells"] = cells + lab
    # the metadata of the notebooks that import with the accelerator intact (Kaggle drops it otherwise)
    nb["metadata"] = json.loads(json.dumps(KAGGLE_METADATA))
    if cpu:
        nb["metadata"]["kaggle"].update(accelerator="none", isGpuEnabled=False)
    out.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(nb['cells'])} cells ({len(cells)} from the base, {len(lab)} lab)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--games", default=None)
    ap.add_argument("--also", action="append", default=[], help="tag=other_notebook.ipynb (agent only; same server)")
    ap.add_argument("--variant", action="append", default=[], help="tag=key=value,key=value (base agent, KESTREL_SET)")
    ap.add_argument("--samples", default=None, help="sample games to play blind too, e.g. asteroid_capitalist,blarglike,off_line")
    ap.add_argument("--jam", default=None, help="jam games of the open-jam test set dataset to play too (slugs)")
    ap.add_argument("--interleave", action="store_true", help="game by game, arms in ABBA order; digest per run")
    ap.add_argument("--practice", default=None, help="practice-pack games (ids, or 'all'); needs --interleave")
    ap.add_argument("--gym", default=None, help="gym games (ids, 'all', 'all-except:a,b' or 'first:N'); needs --interleave")
    ap.add_argument("--cpu", action="store_true", help="v19: no model server (CPU-only Kaggle run; arms use use_llm=false)")
    ap.add_argument("--truth", type=int, default=0, help="v19: log the harness reading every N decisions (gauntlet)")
    a = ap.parse_args()
    build(Path(a.base), Path(a.out), a.minutes, a.games, a.also, a.variant, a.samples, a.jam, a.interleave, a.practice,
          a.gym, a.cpu, a.truth)


if __name__ == "__main__":
    main()
