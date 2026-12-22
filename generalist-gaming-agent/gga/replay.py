"""Agent view: the episode recording with every decision burned in.

    python -m gga.replay runs/<stamp>_<agent>/<game>      # writes agent_view.mp4

Each action appears at its estimated dispatch time, with the score last
read before that step, the model's own text when logged, and a
`[fallback: ...]` mark when the action was not a model decision. Dispatch
uses action_sent_wall_s (the wall time it took effect, on the recording's
clock), else action_sent_s. Times in the label are the video's own clock; the
recording starts while the game loads, before the episode clock, so the
episode time from steps.jsonl follows in brackets. Cues are WebVTT rendered by ffmpeg; steps.vtt is kept
next to the video for players that overlay subtitles themselves.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

NOTE_CHARS = 200
STYLE = "FontSize=16,Alignment=1,Outline=1,MarginV=12"    # small, bottom-left


def _stamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{seconds % 60:06.3f}"


def cues(steps: list[dict], video_start_s: float, end_s: float) -> list[tuple[float, float, str]]:
    """(start, end, text) on the video's timeline, one cue per step, each
    lasting until the next action was sent."""
    sent = [s["action_sent_s"] if s.get("action_sent_s") is not None else s["elapsed_s"] for s in steps]
    # the recording runs on the wall clock, which a game slower than real time drifts from
    at = [s["action_sent_wall_s"] if s.get("action_sent_wall_s") is not None else t
          for s, t in zip(steps, sent)]
    out = []
    for i, step in enumerate(steps):
        text = (f"#{step['step']} {at[i] - video_start_s:.1f}s [game {sent[i]:.1f}s] "
                f"{step['tool']} {json.dumps(step['params'])}")
        meta = step.get("meta") or {}
        if meta.get("fallback"):               # not a decision the model made
            text += f"  [fallback: {meta['fallback']}]"
        if step.get("ok") is False:
            text += f"  [rejected: {step.get('error')}]"
        if step.get("score") is not None:
            text += f"  score {step['score']:.3f}"
        if step.get("state"):
            text += f" ({step['state']})"
        note = meta.get("note") or meta.get("reasoning") or meta.get("text")
        if note:
            text += "\n" + " ".join(note.split())[:NOTE_CHARS]
        end = at[i + 1] if i + 1 < len(steps) else max(end_s, at[i])
        out.append((at[i] - video_start_s, end - video_start_s, text))
    return out


def vtt(cues_: list[tuple[float, float, str]]) -> str:
    body = [f"{_stamp(a)} --> {_stamp(b)}\n{t.replace('<', '&lt;')}" for a, b, t in cues_]
    return "WEBVTT\n\n" + "\n\n".join(body) + "\n"


def render(run: Path) -> Path:
    episode = json.loads((run / "episode.json").read_text())
    steps = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
    video = Path(episode["video"])
    end = ((episode.get("render_stats") or {}).get("episode_wall_s") or episode.get("elapsed_s")
           or (steps[-1]["elapsed_s"] + 5 if steps else 0))
    (run / "steps.vtt").write_text(vtt(cues(steps, episode.get("video_start_s") or 0.0, end)))
    out = run / "agent_view.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
                    "-vf", f"subtitles=steps.vtt:force_style='{STYLE}'",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-pix_fmt", "yuv420p", out.name], cwd=run, check=True)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(render(Path(arg)))
