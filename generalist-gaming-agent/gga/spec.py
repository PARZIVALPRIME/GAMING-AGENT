"""Load the data-driven game registry (games.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "assets"
GAMES_JSON = REPO / "games.json"
UNASSIGNED = "unassigned"          # added games the organizers have not placed in a split yet
DIRECTIONS = ("maximize", "minimize")

DEFAULT_CONTROLS = (
    "Observe the screenshot and act with the universal tools: click/move/drag "
    "for the pointer, press_key/hold_keys/key_down/key_up for the keyboard "
    "(arrow keys, Space, Enter, letters), wait to let the game run. The game "
    "runs in real time and does not pause while you think."
)


@dataclass(frozen=True, slots=True)
class GameSpec:
    id: str
    title: str
    genre: str
    description: str
    entry: str                      # path relative to assets/
    viewport: tuple[int, int]
    controls: str
    minutes: float                  # the organizers' episode length for this game
    start_policy: list[dict[str, Any]] = field(default_factory=list)
    scoring: dict[str, Any] | None = None   # metric, direction, reference, floor
    split: str = "tbd"              # the leaderboard: public | private | unassigned
    published: bool = False         # a published sample game: agents get its game_id, title and genre
    full_viewport: bool = False     # a viewport-sized page: no body margin, styled after load (gga/browser.py)
    resize_on_load: bool = False    # with full_viewport: told to re-measure once styled

    @property
    def assigned(self) -> bool:
        """Placed in a competition split; unassigned games are candidates only."""
        return self.split != UNASSIGNED

    @property
    def entry_path(self) -> Path:
        return ASSETS / self.entry


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    row = {}
    for key, value in pairs:
        if key in row:
            title = next((v for k, v in pairs if k == "title"), None)   # which game row
            raise ValueError(f"duplicate games.json field: {key!r}" + (f" in {title!r}" if title else ""))
        row[key] = value
    return row


FLAGS = ("published", "full_viewport", "resize_on_load")


def load_games(path: Path = GAMES_JSON) -> dict[str, GameSpec]:
    data = json.loads(path.read_text(), object_pairs_hook=_unique_fields)
    default_vp = tuple(data["default_viewport"])
    games: dict[str, GameSpec] = {}
    for game_id, row in data["games"].items():
        scoring = row.get("scoring")
        if scoring is not None and scoring.get("direction") not in DIRECTIONS:   # a typo is no maximize
            raise ValueError(f"{game_id}: scoring.direction must be one of {DIRECTIONS}, "
                             f"not {scoring.get('direction')!r}")
        for flag in FLAGS:                 # "false" or 1 would pass a truth test
            if not isinstance(row.get(flag, False), bool):
                raise ValueError(f"{game_id}: {flag} must be true or false, not {row[flag]!r}")
        games[game_id] = GameSpec(
            id=game_id,
            title=row["title"],
            genre=row["genre"],
            description=row["description"],
            entry=row["entry"],
            viewport=tuple(row.get("viewport", default_vp)),
            controls=row.get("controls", DEFAULT_CONTROLS),
            minutes=row.get("minutes", data.get("default_minutes", 10)),
            start_policy=row.get("start_policy", []),
            scoring=scoring,
            split=row.get("split", "tbd"),
            **{flag: row.get(flag, False) for flag in FLAGS},
        )
    return games


def unknown_games(ids: list[str], games: dict[str, GameSpec]) -> str | None:
    """None when every id is in the registry, else an error naming the
    closest ids and listing them all, for the command line."""
    import difflib
    missing = [i for i in ids if i not in games]
    if not missing:
        return None
    lines = []
    for game_id in missing:
        close = difflib.get_close_matches(game_id, list(games), n=3, cutoff=0.5)
        lines.append(f"unknown game {game_id!r}" + (f"; did you mean {', '.join(close)}?" if close else ""))
    lines.append("game ids: " + ", ".join(sorted(games)))
    return "\n".join(lines)
