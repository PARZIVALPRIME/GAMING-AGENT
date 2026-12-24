"""Walking on a grid: `goto X Y` for games where a key press moves a character one tile.

The model is good at saying WHERE to go (it points at things all the time) and bad at getting there:
chains of taps planned from one screenshot run into walls and double back, and in games where every
move costs something that is the whole score. So the split is: the model points, this walks.

Nothing here knows any game. Everything is learned from what a key press does to the picture:
  * the player and the tile size: after one press, the only compact patch of the screen that changed
    and is stretched along the direction pressed is the player leaving one tile and entering the next;
  * walls: a press after which the player's tile did not change;
  * what walls and floor LOOK like: the picture of every tile entered or bumped into, so tiles not yet
    visited are classed by resemblance and the route goes around walls it has never touched.
Each step is verified on the settled screen before the next is planned (closed loop). If presses move
the whole screen (a scrolling camera) or nothing compact (no single character), it reports that it
cannot walk here and stays out of the way.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None

DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}


class Nav:
    def __init__(self, keys: dict):
        self.keys = {d: k for d, k in keys.items() if d in DIRS and k}
        self.tile = None                  # tile size in pixels of the game-area picture
        self.origin = None                # pixel centre of lattice cell (0, 0)
        self.cur = None                   # the player's lattice cell, None when not located
        self.free: set = set()            # cells entered
        self.blocked: set = set()         # cells that refused us
        self.floors: list = []            # appearance of tiles entered (before we stood on them)
        self.walls: list = []             # appearance of tiles that refused us
        self.scenes = 0                   # presses that changed most of the screen
        self.unclear = 0                  # presses in a row whose effect could not be read
        self.moves = 0
        self.doubt = None                 # a tile that refused us once (twice makes a wall)
        self.healed = False               # walls were forgotten once since the last successful step
        self.streak: list = []            # refusals in a row (cell, feature kept)
        self.last_px = None               # where the player was last known to be, in pixels
        self.tmpl = None                  # picture of a goal that is a thing (False: the goal is a place)
        self.probes = 0
        self.dead = cv2 is None or len(self.keys) < 3
        self.why_dead = "needs OpenCV and at least three direction keys" if self.dead else ""

    # ------------------------------------------------------------------ reading one press
    def observe(self, before: np.ndarray, after: np.ndarray, d: str) -> str:
        """What one press of direction d did: 'moved', 'blocked', 'scene' (most of the screen changed)
        or 'unclear'."""
        if self.dead or before is None or after is None or before.shape != after.shape or d not in DIRS:
            return "unclear"
        self.moves += 1
        diff = (cv2.absdiff(before, after) > 40).any(-1)
        frac = float(diff.mean())
        if frac > 0.25:
            self.last_px, self.streak = None, []
            # a new level or screen, or a camera that follows the player: what was learned is void
            self.scenes += 1
            self.cur, self.free, self.blocked = None, set(), set()
            if self.scenes >= 3 and self.scenes * 2 >= self.moves:
                self.dead, self.why_dead = True, "the whole screen moves with the keys (scrolling camera)"
            return "scene"
        dx, dy = DIRS[d]
        if self.cur is not None and self.tile:
            src, dst = self.cur, (self.cur[0] + dx, self.cur[1] + dy)
            cs, cd = self._changed(diff, src), self._changed(diff, dst)
            if cs > 0.06 and cd > 0.06:
                self.streak, self.doubt, self.healed = [], None, False
                self.floors.append(self._feat(before, dst))
                del self.floors[:-60]
                self.cur = dst
                self.free.add(dst)
                self.unclear = 0
                return "moved"
            if cs < 0.03 and cd < 0.03:
                if self.doubt != dst:
                    self.doubt = dst                      # games drop presses made mid-animation: ask twice
                    return "no effect"
                self.doubt = None
                self.blocked.add(dst)
                f = self._feat(before, dst)
                self.streak.append((dst, f is not None))
                if f is not None:
                    self.walls.append(f)
                    del self.walls[:-40]
                self.unclear = 0
                if len(self.streak) >= 3 and len({c for c, _ in self.streak}) >= 3:
                    # refused on three sides in a row: more likely we are not where we think we are
                    for c, had in self.streak:
                        self.blocked.discard(c)
                        if had and self.walls:
                            self.walls.pop()
                    self.streak, self.cur = [], None
                    return "unclear"
                return "blocked"
            self.streak = []
            if cs < 0.03 and cd >= 0.06:
                self.unclear = 0
                return "hit"                              # we stayed, the thing on that tile changed (taken, struck, opened)
            self.last_px = (self.origin[0] + self.cur[0] * self.tile, self.origin[1] + self.cur[1] * self.tile)
            self.cur = None                               # something else happened there: find the player again
        got = self._locate(diff, dx, dy)
        if got is None:
            self.unclear += 1
            if self.unclear >= 6 and not self.free:
                self.dead, self.why_dead = True, "no single character moves one tile per press"
            return "unclear"
        tile, (px, py) = got
        if self.tile is None:
            self.tile, self.origin, self.cur = tile, (px, py), (0, 0)
        else:
            self.cur = (int(round((px - self.origin[0]) / self.tile)), int(round((py - self.origin[1]) / self.tile)))
        self.free.add(self.cur)
        self.free.add((self.cur[0] - dx, self.cur[1] - dy))
        self.floors.append(self._feat(before, self.cur))
        self.unclear = 0
        return "moved"

    def _locate(self, diff, dx, dy):
        """The player's step in a difference picture: a compact patch about two tiles long along the
        direction pressed and one tile across. Returns (tile size, pixel centre of the tile entered)."""
        m = cv2.dilate(diff.astype(np.uint8), np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        best = None
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            along, across = (w, h) if dx else (h, w)
            if across < 8 or area < 40:
                continue
            if self.tile:
                if abs(across - self.tile) > 0.45 * self.tile or abs(along - 2 * self.tile) > 0.6 * self.tile:
                    continue
                tile = self.tile
            else:
                if not 1.45 <= along / across <= 2.7 or along > 0.3 * max(diff.shape):
                    continue
                tile = max(across, along - across)        # a sprite smaller than its tile still steps one tile
            far = along - tile / 2.0
            cx = x + (far if dx > 0 else tile / 2.0 if dx < 0 else w / 2.0)
            cy = y + (far if dy > 0 else tile / 2.0 if dy < 0 else h / 2.0)
            if self.last_px is not None and self.tile:
                # other things step one tile too: the player is the one near where the player was
                gap = math.hypot(cx - self.last_px[0], cy - self.last_px[1])
                if gap > 2.6 * self.tile:
                    continue
                rank = -gap
            else:
                rank = area
            if best is None or rank > best[0]:
                best = (rank, int(tile), (cx, cy))
        # a sprite smaller than its tile leaves two separate patches: where it was and where it is
        boxes = [tuple(int(v) for v in stats[i]) for i in range(1, n) if stats[i][4] >= 30 and min(stats[i][2:4]) >= 6]
        for ax, ay, aw, ah, aa in boxes[:40]:
            for bx, by, bw, bh, ba in boxes[:40]:
                step = ((bx + bw / 2.0) - (ax + aw / 2.0)) * dx + ((by + bh / 2.0) - (ay + ah / 2.0)) * dy
                off = abs(((bx + bw / 2.0) - (ax + aw / 2.0)) * dy) + abs(((by + bh / 2.0) - (ay + ah / 2.0)) * dx)
                size = max(aw, ah, bw, bh)
                if step <= 0 or off > 0.25 * size or not 0.6 <= (aa + 1) / (ba + 1) <= 1.6:
                    continue
                if self.tile:
                    if abs(step - self.tile) > 0.25 * self.tile:
                        continue
                elif not 0.9 * size <= step <= 3.0 * size:
                    continue
                cx, cy = bx + bw / 2.0, by + bh / 2.0
                if self.last_px is not None and self.tile:
                    gap = math.hypot(cx - self.last_px[0], cy - self.last_px[1])
                    if gap > 2.6 * self.tile:
                        continue
                    rank = -gap
                else:
                    rank = aa + ba
                if best is None or rank > best[0]:
                    best = (rank, int(round(self.tile or step)), (cx, cy))
        return None if best is None else best[1:]

    # ------------------------------------------------------------------ tiles
    def _rect(self, cell):
        t = self.tile
        x0 = int(round(self.origin[0] + cell[0] * t - t / 2.0))
        y0 = int(round(self.origin[1] + cell[1] * t - t / 2.0))
        return x0, y0, x0 + int(t), y0 + int(t)

    def _inside(self, shape, cell):
        x0, y0, x1, y1 = self._rect(cell)
        return x0 >= 0 and y0 >= 0 and x1 <= shape[1] and y1 <= shape[0]

    def _changed(self, diff, cell):
        if not self._inside(diff.shape, cell):
            return 0.0
        x0, y0, x1, y1 = self._rect(cell)
        return float(diff[y0:y1, x0:x1].mean())

    def _feat(self, img, cell):
        """What a tile looks like: mean colour and how busy it is."""
        if not self._inside(img.shape, cell):
            return None
        x0, y0, x1, y1 = self._rect(cell)
        p = img[y0:y1:2, x0:x1:2].astype(np.float32)
        return np.array([*p.reshape(-1, 3).mean(0), 2.0 * float(p.mean(-1).std())], np.float32)

    def _cost(self, img, cell, cache):
        """Steps a tile is worth: 1 walked or floor-like, None refused or wall-like, 4 unlike both
        (a thing standing there: allowed, not preferred)."""
        if cell in cache:
            return cache[cell]
        if cell in self.blocked:
            c = None
        elif cell in self.free:
            c = 1.0
        else:
            f = self._feat(img, cell)
            if f is None:
                c = None
            else:
                df = min((float(np.abs(f - p).sum()) for p in self.floors if p is not None), default=1e9)
                dw = min((float(np.abs(f - p).sum()) for p in self.walls), default=1e9)
                c = None if dw < 30 and dw < df else 1.0 if df < 45 or df < 0.7 * dw else 4.0
        cache[cell] = c
        return c

    # ------------------------------------------------------------------ a target that moves
    def new_goal(self):
        self.tmpl = None
        self.probes = 0

    def retarget(self, img, goal_px):
        """Things worth walking to often move (creatures, pickups that drift). The first time the goal
        tile is seen, its picture is kept if it is a thing and not plain floor or wall; afterwards the
        goal follows the best match of that picture within three tiles of where it last was."""
        if not self.tile or self.origin is None:
            return goal_px
        t = int(self.tile)
        if getattr(self, "tmpl", None) is None:
            cell = self.cell_of(*goal_px)
            f = self._feat(img, cell)
            if f is None:
                return goal_px
            df = min((float(np.abs(f - p).sum()) for p in self.floors if p is not None), default=1e9)
            dw = min((float(np.abs(f - p).sum()) for p in self.walls), default=1e9)
            x0, y0, x1, y1 = self._rect(cell)
            self.tmpl = img[y0:y1, x0:x1].copy() if min(df, dw) >= 45 else False
            return goal_px
        if self.tmpl is False:
            return goal_px
        r = 3 * t + t // 2
        cx, cy = int(goal_px[0]), int(goal_px[1])
        x0, y0 = max(0, cx - r), max(0, cy - r)
        win = img[y0:min(img.shape[0], cy + r), x0:min(img.shape[1], cx + r)]
        if win.shape[0] < t or win.shape[1] < t:
            return goal_px
        res = cv2.matchTemplate(win, self.tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < 0.6:
            return goal_px
        return (x0 + loc[0] + t / 2.0, y0 + loc[1] + t / 2.0)

    # ------------------------------------------------------------------ planning
    def cell_of(self, px, py):
        return (int(round((px - self.origin[0]) / self.tile)), int(round((py - self.origin[1]) / self.tile)))

    def next_move(self, img: np.ndarray, goal_px):
        """(direction, status). direction None ends the walk: status says why ('reached', 'no path',
        'cannot walk here: ...'). Before the player is located it probes a direction to find out."""
        if self.dead:
            return None, "cannot walk here: " + self.why_dead
        if self.cur is None or not self.tile:
            # press something to see what moves; give up after one round that showed nothing
            self.probes = getattr(self, "probes", 0) + 1
            if self.probes > 5:
                return None, "presses change nothing readable (a waiting or game-over screen?)"
            order = [d for d in ("right", "down", "left", "up") if d in self.keys]
            return order[self.moves % len(order)], "locating the player"
        self.probes = 0
        goal = self.cell_of(*goal_px)
        if goal == self.cur:
            return None, "reached"
        cache = {goal: None if goal in self.blocked else 1.0}
        dist, prev, heap, seen = {self.cur: 0.0}, {}, [(0.0, self.cur)], 0
        best, best_h = self.cur, abs(goal[0] - self.cur[0]) + abs(goal[1] - self.cur[1])
        while heap and seen < 3000:
            c0, cell = heapq.heappop(heap)
            if c0 > dist.get(cell, 1e9):
                continue
            seen += 1
            h = abs(goal[0] - cell[0]) + abs(goal[1] - cell[1])
            if h < best_h:
                best, best_h = cell, h
            if cell == goal:
                break
            for d, (dx, dy) in DIRS.items():
                if d not in self.keys:
                    continue
                nb = (cell[0] + dx, cell[1] + dy)
                c = self._cost(img, nb, cache)
                if c is None:
                    continue
                if c0 + c < dist.get(nb, 1e9):
                    dist[nb], prev[nb] = c0 + c, (cell, d)
                    heapq.heappush(heap, (c0 + c, nb))
        if best == self.cur and (self.blocked or self.walls) and not self.healed:
            # walled in by our own notes: they are wrong more often than the game is. Forget them once.
            self.blocked, self.walls, self.healed = set(), [], True
            return self.next_move(img, goal_px)
        if best == self.cur:
            return None, "no path" + (" (the tile itself refuses entry)" if goal in self.blocked else "")
        cell, d = best, None
        while cell != self.cur:
            cell, d = prev[cell]
        return d, "walking" if best == goal else "walking to the nearest reachable tile"
