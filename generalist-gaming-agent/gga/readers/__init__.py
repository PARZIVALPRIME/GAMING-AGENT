"""Score readers, withheld from the participant dataset.

The real package enumerates every game id, including held-out ones, so it is
not shipped here. A game with no reader is simply unscored: gga/game.py does
READERS.get(game_id) and handles None throughout. Scoring happens in the
gateway container, which receives the full package.
"""

READERS: dict = {}
